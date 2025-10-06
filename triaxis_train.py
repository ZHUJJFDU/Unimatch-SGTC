import argparse
import logging
import os
import pprint
import random
import numpy as np

import torch
from torch import nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.optim import SGD
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from dataset.triaxis_pe import TriAxisPEDataset, MultiAxisPEDataset
from model.triaxis_unet import TriAxisUNet
from util.classes import CLASSES
from util.utils import AverageMeter, count_params, init_log, DiceLoss
from util.dist_helper import setup_distributed


parser = argparse.ArgumentParser(description='TransAxis: Tri-Axis Collaborative Semi-Supervised Medical Image Segmentation')
parser.add_argument('--config', type=str, required=True)
parser.add_argument('--labeled-id-path', type=str, required=True)
parser.add_argument('--unlabeled-id-path', type=str, required=True)
parser.add_argument('--save-path', type=str, required=True)
parser.add_argument('--local_rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)


def main():
    args = parser.parse_args()

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)

    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)

    if rank == 0:
        all_args = {**cfg, **vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))
        
        writer = SummaryWriter(args.save_path)
        
        os.makedirs(args.save_path, exist_ok=True)
    
    cudnn.enabled = True
    cudnn.benchmark = True

    # 创建三轴模型
    model = TriAxisUNet(in_chns=1, class_num=cfg['nclass'])
    if rank == 0:
        logger.info('Total params: {:.1f}M\n'.format(count_params(model)))
        
    # 为三个轴向网络分别创建优化器
    optimizer_axial = SGD(model.axial_net.parameters(), cfg['lr'], momentum=0.9, weight_decay=0.0001)
    optimizer_sagittal = SGD(model.sagittal_net.parameters(), cfg['lr'], momentum=0.9, weight_decay=0.0001)
    optimizer_coronal = SGD(model.coronal_net.parameters(), cfg['lr'], momentum=0.9, weight_decay=0.0001)
    
    # 融合网络的优化器
    fusion_params = list(model.entropy_weight_net.parameters()) + list(model.feature_align.parameters())
    optimizer_fusion = SGD(fusion_params, cfg['lr'], momentum=0.9, weight_decay=0.0001)

    local_rank = int(os.environ["LOCAL_RANK"])
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False,
                                                      output_device=local_rank, find_unused_parameters=False)

    # 损失函数
    criterion_ce = nn.CrossEntropyLoss()
    criterion_dice = DiceLoss(n_classes=cfg['nclass'])
    
    # 创建三轴数据集
    patch_size = cfg.get('patch_size', (112, 112, 80))
    
    # 有标签数据集
    multi_axis_trainset_l = MultiAxisPEDataset(
        cfg['dataset'], cfg['data_root'], 'train_l',
        cfg['crop_size'], args.labeled_id_path, patch_size=None  # 不使用patch提取
    )
    datasets_l = multi_axis_trainset_l.get_datasets()
    
    # 无标签数据集
    multi_axis_trainset_u = MultiAxisPEDataset(
        cfg['dataset'], cfg['data_root'], 'train_u',
        cfg['crop_size'], args.unlabeled_id_path, patch_size=None  # 不使用patch提取
    )
    datasets_u = multi_axis_trainset_u.get_datasets()
    
    # 验证数据集
    valset = TriAxisPEDataset(cfg['dataset'], cfg['data_root'], 'val', axis='axial')

    # 创建数据加载器
    def create_dataloaders(datasets, batch_size, is_labeled=True):
        loaders = {}
        for axis, dataset in datasets.items():
            sampler = torch.utils.data.distributed.DistributedSampler(dataset)
            loader = DataLoader(dataset, batch_size=batch_size,
                              pin_memory=True, num_workers=1, drop_last=True, sampler=sampler)
            loaders[axis] = {'loader': loader, 'sampler': sampler}
        return loaders

    trainloaders_l = create_dataloaders(datasets_l, cfg['batch_size'], is_labeled=True)
    trainloaders_u = create_dataloaders(datasets_u, cfg['batch_size'], is_labeled=False)
    
    # 为CutMix创建额外的无标签数据加载器
    trainloaders_u_mix = create_dataloaders(datasets_u, cfg['batch_size'], is_labeled=False)
    
    valsampler = torch.utils.data.distributed.DistributedSampler(valset)
    valloader = DataLoader(valset, batch_size=1, pin_memory=True, num_workers=1,
                           drop_last=False, sampler=valsampler)

    total_iters = len(trainloaders_u['axial']['loader']) * cfg['epochs']
    previous_best = 0.0
    epoch = -1
    
    # 加载检查点
    if os.path.exists(os.path.join(args.save_path, 'latest.pth')):
        checkpoint = torch.load(os.path.join(args.save_path, 'latest.pth'))
        model.load_state_dict(checkpoint['model'])
        optimizer_axial.load_state_dict(checkpoint['optimizer_axial'])
        optimizer_sagittal.load_state_dict(checkpoint['optimizer_sagittal'])
        optimizer_coronal.load_state_dict(checkpoint['optimizer_coronal'])
        optimizer_fusion.load_state_dict(checkpoint['optimizer_fusion'])
        epoch = checkpoint['epoch']
        previous_best = checkpoint['previous_best']
        
        if rank == 0:
            logger.info('************ Load from checkpoint at epoch %i\n' % epoch)

    # 训练循环
    for epoch in range(epoch + 1, cfg['epochs']):
        if rank == 0:
            logger.info('===========> Epoch: {:}, LR: {:.5f}, Previous best: {:.2f}'.format(
                epoch, optimizer_axial.param_groups[0]['lr'], previous_best))

        # 设置epoch for samplers
        for axis in ['axial', 'sagittal', 'coronal']:
            trainloaders_l[axis]['sampler'].set_epoch(epoch)
            trainloaders_u[axis]['sampler'].set_epoch(epoch)
            trainloaders_u_mix[axis]['sampler'].set_epoch(epoch)

        # 训练一个epoch
        train_loss = train_epoch(model, trainloaders_l, trainloaders_u, trainloaders_u_mix,
                               optimizer_axial, optimizer_sagittal, optimizer_coronal, optimizer_fusion,
                               criterion_ce, criterion_dice, epoch, cfg, logger, writer if rank == 0 else None)

        # 验证
        if epoch % cfg.get('val_freq', 1) == 0:
            val_dice = validate(model, valloader, criterion_ce, criterion_dice, epoch, cfg, logger, writer if rank == 0 else None)
            
            if rank == 0:
                is_best = val_dice > previous_best
                previous_best = max(val_dice, previous_best)
                
                # 保存检查点
                checkpoint = {
                    'model': model.state_dict(),
                    'optimizer_axial': optimizer_axial.state_dict(),
                    'optimizer_sagittal': optimizer_sagittal.state_dict(),
                    'optimizer_coronal': optimizer_coronal.state_dict(),
                    'optimizer_fusion': optimizer_fusion.state_dict(),
                    'epoch': epoch,
                    'previous_best': previous_best,
                }
                
                torch.save(checkpoint, os.path.join(args.save_path, 'latest.pth'))
                if is_best:
                    torch.save(checkpoint, os.path.join(args.save_path, 'best.pth'))
                    logger.info('***** New best model saved at epoch %i *****' % epoch)

        # 学习率调度
        lr_scheduler_step(optimizer_axial, epoch, cfg)
        lr_scheduler_step(optimizer_sagittal, epoch, cfg)
        lr_scheduler_step(optimizer_coronal, epoch, cfg)
        lr_scheduler_step(optimizer_fusion, epoch, cfg)


def train_epoch(model, trainloaders_l, trainloaders_u, trainloaders_u_mix,
               optimizer_axial, optimizer_sagittal, optimizer_coronal, optimizer_fusion,
               criterion_ce, criterion_dice, epoch, cfg, logger, writer):
    """训练一个epoch"""
    
    model.train()
    
    # 损失记录器
    loss_meter = AverageMeter()
    loss_x_meter = AverageMeter()
    loss_u_meter = AverageMeter()
    loss_consistency_meter = AverageMeter()
    
    # 创建迭代器
    iter_l = {}
    iter_u = {}
    iter_u_mix = {}
    
    for axis in ['axial', 'sagittal', 'coronal']:
        iter_l[axis] = iter(trainloaders_l[axis]['loader'])
        iter_u[axis] = iter(trainloaders_u[axis]['loader'])
        iter_u_mix[axis] = iter(trainloaders_u_mix[axis]['loader'])
    
    total_iters = len(trainloaders_u['axial']['loader'])
    
    for i in range(total_iters):
        # 获取三轴数据
        try:
            # 有标签数据
            data_l = {}
            for axis in ['axial', 'sagittal', 'coronal']:
                batch_l = next(iter_l[axis])
                if len(batch_l) == 3:  # img, mask, weight
                    data_l[axis] = {'img': batch_l[0].cuda(), 'mask': batch_l[1].cuda(), 'weight': batch_l[2].cuda()}
                else:  # img, mask
                    data_l[axis] = {'img': batch_l[0].cuda(), 'mask': batch_l[1].cuda(), 'weight': None}
            
            # 无标签数据
            data_u = {}
            data_u_mix = {}
            for axis in ['axial', 'sagittal', 'coronal']:
                batch_u = next(iter_u[axis])
                batch_u_mix = next(iter_u_mix[axis])
                
                if len(batch_u) == 6:  # img, img_s1, img_s2, cutmix_box1, cutmix_box2, weight
                    data_u[axis] = {
                        'img': batch_u[0].cuda(), 'img_s1': batch_u[1].cuda(), 'img_s2': batch_u[2].cuda(),
                        'cutmix_box1': batch_u[3], 'cutmix_box2': batch_u[4], 'weight': batch_u[5].cuda()
                    }
                    data_u_mix[axis] = {
                        'img': batch_u_mix[0].cuda(), 'img_s1': batch_u_mix[1].cuda(), 'img_s2': batch_u_mix[2].cuda(),
                        'cutmix_box1': batch_u_mix[3], 'cutmix_box2': batch_u_mix[4], 'weight': batch_u_mix[5].cuda()
                    }
                else:  # img, img_s1, img_s2, cutmix_box1, cutmix_box2
                    data_u[axis] = {
                        'img': batch_u[0].cuda(), 'img_s1': batch_u[1].cuda(), 'img_s2': batch_u[2].cuda(),
                        'cutmix_box1': batch_u[3], 'cutmix_box2': batch_u[4], 'weight': None
                    }
                    data_u_mix[axis] = {
                        'img': batch_u_mix[0].cuda(), 'img_s1': batch_u_mix[1].cuda(), 'img_s2': batch_u_mix[2].cuda(),
                        'cutmix_box1': batch_u_mix[3], 'cutmix_box2': batch_u_mix[4], 'weight': None
                    }
                    
        except StopIteration:
            break

        # 前向传播
        total_loss, loss_x, loss_u, loss_consistency = train_step(
            model, data_l, data_u, data_u_mix, criterion_ce, criterion_dice, cfg
        )

        # 反向传播
        optimizer_axial.zero_grad()
        optimizer_sagittal.zero_grad()
        optimizer_coronal.zero_grad()
        optimizer_fusion.zero_grad()
        
        total_loss.backward()
        
        optimizer_axial.step()
        optimizer_sagittal.step()
        optimizer_coronal.step()
        optimizer_fusion.step()

        # 记录损失
        loss_meter.update(total_loss.item())
        loss_x_meter.update(loss_x.item())
        loss_u_meter.update(loss_u.item())
        loss_consistency_meter.update(loss_consistency.item())

        # 日志记录
        if i % cfg.get('print_freq', 50) == 0 and logger:
            logger.info('Epoch: [{}/{}][{}/{}] '
                       'Loss: {:.4f} '
                       'Loss_x: {:.4f} '
                       'Loss_u: {:.4f} '
                       'Loss_consistency: {:.4f}'.format(
                epoch, cfg['epochs'], i, total_iters,
                loss_meter.avg, loss_x_meter.avg, loss_u_meter.avg, loss_consistency_meter.avg))

        # TensorBoard记录
        if writer and i % cfg.get('log_freq', 100) == 0:
            current_iter = epoch * total_iters + i
            writer.add_scalar('train/loss', loss_meter.avg, current_iter)
            writer.add_scalar('train/loss_x', loss_x_meter.avg, current_iter)
            writer.add_scalar('train/loss_u', loss_u_meter.avg, current_iter)
            writer.add_scalar('train/loss_consistency', loss_consistency_meter.avg, current_iter)

    return loss_meter.avg


def train_step(model, data_l, data_u, data_u_mix, criterion_ce, criterion_dice, cfg):
    """单步训练"""
    
    # 有标签数据的监督损失
    loss_x = 0.0
    
    # 分别对三个轴向计算监督损失
    for axis in ['axial', 'sagittal', 'coronal']:
        pred_l = model.module.forward_single_axis(data_l[axis]['img'], axis=axis)
        
        # 交叉熵损失
        loss_ce = criterion_ce(pred_l, data_l[axis]['mask'])
        
        # Dice损失
        loss_dice = criterion_dice(pred_l, data_l[axis]['mask'])
        
        # 如果有权重掩码，应用权重
        if data_l[axis]['weight'] is not None:
            loss_ce = loss_ce * data_l[axis]['weight'].mean()
            loss_dice = loss_dice * data_l[axis]['weight'].mean()
        
        loss_x += (loss_ce + loss_dice) / 3.0  # 三个轴向平均

    # 无标签数据的伪标签损失
    loss_u = 0.0
    
    # 生成伪标签（使用教师模型）
    with torch.no_grad():
        model.eval()
        pseudo_labels = {}
        for axis in ['axial', 'sagittal', 'coronal']:
            pred_u = model.module.forward_single_axis(data_u[axis]['img'], axis=axis)
            pseudo_labels[axis] = torch.softmax(pred_u, dim=1)
        model.train()
    
    # 对强增强数据计算伪标签损失
    for axis in ['axial', 'sagittal', 'coronal']:
        pred_u_s1 = model.module.forward_single_axis(data_u[axis]['img_s1'], axis=axis)
        pred_u_s2 = model.module.forward_single_axis(data_u[axis]['img_s2'], axis=axis)
        
        # 置信度阈值过滤
        confidence_threshold = cfg.get('confidence_threshold', 0.95)
        max_probs, _ = torch.max(pseudo_labels[axis], dim=1)
        mask = max_probs.ge(confidence_threshold).float()
        
        # 伪标签损失
        loss_u_s1 = (F.cross_entropy(pred_u_s1, pseudo_labels[axis].argmax(dim=1), reduction='none') * mask).mean()
        loss_u_s2 = (F.cross_entropy(pred_u_s2, pseudo_labels[axis].argmax(dim=1), reduction='none') * mask).mean()
        
        loss_u += (loss_u_s1 + loss_u_s2) / 6.0  # 三个轴向，每个轴向两个强增强

    # 一致性损失
    loss_consistency = 0.0
    
    # 轴内一致性（弱强一致性）
    for axis in ['axial', 'sagittal', 'coronal']:
        pred_weak = model.module.forward_single_axis(data_u[axis]['img'], axis=axis)
        pred_strong1 = model.module.forward_single_axis(data_u[axis]['img_s1'], axis=axis)
        pred_strong2 = model.module.forward_single_axis(data_u[axis]['img_s2'], axis=axis)
        
        intra_consistency = model.module.get_intra_axis_consistency_loss(
            pred_weak, pred_strong1, pred_strong2, 
            data_u[axis]['cutmix_box1'], data_u[axis]['cutmix_box2']
        )
        loss_consistency += intra_consistency / 3.0
    
    # 跨轴一致性
    pred_axial = model.module.forward_single_axis(data_u['axial']['img'], axis='axial')
    pred_sagittal = model.module.forward_single_axis(data_u['sagittal']['img'], axis='sagittal')
    pred_coronal = model.module.forward_single_axis(data_u['coronal']['img'], axis='coronal')
    
    weights = None
    if (data_u['axial']['weight'] is not None and 
        data_u['sagittal']['weight'] is not None and 
        data_u['coronal']['weight'] is not None):
        weights = (data_u['axial']['weight'], data_u['sagittal']['weight'], data_u['coronal']['weight'])
    
    cross_consistency = model.module.get_cross_axis_consistency_loss(
        pred_axial, pred_sagittal, pred_coronal, weights
    )
    loss_consistency += cross_consistency

    # 总损失
    lambda_u = cfg.get('lambda_u', 1.0)
    lambda_consistency = cfg.get('lambda_consistency', 0.1)
    
    total_loss = loss_x + lambda_u * loss_u + lambda_consistency * loss_consistency

    return total_loss, loss_x, loss_u, loss_consistency


def validate(model, valloader, criterion_ce, criterion_dice, epoch, cfg, logger, writer):
    """验证函数"""
    model.eval()
    
    dice_scores = []
    
    with torch.no_grad():
        for i, (img, mask) in enumerate(valloader):
            img, mask = img.cuda(), mask.cuda()
            
            # 使用轴向网络进行验证
            pred = model.module.forward_single_axis(img, axis='axial')
            
            # 计算Dice分数
            pred_softmax = F.softmax(pred, dim=1)
            dice = compute_dice_score(pred_softmax, mask, cfg['nclass'])
            dice_scores.append(dice)
    
    mean_dice = np.mean(dice_scores)
    
    if logger:
        logger.info('Validation Dice: {:.4f}'.format(mean_dice))
    
    if writer:
        writer.add_scalar('val/dice', mean_dice, epoch)
    
    return mean_dice


def compute_dice_score(pred, target, num_classes):
    """计算Dice分数"""
    dice_scores = []
    
    for i in range(1, num_classes):  # 跳过背景类
        pred_i = (pred.argmax(dim=1) == i).float()
        target_i = (target == i).float()
        
        intersection = (pred_i * target_i).sum()
        union = pred_i.sum() + target_i.sum()
        
        if union > 0:
            dice = (2.0 * intersection) / union
            dice_scores.append(dice.item())
    
    return np.mean(dice_scores) if dice_scores else 0.0


def lr_scheduler_step(optimizer, epoch, cfg):
    """学习率调度"""
    if cfg.get('lr_scheduler', 'poly') == 'poly':
        lr = cfg['lr'] * (1 - epoch / cfg['epochs']) ** 0.9
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


if __name__ == '__main__':
    main()