#!/usr/bin/env python3
"""
TransAxis: Tri-Axis Collaborative Semi-Supervised Medical Image Segmentation
Main training script for tri-axial collaborative learning
"""

import argparse
import logging
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from dataset.triaxis_pe import MultiAxisPEDataset, TriAxisPEDataset
from model.triaxis_unet import TriAxisUNet
from util.losses import DiceLoss
from util.scale_adaptive import ScaleAdaptivePatchExtractor


def get_args():
    parser = argparse.ArgumentParser(description='TransAxis Training')
    parser.add_argument('--config', type=str, default='configs/triaxis_acdc.yaml',
                        help='Path to config file')
    parser.add_argument('--data-root', type=str, default='/path/to/acdc/data',
                        help='Path to dataset root')
    parser.add_argument('--save-path', type=str, default='./checkpoints',
                        help='Path to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--local_rank', type=int, default=0,
                        help='Local rank for distributed training')
    parser.add_argument('--world-size', type=int, default=1,
                        help='Number of processes for distributed training')
    parser.add_argument('--rank', type=int, default=0,
                        help='Global rank for distributed training')
    parser.add_argument('--dist-url', type=str, default='env://',
                        help='URL for distributed training')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode')
    
    return parser.parse_args()


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_logging(rank, log_dir):
    """Setup logging configuration"""
    if rank == 0:
        os.makedirs(log_dir, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(log_dir, 'train.log')),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(level=logging.WARNING)


def setup_distributed(rank, world_size, dist_url):
    """Setup distributed training"""
    if world_size > 1:
        dist.init_process_group(
            backend='nccl',
            init_method=dist_url,
            world_size=world_size,
            rank=rank
        )
        torch.cuda.set_device(rank)


def cleanup_distributed():
    """Cleanup distributed training"""
    if dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def create_model(config, device):
    """Create TriAxisUNet model"""
    model = TriAxisUNet(
        in_channels=config['model']['in_channels'],
        n_classes=config['nclass'],
        feature_channels=config['model']['feature_channels'],
        bilinear=config['model']['bilinear'],
        dropout=config['model']['dropout']
    )
    
    if config.get('sync_bn', True) and torch.cuda.device_count() > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    
    model = model.to(device)
    return model


def create_optimizers(model, config):
    """Create optimizers for different components"""
    # Separate optimizers for each axis and fusion network
    params_axial = list(model.axial_net.parameters())
    params_sagittal = list(model.sagittal_net.parameters())
    params_coronal = list(model.coronal_net.parameters())
    params_fusion = list(model.fusion_net.parameters()) + list(model.alignment_net.parameters())
    
    optimizer_axial = torch.optim.SGD(
        params_axial,
        lr=config['lr'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay']
    )
    
    optimizer_sagittal = torch.optim.SGD(
        params_sagittal,
        lr=config['lr'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay']
    )
    
    optimizer_coronal = torch.optim.SGD(
        params_coronal,
        lr=config['lr'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay']
    )
    
    optimizer_fusion = torch.optim.SGD(
        params_fusion,
        lr=config['lr'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay']
    )
    
    return {
        'axial': optimizer_axial,
        'sagittal': optimizer_sagittal,
        'coronal': optimizer_coronal,
        'fusion': optimizer_fusion
    }


def create_lr_schedulers(optimizers, config):
    """Create learning rate schedulers"""
    schedulers = {}
    for name, optimizer in optimizers.items():
        if config['lr_scheduler'] == 'poly':
            scheduler = torch.optim.lr_scheduler.PolynomialLR(
                optimizer,
                total_iters=config['epochs'],
                power=0.9
            )
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=100,
                gamma=0.1
            )
        schedulers[name] = scheduler
    
    return schedulers


def create_datasets(config):
    """Create training and validation datasets"""
    # Training datasets (labeled and unlabeled)
    train_dataset_l = MultiAxisPEDataset(
        data_root=config['data_root'],
        mode='train_l',
        patch_size=None,  # 不使用patch提取，直接全分辨率
        crop_size=config['crop_size']
    )
    
    train_dataset_u = MultiAxisPEDataset(
        data_root=config['data_root'],
        mode='train_u',
        patch_size=None,  # 不使用patch提取，直接全分辨率
        crop_size=config['crop_size']
    )
    
    # Validation dataset
    val_dataset = TriAxisPEDataset(
        data_root=config['data_root'],
        mode='val',
        axis='axial',  # Use axial for validation
        patch_size=None  # 不使用patch提取，直接全分辨率
    )
    
    return train_dataset_l, train_dataset_u, val_dataset


def create_data_loaders(datasets, config, world_size, rank):
    """Create data loaders"""
    train_dataset_l, train_dataset_u, val_dataset = datasets
    
    # Samplers for distributed training
    if world_size > 1:
        train_sampler_l = DistributedSampler(train_dataset_l, num_replicas=world_size, rank=rank)
        train_sampler_u = DistributedSampler(train_dataset_u, num_replicas=world_size, rank=rank)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank)
    else:
        train_sampler_l = None
        train_sampler_u = None
        val_sampler = None
    
    # Data loaders
    train_loader_l = DataLoader(
        train_dataset_l,
        batch_size=config['batch_size'],
        shuffle=(train_sampler_l is None),
        sampler=train_sampler_l,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        drop_last=True
    )
    
    train_loader_u = DataLoader(
        train_dataset_u,
        batch_size=config['batch_size'],
        shuffle=(train_sampler_u is None),
        sampler=train_sampler_u,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        sampler=val_sampler,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory']
    )
    
    return train_loader_l, train_loader_u, val_loader


def train_step(model, batch_l, batch_u, optimizers, criterion_ce, criterion_dice, 
               config, device, scale_extractor=None):
    """单个训练步骤 - 支持轴向采样策略"""
    model.train()
    
    # Zero gradients
    for optimizer in optimizers.values():
        optimizer.zero_grad()
    
    # 处理有标签数据 - 支持多切片格式
    images_l = {}
    labels_l = {}
    supervised_masks = {}
    
    for axis in ['axial', 'sagittal', 'coronal']:
        # 图像和标签可能是 [B, N, H, W] 格式
        axis_images = batch_l[axis]['image'].to(device)
        axis_labels = batch_l[axis]['label'].to(device)
        
        if len(axis_images.shape) == 4:  # [B, N, H, W]
            B, N, H, W = axis_images.shape
            images_l[axis] = axis_images.view(B*N, 1, H, W)
            labels_l[axis] = axis_labels.view(B*N, H, W)
            
            # 监督掩码 - 标识哪些切片有标签
            if 'supervised_mask' in batch_l[axis]:
                supervised_masks[axis] = batch_l[axis]['supervised_mask'].to(device).view(B*N)
            else:
                supervised_masks[axis] = torch.ones(B*N, device=device)
        else:  # [B, 1, H, W]
            images_l[axis] = axis_images
            labels_l[axis] = axis_labels.squeeze(1) if len(axis_labels.shape) == 4 else axis_labels
            supervised_masks[axis] = torch.ones(axis_images.shape[0], device=device)
    
    # 处理无标签数据
    images_u = {}
    for axis in ['axial', 'sagittal', 'coronal']:
        axis_images = batch_u[axis]['image'].to(device)
        if len(axis_images.shape) == 4:  # [B, N, H, W]
            B, N, H, W = axis_images.shape
            images_u[axis] = axis_images.view(B*N, 1, H, W)
        else:
            images_u[axis] = axis_images
    
    # 权重处理
    weights_l = {axis: batch_l[axis].get('weight', torch.ones_like(supervised_masks[axis])).to(device) for axis in ['axial', 'sagittal', 'coronal']}
    weights_u = {axis: batch_u[axis].get('weight', torch.ones(images_u[axis].shape[0], device=device)).to(device) for axis in ['axial', 'sagittal', 'coronal']}
    
    # Forward pass for labeled data
    outputs_l, entropy_weights_l = model(images_l, weights_l)
    
    # 计算监督损失 - 只对有监督的切片计算损失
    loss_sup = 0
    supervised_count = 0
    
    for axis in ['axial', 'sagittal', 'coronal']:
        # 获取有监督的切片掩码
        sup_mask = supervised_masks[axis] > 0.5  # 布尔掩码
        
        if sup_mask.sum() > 0:  # 如果有有监督的切片
            # 只对有监督的切片计算损失
            axis_pred = outputs_l[axis][sup_mask]  # [N_sup, C, H, W]
            axis_target = labels_l[axis][sup_mask]  # [N_sup, H, W]
            
            loss_ce = criterion_ce(axis_pred, axis_target)
            loss_dice = criterion_dice(axis_pred, axis_target)
            loss_sup += (loss_ce + loss_dice) * weights_l[axis][sup_mask].mean()
            supervised_count += 1
    
    if supervised_count > 0:
        loss_sup /= supervised_count
    
    # Forward pass for unlabeled data
    with torch.no_grad():
        outputs_u_weak, entropy_weights_u = model(images_u, weights_u)
        pseudo_labels = {}
        confidence_masks = {}
        
        for axis in ['axial', 'sagittal', 'coronal']:
            probs = F.softmax(outputs_u_weak[axis], dim=1)
            max_probs, pseudo_labels[axis] = torch.max(probs, dim=1)
            # Apply confidence threshold
            confidence_masks[axis] = max_probs > config['confidence_threshold']
            pseudo_labels[axis] = pseudo_labels[axis] * confidence_masks[axis]
    
    # Strong augmentation for unlabeled data (implement CutMix)
    images_u_strong = {}
    for axis in ['axial', 'sagittal', 'coronal']:
        if random.random() < config['augmentation']['cutmix_prob']:
            images_u_strong[axis] = model.apply_cutmix(images_u[axis], batch_u[axis]['cutmix_box'])
        else:
            images_u_strong[axis] = images_u[axis]
    
    outputs_u_strong, _ = model(images_u_strong, weights_u)
    
    # Unsupervised consistency loss - 只对高置信度的伪标签计算损失
    loss_consistency = 0
    for axis in ['axial', 'sagittal', 'coronal']:
        if confidence_masks[axis].sum() > 0:
            conf_mask = confidence_masks[axis]
            loss_consistency += criterion_ce(outputs_u_strong[axis][conf_mask], pseudo_labels[axis][conf_mask]) * weights_u[axis][conf_mask].mean()
    
    # Cross-axis consistency loss
    loss_cross_axis = model.cross_axis_consistency_loss(outputs_l, weights_l)
    
    # Intra-axis consistency loss
    loss_intra_axis = model.intra_axis_consistency_loss(outputs_u_weak, outputs_u_strong, weights_u)
    
    # Total loss
    total_loss = (loss_sup + 
                  config['lambda_u'] * loss_consistency +
                  config['lambda_cross_axis'] * loss_cross_axis +
                  config['lambda_intra_axis'] * loss_intra_axis)
    
    # Backward pass
    total_loss.backward()
    
    # Gradient clipping
    if config.get('grad_clip', 0) > 0:
        for optimizer in optimizers.values():
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
    
    # Update parameters
    for optimizer in optimizers.values():
        optimizer.step()
    
    return {
        'total_loss': total_loss.item(),
        'sup_loss': loss_sup.item(),
        'consistency_loss': loss_consistency.item(),
        'cross_axis_loss': loss_cross_axis.item(),
        'intra_axis_loss': loss_intra_axis.item()
    }


def validate(model, val_loader, criterion_ce, criterion_dice, device):
    """Validation function"""
    model.eval()
    total_loss = 0
    dice_scores = []
    
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            weights = batch['weight'].to(device)
            
            # Create input dict for single axis
            images_dict = {'axial': images}
            weights_dict = {'axial': weights}
            
            outputs, _ = model(images_dict, weights_dict)
            output = outputs['axial']
            
            # Compute loss
            loss_ce = criterion_ce(output, labels)
            loss_dice = criterion_dice(output, labels)
            total_loss += (loss_ce + loss_dice).item()
            
            # Compute Dice score
            pred = torch.argmax(output, dim=1)
            dice = compute_dice_score(pred, labels)
            dice_scores.append(dice)
    
    avg_loss = total_loss / len(val_loader)
    avg_dice = np.mean(dice_scores)
    
    return avg_loss, avg_dice


def compute_dice_score(pred, target, num_classes=4):
    """Compute Dice score"""
    dice_scores = []
    for i in range(1, num_classes):  # Skip background
        pred_i = (pred == i).float()
        target_i = (target == i).float()
        
        intersection = (pred_i * target_i).sum()
        union = pred_i.sum() + target_i.sum()
        
        if union > 0:
            dice = (2.0 * intersection) / union
            dice_scores.append(dice.item())
    
    return np.mean(dice_scores) if dice_scores else 0.0


def save_checkpoint(model, optimizers, schedulers, epoch, best_dice, save_path, is_best=False):
    """Save checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dicts': {name: opt.state_dict() for name, opt in optimizers.items()},
        'scheduler_state_dicts': {name: sch.state_dict() for name, sch in schedulers.items()},
        'best_dice': best_dice
    }
    
    os.makedirs(save_path, exist_ok=True)
    
    # Save regular checkpoint
    torch.save(checkpoint, os.path.join(save_path, f'checkpoint_epoch_{epoch}.pth'))
    
    # Save best checkpoint
    if is_best:
        torch.save(checkpoint, os.path.join(save_path, 'best_checkpoint.pth'))


def main_worker(rank, world_size, args, config):
    """Main worker function for distributed training"""
    # Setup distributed training
    setup_distributed(rank, world_size, args.dist_url)
    
    # Setup logging
    setup_logging(rank, config['logging']['log_dir'])
    
    # Set device
    device = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = create_model(config, device)
    
    # Wrap model for distributed training
    if world_size > 1:
        model = DDP(model, device_ids=[rank])
    
    # Create optimizers and schedulers
    optimizers = create_optimizers(model, config)
    schedulers = create_lr_schedulers(optimizers, config)
    
    # Create loss functions
    criterion_ce = torch.nn.CrossEntropyLoss(ignore_index=255)
    criterion_dice = DiceLoss(n_classes=config['nclass'])
    
    # Create datasets and data loaders
    datasets = create_datasets(config)
    train_loader_l, train_loader_u, val_loader = create_data_loaders(
        datasets, config, world_size, rank
    )
    
    # Create scale-adaptive patch extractor if enabled
    scale_extractor = None
    if config.get('scale_adaptive', {}).get('enabled', False):
        scale_extractor = ScaleAdaptivePatchExtractor(
            base_patch_size=config['scale_adaptive']['base_patch_size'],
            scale_factors=config['scale_adaptive']['scale_factors'],
            min_patch_size=config['scale_adaptive']['min_patch_size'],
            max_patch_size=config['scale_adaptive']['max_patch_size']
        )
    
    # Setup tensorboard writer
    writer = None
    if rank == 0 and config['logging']['tensorboard']:
        writer = SummaryWriter(log_dir=config['logging']['log_dir'])
    
    # Training loop
    best_dice = 0.0
    start_epoch = 0
    
    # Resume from checkpoint if specified
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint['optimizer_state_dicts'][name])
        for name, scheduler in schedulers.items():
            scheduler.load_state_dict(checkpoint['scheduler_state_dicts'][name])
        start_epoch = checkpoint['epoch'] + 1
        best_dice = checkpoint['best_dice']
        logging.info(f"Resumed training from epoch {start_epoch}")
    
    # Training loop
    for epoch in range(start_epoch, config['epochs']):
        if world_size > 1:
            train_loader_l.sampler.set_epoch(epoch)
            train_loader_u.sampler.set_epoch(epoch)
        
        # Training
        model.train()
        epoch_losses = {'total': 0, 'sup': 0, 'consistency': 0, 'cross_axis': 0, 'intra_axis': 0}
        
        for i, (batch_l, batch_u) in enumerate(zip(train_loader_l, train_loader_u)):
            losses = train_step(
                model, batch_l, batch_u, optimizers, criterion_ce, criterion_dice,
                config, device, scale_extractor
            )
            
            for key in epoch_losses:
                if key in losses:
                    epoch_losses[key] += losses[key]
            
            if rank == 0 and i % config['print_freq'] == 0:
                logging.info(
                    f'Epoch [{epoch}/{config["epochs"]}] '
                    f'Step [{i}/{len(train_loader_l)}] '
                    f'Loss: {losses["total_loss"]:.4f}'
                )
        
        # Update learning rate
        for scheduler in schedulers.values():
            scheduler.step()
        
        # Validation
        if epoch % config['val_freq'] == 0:
            val_loss, val_dice = validate(model, val_loader, criterion_ce, criterion_dice, device)
            
            if rank == 0:
                logging.info(
                    f'Epoch [{epoch}/{config["epochs"]}] '
                    f'Val Loss: {val_loss:.4f} '
                    f'Val Dice: {val_dice:.4f}'
                )
                
                # Tensorboard logging
                if writer:
                    writer.add_scalar('Loss/Train', epoch_losses['total'] / len(train_loader_l), epoch)
                    writer.add_scalar('Loss/Val', val_loss, epoch)
                    writer.add_scalar('Dice/Val', val_dice, epoch)
                
                # Save checkpoint
                is_best = val_dice > best_dice
                if is_best:
                    best_dice = val_dice
                
                if epoch % config['save_freq'] == 0 or is_best:
                    save_checkpoint(
                        model, optimizers, schedulers, epoch, best_dice,
                        args.save_path, is_best
                    )
    
    # Cleanup
    if writer:
        writer.close()
    cleanup_distributed()


def main():
    """Main function"""
    args = get_args()
    config = load_config(args.config)
    
    # Set random seed
    set_seed(args.seed)
    
    # Update config with command line arguments
    if args.data_root:
        config['data_root'] = args.data_root
    
    # Print configuration
    if args.rank == 0:
        print("Configuration:")
        print(yaml.dump(config, default_flow_style=False))
    
    # Launch training
    if args.world_size > 1:
        mp.spawn(
            main_worker,
            args=(args.world_size, args, config),
            nprocs=args.world_size,
            join=True
        )
    else:
        main_worker(0, 1, args, config)


if __name__ == '__main__':
    main()