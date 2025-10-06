#!/usr/bin/env python3
"""
三轴协作学习训练示例脚本
演示如何使用128x128x128的3D图像进行训练
支持轴向采样策略：首末切片有监督，中间切片无监督
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import yaml
from pathlib import Path

# 添加项目路径
sys.path.append(str(Path(__file__).parent))

from model.triaxis_unet import TriAxisUNet
from dataset.triaxis_pe import TriAxisPEDataset
from util.utils import DiceLoss


def create_dummy_data():
    """创建虚拟数据用于演示"""
    print("Creating dummy data for demonstration...")
    
    # 创建数据目录
    data_dir = Path("data/train")
    image_dir = data_dir / "image"
    label_dir = data_dir / "label"
    
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建几个虚拟的nii.gz文件
    try:
        import nibabel as nib
        # 如果有nibabel，创建真正的nii.gz文件
        for i in range(3):
            # 创建128x128x128的虚拟图像和标签
            image = np.random.randn(128, 128, 128).astype(np.float32)
            label = np.random.randint(0, 4, (128, 128, 128)).astype(np.uint8)
            
            # 创建nibabel图像对象
            image_nii = nib.Nifti1Image(image, affine=np.eye(4))
            label_nii = nib.Nifti1Image(label, affine=np.eye(4))
            
            # 保存为.nii.gz文件
            nib.save(image_nii, image_dir / f"patient_{i:03d}.nii.gz")
            nib.save(label_nii, label_dir / f"patient_{i:03d}.nii.gz")
    except ImportError:
        # 如果没有nibabel，使用pickle格式
        import pickle
        for i in range(3):
            image = np.random.randn(128, 128, 128).astype(np.float32)
            label = np.random.randint(0, 4, (128, 128, 128)).astype(np.int64)
            
            with open(image_dir / f"patient_{i:03d}.nii.gz", 'wb') as f:
                pickle.dump(image, f)
            with open(label_dir / f"patient_{i:03d}.nii.gz", 'wb') as f:
                pickle.dump(label, f)
    
    print(f"Created dummy data in {data_dir}")
    return "."  # 返回项目根目录


class DummyNibabelLoader:
    """虚拟的nibabel加载器，用于演示"""
    def __init__(self, data):
        self.data = data
    
    def get_fdata(self):
        return self.data


def mock_nib_load(filepath):
    """模拟nibabel.load函数"""
    if os.path.exists(filepath):
        try:
            # 首先尝试使用真正的nibabel加载
            import nibabel as nib
            return nib.load(filepath)
        except:
            # 如果失败，尝试使用pickle加载
            try:
                import pickle
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                return DummyNibabelLoader(data)
            except:
                raise ValueError(f"Cannot load file: {filepath}")
    else:
        raise FileNotFoundError(f"File not found: {filepath}")


def setup_model_and_optimizer(device, num_classes=4):
    """设置模型和优化器"""
    print("Setting up model and optimizer...")
    
    # 创建三轴UNet模型
    model = TriAxisUNet(in_chns=1, class_num=num_classes)
    model = model.to(device)
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    # 损失函数
    criterion_ce = nn.CrossEntropyLoss()
    criterion_dice = DiceLoss(num_classes)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    return model, optimizer, criterion_ce, criterion_dice


def create_data_loaders(data_root, batch_size=1):
    """创建数据加载器"""
    print("Creating data loaders...")
    
    # 临时替换nibabel.load
    import dataset.triaxis_pe as triaxis_module
    original_nib_load = triaxis_module.nib.load
    triaxis_module.nib.load = mock_nib_load
    
    try:
        # 创建数据集
        train_dataset = TriAxisPEDataset(
            name='pe',
            root=data_root,
            mode='train_l',
            size=(128, 128, 128)
        )
        
        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # 设为0避免多进程问题
            pin_memory=True
        )
        
        print(f"Created data loader with {len(train_dataset)} samples")
        return train_loader
        
    finally:
        # 恢复原始函数
        triaxis_module.nib.load = original_nib_load


def train_one_epoch(model, train_loader, optimizer, criterion_ce, criterion_dice, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    supervised_loss_total = 0.0
    consistency_loss_total = 0.0
    
    print(f"\nEpoch {epoch + 1} Training:")
    
    for batch_idx, batch in enumerate(train_loader):
        try:
            optimizer.zero_grad()
            
            # 处理批次数据
            images = {}
            labels = {}
            supervised_masks = {}
            
            for axis in ['axial', 'sagittal', 'coronal']:
                # 获取轴向数据 [B, N, H, W]
                axis_images = batch[f'image_{axis}'].to(device)
                axis_labels = batch[f'label_{axis}'].to(device)
                axis_supervised = batch[f'supervised_mask_{axis}'].to(device)
                
                B, N, H, W = axis_images.shape
                
                # 重塑为 [B*N, 1, H, W]
                images[axis] = axis_images.view(B*N, 1, H, W)
                labels[axis] = axis_labels.view(B*N, H, W)
                supervised_masks[axis] = axis_supervised.view(B*N)
            
            # 前向传播
            outputs = model(
                images['axial'],
                images['sagittal'],
                images['coronal']
            )
            
            # 计算监督损失
            supervised_loss = 0.0
            supervised_count = 0
            
            for axis in ['axial', 'sagittal', 'coronal']:
                # 只对有监督的切片计算损失
                sup_mask = supervised_masks[axis] > 0.5
                
                if sup_mask.sum() > 0:
                    axis_pred = outputs[axis][sup_mask]
                    axis_target = labels[axis][sup_mask]
                    
                    loss_ce = criterion_ce(axis_pred, axis_target)
                    # 为DiceLoss添加通道维度
                    axis_target_dice = axis_target.unsqueeze(1)  # [B, H, W] -> [B, 1, H, W]
                    loss_dice = criterion_dice(axis_pred, axis_target_dice, softmax=True)
                    supervised_loss += (loss_ce + loss_dice)
                    supervised_count += 1
            
            if supervised_count > 0:
                supervised_loss /= supervised_count
            
            # 计算跨轴一致性损失
            consistency_loss = model.get_cross_axis_consistency_loss(
                outputs['axial'],
                outputs['sagittal'],
                outputs['coronal']
            )
            
            # 总损失
            total_batch_loss = supervised_loss + 0.1 * consistency_loss
            
            # 反向传播
            total_batch_loss.backward()
            optimizer.step()
            
            # 累计损失
            total_loss += total_batch_loss.item()
            supervised_loss_total += supervised_loss.item()
            consistency_loss_total += consistency_loss.item()
            
            print(f"  Batch {batch_idx + 1}: "
                  f"Total Loss: {total_batch_loss.item():.4f}, "
                  f"Sup Loss: {supervised_loss.item():.4f}, "
                  f"Cons Loss: {consistency_loss.item():.4f}")
            
        except Exception as e:
            print(f"Error in batch {batch_idx}: {e}")
            continue
    
    avg_total_loss = total_loss / len(train_loader)
    avg_sup_loss = supervised_loss_total / len(train_loader)
    avg_cons_loss = consistency_loss_total / len(train_loader)
    
    print(f"Epoch {epoch + 1} Summary:")
    print(f"  Average Total Loss: {avg_total_loss:.4f}")
    print(f"  Average Supervised Loss: {avg_sup_loss:.4f}")
    print(f"  Average Consistency Loss: {avg_cons_loss:.4f}")
    
    return avg_total_loss


def main():
    """主训练函数"""
    print("="*60)
    print("三轴协作学习训练示例")
    print("="*60)
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建虚拟数据
    data_root = create_dummy_data()
    
    # 设置模型和优化器
    model, optimizer, criterion_ce, criterion_dice = setup_model_and_optimizer(device)
    
    # 创建数据加载器
    try:
        train_loader = create_data_loaders(data_root, batch_size=1)
    except Exception as e:
        print(f"Error creating data loader: {e}")
        print("This is expected since we're using dummy data.")
        print("In real usage, place your .nii.gz files in data/train/image/ and data/train/label/")
        return
    
    # 训练循环
    num_epochs = 2  # 演示用，只训练2个epoch
    
    for epoch in range(num_epochs):
        try:
            avg_loss = train_one_epoch(
                model, train_loader, optimizer, 
                criterion_ce, criterion_dice, device, epoch
            )
            
            # 保存检查点
            if (epoch + 1) % 1 == 0:
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_loss,
                }
                torch.save(checkpoint, f'checkpoint_epoch_{epoch + 1}.pth')
                print(f"Checkpoint saved: checkpoint_epoch_{epoch + 1}.pth")
                
        except Exception as e:
            print(f"Error in epoch {epoch + 1}: {e}")
            continue
    
    print("\n" + "="*60)
    print("训练完成！")
    print("="*60)
    print("\n使用说明：")
    print("1. 将您的128x128x128的3D nii.gz图像文件放在 data/train/image/ 目录下")
    print("2. 将对应的标签文件放在 data/train/label/ 目录下")
    print("3. 确保图像和标签文件名一致（除了路径）")
    print("4. 运行 python train_example.py 开始训练")
    print("\n模型特点：")
    print("- 支持三轴协作学习（轴向、矢状面、冠状面）")
    print("- 首末切片有监督训练，中间切片无监督训练")
    print("- 跨轴一致性约束提高分割精度")
    print("- 自适应尺度patch提取策略")


if __name__ == "__main__":
    main()