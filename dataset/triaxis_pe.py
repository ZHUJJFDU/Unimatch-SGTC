from dataset.transform import random_rot_flip, random_rotate, blur, obtain_cutmix_box

from copy import deepcopy
import math
import numpy as np
import os
from PIL import Image
import random
from scipy.ndimage.interpolation import zoom
from scipy import ndimage
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from torchvision import transforms
import nibabel as nib


class TriAxisPEDataset(Dataset):
    """
    三轴PE（肺栓塞）数据集，支持轴向、矢状面、冠状面的数据加载
    处理128x128x128的3D图像和标签，支持nii.gz格式
    直接使用全分辨率，无需patch提取
    """
    def __init__(self, name, root, mode, axis='axial', size=(128, 128, 128), id_path=None, nsample=None, patch_size=None):
        self.name = name
        self.root = root
        self.mode = mode
        self.axis = axis  # 'axial', 'sagittal', 'coronal'
        self.size = size
        self.patch_size = patch_size
        
        # 设置图像和标签路径
        self.image_dir = os.path.join(root, 'data', 'train', 'image')
        self.label_dir = os.path.join(root, 'data', 'train', 'label')

        if mode == 'train_l' or mode == 'train_u':
            if id_path is not None:
                with open(id_path, 'r') as f:
                    self.ids = f.read().splitlines()
            else:
                # 如果没有提供id_path，扫描目录获取所有文件
                self.ids = self._scan_directory()
            if mode == 'train_l' and nsample is not None:
                self.ids *= math.ceil(nsample / len(self.ids))
                self.ids = self.ids[:nsample]
        else:
            with open('splits/%s/valtest.txt' % name, 'r') as f:
                self.ids = f.read().splitlines()
                
        print(f"Creating dataset with {len(self.ids)} samples")
        
    def _scan_directory(self):
        """扫描目录获取所有样本ID"""
        ids = []
        if os.path.exists(self.image_dir):
            for filename in os.listdir(self.image_dir):
                if filename.endswith('.nii.gz'):
                    # 移除.nii.gz后缀作为ID
                    sample_id = filename.replace('.nii.gz', '')
                    # 检查对应的标签文件是否存在
                    label_path = os.path.join(self.label_dir, filename)
                    if os.path.exists(label_path):
                        ids.append(sample_id)
        return ids
    
    def _resize_volume(self, volume, target_size, is_label=False):
        """调整3D体积尺寸"""
        from scipy.ndimage import zoom
        
        current_size = volume.shape
        zoom_factors = [target_size[i] / current_size[i] for i in range(3)]
        
        if is_label:
            # 对于标签使用最近邻插值
            resized = zoom(volume, zoom_factors, order=0)
        else:
            # 对于图像使用线性插值
            resized = zoom(volume, zoom_factors, order=1)
            
        return resized
    
    def _get_axis_sampling(self, image, label):
        """
        实现轴向采样策略：首末切片有监督，中间切片无监督
        Args:
            image: 3D图像 [H, W, D]
            label: 3D标签 [H, W, D]
        Returns:
            axis_data: 包含三个轴向数据的字典
        """
        H, W, D = image.shape
        axis_data = {}
        
        # X轴（轴向）- 沿第3维度（深度）采样
        axial_slices = []
        axial_labels = []
        axial_supervised = []
        
        # 首末切片有监督
        axial_slices.append(image[:, :, 0])  # 第一个切片
        axial_labels.append(label[:, :, 0])
        axial_supervised.append(1.0)  # 有监督
        
        axial_slices.append(image[:, :, -1])  # 最后一个切片
        axial_labels.append(label[:, :, -1])
        axial_supervised.append(1.0)  # 有监督
        
        # 中间切片无监督（随机选择几个）
        middle_indices = list(range(1, D-1))
        if len(middle_indices) > 0:
            # 随机选择2-4个中间切片
            num_middle = min(4, max(2, len(middle_indices)))
            selected_middle = np.random.choice(middle_indices, num_middle, replace=False)
            
            for idx in selected_middle:
                axial_slices.append(image[:, :, idx])
                axial_labels.append(label[:, :, idx])  # 标签存在但不用于监督
                axial_supervised.append(0.0)  # 无监督
        
        # Y轴（矢状面）- 沿第2维度（宽度）采样
        sagittal_slices = []
        sagittal_labels = []
        sagittal_supervised = []
        
        sagittal_slices.append(image[:, 0, :])  # 第一个切片
        sagittal_labels.append(label[:, 0, :])
        sagittal_supervised.append(1.0)
        
        sagittal_slices.append(image[:, -1, :])  # 最后一个切片
        sagittal_labels.append(label[:, -1, :])
        sagittal_supervised.append(1.0)
        
        # 中间切片
        middle_indices = list(range(1, W-1))
        if len(middle_indices) > 0:
            num_middle = min(4, max(2, len(middle_indices)))
            selected_middle = np.random.choice(middle_indices, num_middle, replace=False)
            
            for idx in selected_middle:
                sagittal_slices.append(image[:, idx, :])
                sagittal_labels.append(label[:, idx, :])
                sagittal_supervised.append(0.0)
        
        # Z轴（冠状面）- 沿第1维度（高度）采样
        coronal_slices = []
        coronal_labels = []
        coronal_supervised = []
        
        coronal_slices.append(image[0, :, :])  # 第一个切片
        coronal_labels.append(label[0, :, :])
        coronal_supervised.append(1.0)
        
        coronal_slices.append(image[-1, :, :])  # 最后一个切片
        coronal_labels.append(label[-1, :, :])
        coronal_supervised.append(1.0)
        
        # 中间切片
        middle_indices = list(range(1, H-1))
        if len(middle_indices) > 0:
            num_middle = min(4, max(2, len(middle_indices)))
            selected_middle = np.random.choice(middle_indices, num_middle, replace=False)
            
            for idx in selected_middle:
                coronal_slices.append(image[idx, :, :])
                coronal_labels.append(label[idx, :, :])
                coronal_supervised.append(0.0)
        
        # 堆叠切片
        axis_data['axial'] = {
            'image': np.stack(axial_slices, axis=0),  # [N, H, W]
            'label': np.stack(axial_labels, axis=0),
            'supervised_mask': np.array(axial_supervised)
        }
        
        axis_data['sagittal'] = {
            'image': np.stack(sagittal_slices, axis=0),  # [N, H, D]
            'label': np.stack(sagittal_labels, axis=0),
            'supervised_mask': np.array(sagittal_supervised)
        }
        
        axis_data['coronal'] = {
            'image': np.stack(coronal_slices, axis=0),  # [N, W, D]
            'label': np.stack(coronal_labels, axis=0),
            'supervised_mask': np.array(coronal_supervised)
        }
        
        return axis_data
    
    def _get_axis_view(self, img, mask):
        """根据轴向获取对应的视图"""
        if self.axis == 'axial':
            # 轴向视图 (z轴方向的切片)
            return img, mask
        elif self.axis == 'sagittal':
            # 矢状视图 (x轴方向的切片)
            img = np.transpose(img, (1, 2, 0))
            mask = np.transpose(mask, (1, 2, 0))
            return img, mask
        elif self.axis == 'coronal':
            # 冠状视图 (y轴方向的切片)
            img = np.transpose(img, (0, 2, 1))
            mask = np.transpose(mask, (0, 2, 1))
            return img, mask
        else:
            raise ValueError(f"Unsupported axis: {self.axis}")

    def _get_axis_weight(self, shape):
        """为不同轴向生成权重掩码，用于跨轴一致性"""
        weight = np.zeros(shape)
        
        if self.axis == 'axial':
            # 轴向：在中心的x和y切片设置权重
            weight[shape[0] // 2, :, :] = 1
            weight[:, shape[1] // 2, :] = 1
        elif self.axis == 'sagittal':
            # 矢状：在特定深度和中心y切片设置权重
            if shape[2] > 32:
                weight[:, :, 32] = 1
            weight[:, shape[1] // 2, :] = 1
        elif self.axis == 'coronal':
            # 冠状：在特定深度和中心x切片设置权重
            if shape[2] > 32:
                weight[:, :, 32] = 1
            weight[shape[0] // 2, :, :] = 1
            
        return weight

    def _prepare_full_resolution(self, img, mask):
        """直接使用全分辨率128×128×128，无需patch提取"""
        # 确保图像尺寸为128×128×128
        if img.shape != self.size:
            img = self._resize_volume(img, self.size)
            mask = self._resize_volume(mask, self.size, is_label=True)
        
        # 生成权重掩码
        weight = self._get_axis_weight(img.shape)
        
        return img, mask, weight

    def __getitem__(self, idx):
        id = self.ids[idx]
        
        # 加载nii.gz文件
        image_path = os.path.join(self.image_dir, f"{id}.nii.gz")
        label_path = os.path.join(self.label_dir, f"{id}.nii.gz")
        
        # 使用nibabel加载nii.gz文件
        image_nii = nib.load(image_path)
        label_nii = nib.load(label_path)
        
        image = image_nii.get_fdata().astype(np.float32)
        label = label_nii.get_fdata().astype(np.int64)
        
        # 确保图像尺寸为128x128x128
        if image.shape != self.size:
            image = self._resize_volume(image, self.size)
            label = self._resize_volume(label, self.size, is_label=True)
        
        # 获取三个轴向的视图和采样策略
        axis_data = self._get_axis_sampling(image, label)
        
        sample = {
            'image_axial': axis_data['axial']['image'],
            'label_axial': axis_data['axial']['label'],
            'image_sagittal': axis_data['sagittal']['image'],
            'label_sagittal': axis_data['sagittal']['label'],
            'image_coronal': axis_data['coronal']['image'],
            'label_coronal': axis_data['coronal']['label'],
            'supervised_mask_axial': axis_data['axial']['supervised_mask'],
            'supervised_mask_sagittal': axis_data['sagittal']['supervised_mask'],
            'supervised_mask_coronal': axis_data['coronal']['supervised_mask'],
            'idx': idx
        }
        
        # 简单的数据增强（可选）
        if self.mode == 'train_l' or self.mode == 'train_u':
            # 这里可以添加数据增强，暂时跳过
            pass
            
        return sample

    def __len__(self):
        return len(self.ids)


class MultiAxisPEDataset:
    """
    多轴PE（肺栓塞）数据集管理器，同时管理三个轴向的数据集
    """
    def __init__(self, name, root, mode, size=None, id_path=None, nsample=None, patch_size=None):
        self.axial_dataset = TriAxisPEDataset(name, root, mode, 'axial', size, id_path, nsample, patch_size)
        self.sagittal_dataset = TriAxisPEDataset(name, root, mode, 'sagittal', size, id_path, nsample, patch_size)
        self.coronal_dataset = TriAxisPEDataset(name, root, mode, 'coronal', size, id_path, nsample, patch_size)
        
    def get_datasets(self):
        """返回三个轴向的数据集"""
        return {
            'axial': self.axial_dataset,
            'sagittal': self.sagittal_dataset,
            'coronal': self.coronal_dataset
        }