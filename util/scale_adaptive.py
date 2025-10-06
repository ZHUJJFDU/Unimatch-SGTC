import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from scipy.ndimage import zoom


class ScaleAdaptivePatchExtractor:
    """
    Scale-Adaptive Patch Extraction策略
    根据图像内容和病变区域自适应调整patch大小和采样策略
    """
    
    def __init__(self, base_patch_size=(112, 112, 80), scale_factors=[0.8, 1.0, 1.2], 
                 min_patch_size=(64, 64, 48), max_patch_size=(160, 160, 112)):
        self.base_patch_size = base_patch_size
        self.scale_factors = scale_factors
        self.min_patch_size = min_patch_size
        self.max_patch_size = max_patch_size
        
    def extract_adaptive_patches(self, image, label=None, num_patches=1, mode='train'):
        """
        自适应提取patches
        Args:
            image: 输入图像 [H, W, D]
            label: 标签（可选） [H, W, D]
            num_patches: 提取的patch数量
            mode: 'train' 或 'val'
        Returns:
            patches: 提取的patches列表
            patch_info: patch信息（位置、尺寸等）
        """
        patches = []
        patch_info = []
        
        for i in range(num_patches):
            # 选择尺度因子
            scale_factor = self._select_scale_factor(image, label, mode)
            
            # 计算patch尺寸
            patch_size = self._compute_patch_size(scale_factor)
            
            # 选择采样位置
            position = self._select_patch_position(image, label, patch_size, mode)
            
            # 提取patch
            patch_data = self._extract_patch(image, label, position, patch_size)
            
            patches.append(patch_data)
            patch_info.append({
                'position': position,
                'patch_size': patch_size,
                'scale_factor': scale_factor
            })
        
        return patches, patch_info
    
    def _select_scale_factor(self, image, label, mode):
        """选择尺度因子"""
        if mode == 'val':
            return 1.0  # 验证时使用固定尺度
        
        if label is not None:
            # 基于标签信息选择尺度
            foreground_ratio = np.sum(label > 0) / label.size
            
            if foreground_ratio < 0.1:
                # 前景较少，使用较大尺度获取更多上下文
                return random.choice([1.0, 1.2])
            elif foreground_ratio > 0.5:
                # 前景较多，使用较小尺度关注细节
                return random.choice([0.8, 1.0])
            else:
                # 平衡情况，随机选择
                return random.choice(self.scale_factors)
        else:
            # 无标签情况，基于图像特征选择
            intensity_var = np.var(image)
            
            if intensity_var < 0.01:
                # 低对比度，使用较大尺度
                return random.choice([1.0, 1.2])
            else:
                # 高对比度，可以使用较小尺度
                return random.choice(self.scale_factors)
    
    def _compute_patch_size(self, scale_factor):
        """计算patch尺寸"""
        patch_size = tuple(int(s * scale_factor) for s in self.base_patch_size)
        
        # 确保在合理范围内
        patch_size = tuple(
            max(min_s, min(max_s, p_s)) 
            for p_s, min_s, max_s in zip(patch_size, self.min_patch_size, self.max_patch_size)
        )
        
        return patch_size
    
    def _select_patch_position(self, image, label, patch_size, mode):
        """选择patch位置"""
        h, w, d = image.shape
        ph, pw, pd = patch_size
        
        if mode == 'val':
            # 验证时使用中心裁剪
            start_h = max(0, (h - ph) // 2)
            start_w = max(0, (w - pw) // 2)
            start_d = max(0, (d - pd) // 2)
            return (start_h, start_w, start_d)
        
        # 训练时的自适应采样
        if label is not None:
            # 基于标签的重要性采样
            return self._importance_sampling(image, label, patch_size)
        else:
            # 随机采样
            return self._random_sampling(image, patch_size)
    
    def _importance_sampling(self, image, label, patch_size):
        """基于重要性的采样"""
        h, w, d = image.shape
        ph, pw, pd = patch_size
        
        # 计算每个可能位置的重要性分数
        importance_map = self._compute_importance_map(image, label, patch_size)
        
        # 基于重要性分数进行采样
        if np.sum(importance_map) > 0:
            # 归一化为概率分布
            prob_map = importance_map / np.sum(importance_map)
            
            # 展平并采样
            flat_prob = prob_map.flatten()
            indices = np.arange(len(flat_prob))
            selected_idx = np.random.choice(indices, p=flat_prob)
            
            # 转换回3D坐标
            valid_positions = np.where(importance_map > 0)
            if len(valid_positions[0]) > 0:
                idx = selected_idx % len(valid_positions[0])
                start_h = valid_positions[0][idx]
                start_w = valid_positions[1][idx]
                start_d = valid_positions[2][idx]
                return (start_h, start_w, start_d)
        
        # 如果重要性采样失败，回退到随机采样
        return self._random_sampling(image, patch_size)
    
    def _compute_importance_map(self, image, label, patch_size):
        """计算重要性地图"""
        h, w, d = image.shape
        ph, pw, pd = patch_size
        
        # 确保patch不超出边界
        max_h = max(1, h - ph + 1)
        max_w = max(1, w - pw + 1)
        max_d = max(1, d - pd + 1)
        
        importance_map = np.zeros((max_h, max_w, max_d))
        
        for i in range(max_h):
            for j in range(max_w):
                for k in range(max_d):
                    # 计算该位置patch的重要性分数
                    patch_label = label[i:i+ph, j:j+pw, k:k+pd]
                    patch_image = image[i:i+ph, j:j+pw, k:k+pd]
                    
                    # 前景比例
                    foreground_ratio = np.sum(patch_label > 0) / patch_label.size
                    
                    # 边界信息
                    boundary_score = self._compute_boundary_score(patch_label)
                    
                    # 图像复杂度
                    complexity_score = np.var(patch_image)
                    
                    # 综合重要性分数
                    importance_map[i, j, k] = (
                        foreground_ratio * 0.5 + 
                        boundary_score * 0.3 + 
                        complexity_score * 0.2
                    )
        
        return importance_map
    
    def _compute_boundary_score(self, patch_label):
        """计算边界分数"""
        # 使用Sobel算子检测边界
        try:
            from scipy.ndimage import sobel
            
            # 计算梯度
            grad_x = sobel(patch_label.astype(float), axis=0)
            grad_y = sobel(patch_label.astype(float), axis=1)
            grad_z = sobel(patch_label.astype(float), axis=2)
            
            # 计算梯度幅值
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
            
            # 返回平均梯度幅值作为边界分数
            return np.mean(gradient_magnitude)
        except:
            # 如果scipy不可用，使用简单的差分
            diff_x = np.diff(patch_label, axis=0)
            diff_y = np.diff(patch_label, axis=1)
            diff_z = np.diff(patch_label, axis=2)
            
            return (np.mean(np.abs(diff_x)) + 
                   np.mean(np.abs(diff_y)) + 
                   np.mean(np.abs(diff_z))) / 3.0
    
    def _random_sampling(self, image, patch_size):
        """随机采样"""
        h, w, d = image.shape
        ph, pw, pd = patch_size
        
        # 确保patch不超出边界
        max_h = max(0, h - ph)
        max_w = max(0, w - pw)
        max_d = max(0, d - pd)
        
        start_h = random.randint(0, max_h) if max_h > 0 else 0
        start_w = random.randint(0, max_w) if max_w > 0 else 0
        start_d = random.randint(0, max_d) if max_d > 0 else 0
        
        return (start_h, start_w, start_d)
    
    def _extract_patch(self, image, label, position, patch_size):
        """提取patch"""
        start_h, start_w, start_d = position
        ph, pw, pd = patch_size
        
        # 处理边界情况
        h, w, d = image.shape
        
        # 确保不超出边界
        end_h = min(start_h + ph, h)
        end_w = min(start_w + pw, w)
        end_d = min(start_d + pd, d)
        
        # 提取patch
        patch_image = image[start_h:end_h, start_w:end_w, start_d:end_d]
        
        # 如果patch小于目标尺寸，进行填充
        if patch_image.shape != patch_size:
            patch_image = self._pad_patch(patch_image, patch_size)
        
        result = {'image': patch_image}
        
        if label is not None:
            patch_label = label[start_h:end_h, start_w:end_w, start_d:end_d]
            if patch_label.shape != patch_size:
                patch_label = self._pad_patch(patch_label, patch_size)
            result['label'] = patch_label
        
        return result
    
    def _pad_patch(self, patch, target_size):
        """填充patch到目标尺寸"""
        current_size = patch.shape
        
        # 计算需要填充的大小
        pad_h = max(0, target_size[0] - current_size[0])
        pad_w = max(0, target_size[1] - current_size[1])
        pad_d = max(0, target_size[2] - current_size[2])
        
        # 对称填充
        pad_h_before = pad_h // 2
        pad_h_after = pad_h - pad_h_before
        pad_w_before = pad_w // 2
        pad_w_after = pad_w - pad_w_before
        pad_d_before = pad_d // 2
        pad_d_after = pad_d - pad_d_before
        
        padded_patch = np.pad(
            patch,
            [(pad_h_before, pad_h_after), 
             (pad_w_before, pad_w_after), 
             (pad_d_before, pad_d_after)],
            mode='constant',
            constant_values=0
        )
        
        return padded_patch


class MultiScaleFeatureExtractor(nn.Module):
    """
    多尺度特征提取器
    用于处理不同尺度的patch并提取多尺度特征
    """
    
    def __init__(self, in_channels=1, feature_channels=[64, 128, 256]):
        super(MultiScaleFeatureExtractor, self).__init__()
        
        self.feature_channels = feature_channels
        
        # 多尺度卷积分支
        self.scale_branches = nn.ModuleList()
        
        for i, out_channels in enumerate(feature_channels):
            kernel_size = 3 + 2 * i  # 3, 5, 7
            padding = kernel_size // 2
            
            branch = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding),
                nn.BatchNorm3d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv3d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm3d(out_channels),
                nn.ReLU(inplace=True)
            )
            self.scale_branches.append(branch)
        
        # 特征融合
        total_channels = sum(feature_channels)
        self.fusion_conv = nn.Sequential(
            nn.Conv3d(total_channels, total_channels // 2, 1),
            nn.BatchNorm3d(total_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(total_channels // 2, feature_channels[-1], 1),
            nn.BatchNorm3d(feature_channels[-1]),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入特征 [B, C, H, W, D]
        Returns:
            fused_features: 融合后的多尺度特征
        """
        scale_features = []
        
        # 提取多尺度特征
        for branch in self.scale_branches:
            features = branch(x)
            scale_features.append(features)
        
        # 特征拼接
        concatenated_features = torch.cat(scale_features, dim=1)
        
        # 特征融合
        fused_features = self.fusion_conv(concatenated_features)
        
        return fused_features