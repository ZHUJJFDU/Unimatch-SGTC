import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from model.unet import UNet


class TriAxisUNet(nn.Module):
    """
    三轴UNet模型，集成三个轴特定的网络
    实现论文中的三轴协作半监督分割方法
    """
    def __init__(self, in_chns=1, class_num=4):
        super(TriAxisUNet, self).__init__()
        
        self.class_num = class_num
        
        # 三个轴特定的UNet网络
        self.axial_net = UNet(in_chns=in_chns, class_num=class_num)
        self.sagittal_net = UNet(in_chns=in_chns, class_num=class_num)
        self.coronal_net = UNet(in_chns=in_chns, class_num=class_num)
        
        # 熵加权融合的权重网络
        self.entropy_weight_net = nn.Sequential(
            nn.Conv2d(class_num * 3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=1),
            nn.Softmax(dim=1)
        )
        
        # 跨轴一致性约束的特征对齐网络
        self.feature_align = nn.ModuleDict({
            'axial_to_sagittal': nn.Conv2d(class_num, class_num, kernel_size=1),
            'axial_to_coronal': nn.Conv2d(class_num, class_num, kernel_size=1),
            'sagittal_to_axial': nn.Conv2d(class_num, class_num, kernel_size=1),
            'sagittal_to_coronal': nn.Conv2d(class_num, class_num, kernel_size=1),
            'coronal_to_axial': nn.Conv2d(class_num, class_num, kernel_size=1),
            'coronal_to_sagittal': nn.Conv2d(class_num, class_num, kernel_size=1),
        })

    def forward(self, x_axial, x_sagittal, x_coronal, need_fp=False):
        """
        前向传播
        Args:
            x_axial: 轴向输入 [B, C, H, W]
            x_sagittal: 矢状输入 [B, C, H, W]  
            x_coronal: 冠状输入 [B, C, H, W]
            need_fp: 是否需要特征金字塔
        """
        # 三个轴向的独立预测
        pred_axial = self.axial_net(x_axial, need_fp=need_fp)
        pred_sagittal = self.sagittal_net(x_sagittal, need_fp=need_fp)
        pred_coronal = self.coronal_net(x_coronal, need_fp=need_fp)
        
        if need_fp:
            # 如果需要特征金字塔，返回多尺度特征
            return {
                'axial': pred_axial,
                'sagittal': pred_sagittal,
                'coronal': pred_coronal
            }
        
        # 熵加权融合
        fused_pred = self.entropy_weighted_fusion(pred_axial, pred_sagittal, pred_coronal)
        
        return {
            'axial': pred_axial,
            'sagittal': pred_sagittal,
            'coronal': pred_coronal,
            'fused': fused_pred
        }

    def entropy_weighted_fusion(self, pred_axial, pred_sagittal, pred_coronal):
        """
        基于熵的加权融合策略
        由于不同轴的预测尺寸不同，我们使用轴向预测作为基准
        """
        # 计算每个预测的熵（不确定性）
        entropy_axial = self.compute_entropy(pred_axial)
        entropy_sagittal = self.compute_entropy(pred_sagittal)
        entropy_coronal = self.compute_entropy(pred_coronal)
        
        # 熵越小，权重越大（更确定的预测获得更高权重）
        weight_axial = 1.0 / (entropy_axial + 1e-8)
        weight_sagittal = 1.0 / (entropy_sagittal + 1e-8)
        weight_coronal = 1.0 / (entropy_coronal + 1e-8)
        
        # 归一化权重
        total_weight = weight_axial + weight_sagittal + weight_coronal
        weight_axial = weight_axial / total_weight
        weight_sagittal = weight_sagittal / total_weight
        weight_coronal = weight_coronal / total_weight
        
        # 将矢状和冠状预测插值到轴向尺寸
        target_size = pred_axial.shape[2:]  # (H, W)
        pred_sagittal_resized = F.interpolate(pred_sagittal, size=target_size, mode='bilinear', align_corners=False)
        pred_coronal_resized = F.interpolate(pred_coronal, size=target_size, mode='bilinear', align_corners=False)
        
        # 加权融合
        fused_pred = (weight_axial.unsqueeze(1).unsqueeze(2).unsqueeze(3) * pred_axial + 
                     weight_sagittal.unsqueeze(1).unsqueeze(2).unsqueeze(3) * pred_sagittal_resized + 
                     weight_coronal.unsqueeze(1).unsqueeze(2).unsqueeze(3) * pred_coronal_resized)
        
        return fused_pred

    def compute_entropy(self, pred):
        """
        计算预测的熵（不确定性度量）
        """
        # 应用softmax获得概率分布
        prob = F.softmax(pred, dim=1)
        
        # 计算熵: H = -sum(p * log(p))
        entropy = -torch.sum(prob * torch.log(prob + 1e-8), dim=1)
        
        # 对空间维度求平均
        entropy = torch.mean(entropy, dim=[1, 2])
        
        return entropy

    def get_cross_axis_consistency_loss(self, pred_axial, pred_sagittal, pred_coronal, weights=None):
        """
        计算跨轴一致性损失
        Args:
            pred_axial, pred_sagittal, pred_coronal: 三个轴向的预测
            weights: 权重掩码，用于指定哪些区域参与一致性约束
        """
        consistency_loss = 0.0
        
        # 将所有预测调整到轴向预测的尺寸
        target_size = pred_axial.shape[2:]  # (H, W)
        pred_sagittal_resized = F.interpolate(pred_sagittal, size=target_size, mode='bilinear', align_corners=False)
        pred_coronal_resized = F.interpolate(pred_coronal, size=target_size, mode='bilinear', align_corners=False)
        
        # 特征对齐
        aligned_axial_to_sagittal = self.feature_align['axial_to_sagittal'](pred_axial)
        aligned_axial_to_coronal = self.feature_align['axial_to_coronal'](pred_axial)
        aligned_sagittal_to_axial = self.feature_align['sagittal_to_axial'](pred_sagittal_resized)
        aligned_sagittal_to_coronal = self.feature_align['sagittal_to_coronal'](pred_sagittal_resized)
        aligned_coronal_to_axial = self.feature_align['coronal_to_axial'](pred_coronal_resized)
        aligned_coronal_to_sagittal = self.feature_align['coronal_to_sagittal'](pred_coronal_resized)
        
        # 计算一致性损失（使用KL散度）
        if weights is not None:
            # 使用权重掩码
            weight_axial, weight_sagittal, weight_coronal = weights
            # 调整权重尺寸
            weight_sagittal_resized = F.interpolate(weight_sagittal.unsqueeze(1), size=target_size, mode='bilinear', align_corners=False).squeeze(1)
            weight_coronal_resized = F.interpolate(weight_coronal.unsqueeze(1), size=target_size, mode='bilinear', align_corners=False).squeeze(1)
            
            consistency_loss += self.weighted_kl_loss(aligned_axial_to_sagittal, pred_sagittal_resized, weight_sagittal_resized)
            consistency_loss += self.weighted_kl_loss(aligned_axial_to_coronal, pred_coronal_resized, weight_coronal_resized)
            consistency_loss += self.weighted_kl_loss(aligned_sagittal_to_axial, pred_axial, weight_axial)
            consistency_loss += self.weighted_kl_loss(aligned_sagittal_to_coronal, pred_coronal_resized, weight_coronal_resized)
            consistency_loss += self.weighted_kl_loss(aligned_coronal_to_axial, pred_axial, weight_axial)
            consistency_loss += self.weighted_kl_loss(aligned_coronal_to_sagittal, pred_sagittal_resized, weight_sagittal_resized)
        else:
            # 不使用权重掩码
            consistency_loss += F.kl_div(F.log_softmax(aligned_axial_to_sagittal, dim=1), 
                                       F.softmax(pred_sagittal_resized, dim=1), reduction='batchmean')
            consistency_loss += F.kl_div(F.log_softmax(aligned_axial_to_coronal, dim=1), 
                                       F.softmax(pred_coronal_resized, dim=1), reduction='batchmean')
            consistency_loss += F.kl_div(F.log_softmax(aligned_sagittal_to_axial, dim=1), 
                                       F.softmax(pred_axial, dim=1), reduction='batchmean')
            consistency_loss += F.kl_div(F.log_softmax(aligned_sagittal_to_coronal, dim=1), 
                                       F.softmax(pred_coronal_resized, dim=1), reduction='batchmean')
            consistency_loss += F.kl_div(F.log_softmax(aligned_coronal_to_axial, dim=1), 
                                       F.softmax(pred_axial, dim=1), reduction='batchmean')
            consistency_loss += F.kl_div(F.log_softmax(aligned_coronal_to_sagittal, dim=1), 
                                       F.softmax(pred_sagittal_resized, dim=1), reduction='batchmean')
        
        return consistency_loss / 6.0  # 平均六个一致性损失

    def weighted_kl_loss(self, pred1, pred2, weight):
        """
        加权KL散度损失
        """
        log_prob1 = F.log_softmax(pred1, dim=1)
        prob2 = F.softmax(pred2, dim=1)
        
        kl_loss = F.kl_div(log_prob1, prob2, reduction='none')
        kl_loss = torch.sum(kl_loss, dim=1)  # 对类别维度求和
        
        # 应用权重掩码
        weighted_loss = kl_loss * weight
        
        return torch.mean(weighted_loss)

    def get_intra_axis_consistency_loss(self, pred_weak, pred_strong1, pred_strong2, cutmix_box1, cutmix_box2):
        """
        计算轴内一致性损失（基于UniMatch的弱强一致性）
        """
        # 对强增强预测应用CutMix
        pred_strong1_mixed = self.apply_cutmix(pred_strong1, cutmix_box1)
        pred_strong2_mixed = self.apply_cutmix(pred_strong2, cutmix_box2)
        
        # 计算一致性损失
        consistency_loss1 = F.mse_loss(F.softmax(pred_weak, dim=1), 
                                      F.softmax(pred_strong1_mixed, dim=1))
        consistency_loss2 = F.mse_loss(F.softmax(pred_weak, dim=1), 
                                      F.softmax(pred_strong2_mixed, dim=1))
        
        return (consistency_loss1 + consistency_loss2) / 2.0

    def apply_cutmix(self, pred, cutmix_box):
        """
        应用CutMix到预测结果
        """
        if cutmix_box is None:
            return pred
            
        x1, y1, x2, y2 = cutmix_box
        pred_mixed = pred.clone()
        pred_mixed[:, :, x1:x2, y1:y2] = 0  # 将CutMix区域置零
        
        return pred_mixed

    def forward_single_axis(self, x, axis='axial', need_fp=False):
        """
        单轴前向传播（用于推理或单独训练）
        """
        if axis == 'axial':
            return self.axial_net(x, need_fp=need_fp)
        elif axis == 'sagittal':
            return self.sagittal_net(x, need_fp=need_fp)
        elif axis == 'coronal':
            return self.coronal_net(x, need_fp=need_fp)
        else:
            raise ValueError(f"Unsupported axis: {axis}")

    def get_axis_networks(self):
        """
        获取三个轴向网络（用于分别优化）
        """
        return {
            'axial': self.axial_net,
            'sagittal': self.sagittal_net,
            'coronal': self.coronal_net
        }
    
    # 方法别名，用于与训练代码兼容
    def cross_axis_consistency_loss(self, pred_axial, pred_sagittal, pred_coronal, weights=None):
        """
        跨轴一致性损失的别名方法
        """
        return self.get_cross_axis_consistency_loss(pred_axial, pred_sagittal, pred_coronal, weights)
    
    def intra_axis_consistency_loss(self, pred_weak, pred_strong1, pred_strong2, cutmix_box1, cutmix_box2):
        """
        轴内一致性损失的别名方法
        """
        return self.get_intra_axis_consistency_loss(pred_weak, pred_strong1, pred_strong2, cutmix_box1, cutmix_box2)