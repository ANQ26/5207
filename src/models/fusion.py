"""
多模态融合模块
==============

实现多种多模态融合策略：
- 早期融合：特征级融合
- 后期融合：决策级融合
- 注意力融合：基于注意力机制的动态融合
"""

import math
import numpy as np
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class FusionConfig:
    """融合配置"""
    
    fusion_strategy: str = "attention"
    embedding_dim: int = 512
    num_heads: int = 8
    dropout: float = 0.1
    use_layer_norm: bool = True
    modalities: List[str] = None
    
    def __post_init__(self):
        if self.modalities is None:
            self.modalities = ["vibration", "temperature", "video"]


def _gelu(x: np.ndarray) -> np.ndarray:
    """GELU激活函数"""
    cdf = 0.5 * (1.0 + math.erf(x / 1.41421356237309504880))
    return x * cdf


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax激活函数"""
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoid激活函数"""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Layer Normalization"""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    normalized = (x - mean) / np.sqrt(var + eps)
    return weight * normalized + bias


class BaseFusion(ABC):
    """融合基类"""
    
    def __init__(self, config: Optional[FusionConfig] = None):
        self.config = config or FusionConfig()
        self._built = False
    
    @abstractmethod
    def forward(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """前向传播"""
        pass
    
    @abstractmethod
    def get_weights(self) -> Dict[str, float]:
        """获取各模态权重"""
        pass


class EarlyFusion(BaseFusion):
    """
    早期融合（特征级融合）
    
    将不同模态的特征在特征空间直接拼接或加权求和
    """
    
    def __init__(self, config: Optional[FusionConfig] = None):
        super().__init__(config)
        
        self._modalities = self.config.modalities
        self._embedding_dim = self.config.embedding_dim
        
        total_dim = 0
        for modality in self._modalities:
            if modality == "vibration":
                total_dim += 256
            elif modality == "temperature":
                total_dim += 128
            elif modality == "video":
                total_dim += 160
        
        self._fusion_proj = np.random.randn(total_dim, self._embedding_dim) * 0.02
        self._fusion_bias = np.zeros(self._embedding_dim)
        
        self._norm_weight = np.ones(self._embedding_dim)
        self._norm_bias = np.zeros(self._embedding_dim)
        
        self._weights = {modality: 1.0 / len(self._modalities) for modality in self._modalities}
        self._built = True
    
    def forward(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        前向传播
        
        Args:
            features: 各模态特征字典
        
        Returns:
            融合后的特征
        """
        feature_list = []
        for modality in self._modalities:
            if modality in features:
                feat = features[modality]
                weight = self._weights.get(modality, 1.0)
                feature_list.append(feat * weight)
        
        if len(feature_list) == 0:
            raise ValueError("No valid features provided")
        
        concatenated = np.concatenate(feature_list, axis=-1)
        
        fused = np.dot(concatenated, self._fusion_proj) + self._fusion_bias
        fused = _gelu(fused)
        
        if self.config.use_layer_norm:
            fused = _layer_norm(fused, self._norm_weight, self._norm_bias)
        
        return fused
    
    def get_weights(self) -> Dict[str, float]:
        """获取各模态权重"""
        return self._weights.copy()
    
    def set_weights(self, weights: Dict[str, float]) -> None:
        """设置各模态权重"""
        self._weights.update(weights)
    
    def get_output_dim(self) -> int:
        """获取输出维度"""
        return self._embedding_dim


class LateFusion(BaseFusion):
    """
    后期融合（决策级融合）
    
    各模态独立预测，然后在决策层进行融合
    支持加权平均、投票等策略
    """
    
    def __init__(self, config: Optional[FusionConfig] = None):
        super().__init__(config)
        
        self._modalities = self.config.modalities
        self._fusion_strategy = self.config.fusion_strategy
        
        self._weights = {modality: 1.0 / len(self._modalities) for modality in self._modalities}
        self._built = True
    
    def forward(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """
        前向传播（决策级融合）
        
        Args:
            predictions: 各模态预测结果字典
        
        Returns:
            融合后的预测
        """
        if len(predictions) == 0:
            raise ValueError("No predictions provided")
        
        pred_list = []
        weights = []
        
        for modality in self._modalities:
            if modality in predictions:
                pred_list.append(predictions[modality])
                weights.append(self._weights.get(modality, 1.0))
        
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        if self._fusion_strategy == "weighted_average":
            weighted_preds = [pred * w for pred, w in zip(pred_list, weights)]
            fused = np.sum(weighted_preds, axis=0)
        elif self._fusion_strategy == "average":
            fused = np.mean(pred_list, axis=0)
        elif self._fusion_strategy == "max":
            fused = np.max(pred_list, axis=0)
        else:
            fused = np.mean(pred_list, axis=0)
        
        return fused
    
    def forward_features(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        特征级后期融合（用于特征融合而非决策融合）
        
        Args:
            features: 各模态特征字典
        
        Returns:
            融合后的特征
        """
        feature_list = []
        for modality in self._modalities:
            if modality in features:
                feat = features[modality]
                weight = self._weights.get(modality, 1.0)
                feature_list.append(feat * weight)
        
        if len(feature_list) == 0:
            raise ValueError("No valid features provided")
        
        return np.mean(feature_list, axis=0)
    
    def get_weights(self) -> Dict[str, float]:
        """获取各模态权重"""
        return self._weights.copy()
    
    def set_weights(self, weights: Dict[str, float]) -> None:
        """设置各模态权重"""
        self._weights.update(weights)


class AttentionFusion(BaseFusion):
    """
    注意力融合
    
    使用多头注意力机制动态学习各模态的重要性权重
    支持跨模态注意力和自注意力
    """
    
    def __init__(self, config: Optional[FusionConfig] = None):
        super().__init__(config)
        
        self._modalities = self.config.modalities
        self._embedding_dim = self.config.embedding_dim
        self._num_heads = self.config.num_heads
        self._head_dim = self._embedding_dim // self._num_heads
        
        self._q_proj = np.random.randn(self._embedding_dim, self._embedding_dim) * 0.02
        self._k_proj = np.random.randn(self._embedding_dim, self._embedding_dim) * 0.02
        self._v_proj = np.random.randn(self._embedding_dim, self._embedding_dim) * 0.02
        self._out_proj = np.random.randn(self._embedding_dim, self._embedding_dim) * 0.02
        
        self._q_bias = np.zeros(self._embedding_dim)
        self._k_bias = np.zeros(self._embedding_dim)
        self._v_bias = np.zeros(self._embedding_dim)
        self._out_bias = np.zeros(self._embedding_dim)
        
        self._norm1_weight = np.ones(self._embedding_dim)
        self._norm1_bias = np.zeros(self._embedding_dim)
        self._norm2_weight = np.ones(self._embedding_dim)
        self._norm2_bias = np.zeros(self._embedding_dim)
        
        mlp_hidden = self._embedding_dim * 4
        self._fc1 = np.random.randn(self._embedding_dim, mlp_hidden) * 0.02
        self._fc1_bias = np.zeros(mlp_hidden)
        self._fc2 = np.random.randn(mlp_hidden, self._embedding_dim) * 0.02
        self._fc2_bias = np.zeros(self._embedding_dim)
        
        self._modality_projs = {}
        for modality in self._modalities:
            if modality == "vibration":
                input_dim = 256
            elif modality == "temperature":
                input_dim = 128
            elif modality == "video":
                input_dim = 160
            else:
                input_dim = self._embedding_dim
            
            self._modality_projs[modality] = {
                'weight': np.random.randn(input_dim, self._embedding_dim) * 0.02,
                'bias': np.zeros(self._embedding_dim)
            }
        
        self._last_attention_weights: Optional[np.ndarray] = None
        self._built = True
    
    def _project_modality(self, modality: str, features: np.ndarray) -> np.ndarray:
        """将模态特征投影到统一维度"""
        if modality in self._modality_projs:
            proj = self._modality_projs[modality]
            return np.dot(features, proj['weight']) + proj['bias']
        return features
    
    def forward(self, features: Dict[str, np.ndarray], return_attention: bool = False) -> np.ndarray:
        """
        前向传播
        
        Args:
            features: 各模态特征字典
            return_attention: 是否返回注意力权重
        
        Returns:
            融合后的特征，或（特征, 注意力权重）
        """
        projected_features = []
        modality_indices = []
        
        for i, modality in enumerate(self._modalities):
            if modality in features:
                proj_feat = self._project_modality(modality, features[modality])
                projected_features.append(proj_feat)
                modality_indices.append(i)
        
        if len(projected_features) == 0:
            raise ValueError("No valid features provided")
        
        if len(projected_features) == 1:
            return projected_features[0]
        
        batch_size = projected_features[0].shape[0]
        num_modalities = len(projected_features)
        
        x = np.stack(projected_features, axis=1)
        
        residual = x
        x = x.reshape(-1, self._embedding_dim)
        x = _layer_norm(
            x.reshape(batch_size, num_modalities, -1),
            self._norm1_weight,
            self._norm1_bias
        ).reshape(-1, self._embedding_dim)
        
        q = np.dot(x, self._q_proj) + self._q_bias
        k = np.dot(x, self._k_proj) + self._k_bias
        v = np.dot(x, self._v_proj) + self._v_bias
        
        q = q.reshape(batch_size, num_modalities, self._num_heads, self._head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch_size, num_modalities, self._num_heads, self._head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch_size, num_modalities, self._num_heads, self._head_dim).transpose(0, 2, 1, 3)
        
        attn_weights = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(self._head_dim)
        attn_weights = _softmax(attn_weights, axis=-1)
        
        self._last_attention_weights = attn_weights
        
        attn_output = np.matmul(attn_weights, v)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(batch_size, num_modalities, -1)
        
        attn_output = attn_output.reshape(-1, self._embedding_dim)
        attn_output = np.dot(attn_output, self._out_proj) + self._out_bias
        attn_output = attn_output.reshape(batch_size, num_modalities, -1)
        
        x = residual + attn_output
        
        residual = x
        x = x.reshape(-1, self._embedding_dim)
        x = _layer_norm(
            x.reshape(batch_size, num_modalities, -1),
            self._norm2_weight,
            self._norm2_bias
        ).reshape(-1, self._embedding_dim)
        
        x = np.dot(x, self._fc1) + self._fc1_bias
        x = _gelu(x)
        x = np.dot(x, self._fc2) + self._fc2_bias
        x = x.reshape(batch_size, num_modalities, -1)
        
        x = residual + x
        
        fused = np.mean(x, axis=1)
        
        if return_attention:
            return fused, self._last_attention_weights
        
        return fused
    
    def get_weights(self) -> Dict[str, float]:
        """获取各模态权重（基于最近的注意力）"""
        if self._last_attention_weights is None:
            return {modality: 1.0 / len(self._modalities) for modality in self._modalities}
        
        attn_mean = np.mean(self._last_attention_weights, axis=(0, 1))
        weights = {}
        
        for i, modality in enumerate(self._modalities):
            if i < len(attn_mean):
                weights[modality] = float(attn_mean[i])
            else:
                weights[modality] = 0.0
        
        total = sum(weights.values()) + 1e-8
        weights = {k: v / total for k, v in weights.items()}
        
        return weights
    
    def get_attention_weights(self) -> Optional[np.ndarray]:
        """获取原始注意力权重矩阵"""
        return self._last_attention_weights
    
    def get_output_dim(self) -> int:
        """获取输出维度"""
        return self._embedding_dim


class MultiModalFusionModel:
    """
    多模态融合模型
    
    整合所有模态编码器和融合策略，端到端处理多模态数据
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        fusion_config = FusionConfig(
            fusion_strategy=self.config.get('fusion_strategy', 'attention'),
            embedding_dim=self.config.get('fusion_embedding_dim', 512),
            num_heads=self.config.get('fusion_num_heads', 8),
            modalities=self.config.get('modalities', ["vibration", "temperature", "video"])
        )
        
        fusion_strategy = self.config.get('fusion_strategy', 'attention')
        if fusion_strategy == 'early':
            self._fusion = EarlyFusion(fusion_config)
        elif fusion_strategy == 'late':
            self._fusion = LateFusion(fusion_config)
        else:
            self._fusion = AttentionFusion(fusion_config)
        
        self._output_dim = self._fusion.get_output_dim()
    
    def forward(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        前向传播
        
        Args:
            features: 各模态特征字典
        
        Returns:
            融合后的特征
        """
        return self._fusion.forward(features)
    
    def get_fusion_weights(self) -> Dict[str, float]:
        """获取融合权重"""
        return self._fusion.get_weights()
    
    def get_output_dim(self) -> int:
        """获取输出维度"""
        return self._output_dim
    
    def set_fusion_weights(self, weights: Dict[str, float]) -> None:
        """设置融合权重（仅对EarlyFusion和LateFusion有效）"""
        if hasattr(self._fusion, 'set_weights'):
            self._fusion.set_weights(weights)
