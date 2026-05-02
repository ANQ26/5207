"""
MobileViT 编码器
==============

轻量化视觉Transformer架构，专为边缘设备设计
支持 MobileViT-XXS, MobileViT-XS, MobileViT-S 三种变体
"""

import math
import numpy as np
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass


@dataclass
class MobileViTConfig:
    """MobileViT配置"""
    
    image_size: int = 224
    patch_size: int = 2
    in_channels: int = 3
    num_classes: int = 1000
    
    # 各阶段配置
    stages: List[Dict] = None
    
    # Transformer配置
    transformer_embed_dim: int = 144
    transformer_num_heads: int = 4
    transformer_num_layers: int = 2
    transformer_dropout: float = 0.1
    
    # MobileViT变体预设
    variant: str = "mobilevit_s"
    
    def __post_init__(self):
        if self.stages is None:
            self.stages = self._get_variant_stages()
    
    def _get_variant_stages(self) -> List[Dict]:
        """获取不同变体的阶段配置"""
        
        mobilevit_xxs = [
            {'out_channels': 16, 'stride': 2, 'expand_ratio': 2, 'blocks': 1, 'type': 'conv'},
            {'out_channels': 24, 'stride': 2, 'expand_ratio': 2, 'blocks': 3, 'type': 'mv2'},
            {'out_channels': 48, 'stride': 2, 'expand_ratio': 2, 'blocks': 1, 'type': 'mobilevit', 'patch_size': 2, 'num_heads': 4},
            {'out_channels': 64, 'stride': 2, 'expand_ratio': 2, 'blocks': 1, 'type': 'mobilevit', 'patch_size': 2, 'num_heads': 4},
            {'out_channels': 80, 'stride': 2, 'expand_ratio': 2, 'blocks': 1, 'type': 'mobilevit', 'patch_size': 2, 'num_heads': 4},
        ]
        
        mobilevit_xs = [
            {'out_channels': 32, 'stride': 2, 'expand_ratio': 4, 'blocks': 1, 'type': 'conv'},
            {'out_channels': 48, 'stride': 2, 'expand_ratio': 4, 'blocks': 3, 'type': 'mv2'},
            {'out_channels': 64, 'stride': 2, 'expand_ratio': 4, 'blocks': 1, 'type': 'mobilevit', 'patch_size': 2, 'num_heads': 4},
            {'out_channels': 80, 'stride': 2, 'expand_ratio': 4, 'blocks': 1, 'type': 'mobilevit', 'patch_size': 2, 'num_heads': 4},
            {'out_channels': 96, 'stride': 2, 'expand_ratio': 4, 'blocks': 1, 'type': 'mobilevit', 'patch_size': 2, 'num_heads': 4},
        ]
        
        mobilevit_s = [
            {'out_channels': 32, 'stride': 2, 'expand_ratio': 4, 'blocks': 1, 'type': 'conv'},
            {'out_channels': 64, 'stride': 2, 'expand_ratio': 4, 'blocks': 3, 'type': 'mv2'},
            {'out_channels': 96, 'stride': 2, 'expand_ratio': 4, 'blocks': 1, 'type': 'mobilevit', 'patch_size': 2, 'num_heads': 4},
            {'out_channels': 128, 'stride': 2, 'expand_ratio': 4, 'blocks': 1, 'type': 'mobilevit', 'patch_size': 2, 'num_heads': 4},
            {'out_channels': 160, 'stride': 2, 'expand_ratio': 4, 'blocks': 1, 'type': 'mobilevit', 'patch_size': 2, 'num_heads': 4},
        ]
        
        variants = {
            'mobilevit_xxs': mobilevit_xxs,
            'mobilevit_xs': mobilevit_xs,
            'mobilevit_s': mobilevit_s,
        }
        
        return variants.get(self.variant, mobilevit_s)


def _gelu(x: np.ndarray) -> np.ndarray:
    """GELU激活函数"""
    cdf = 0.5 * (1.0 + math.erf(x / 1.41421356237309504880))
    return x * cdf


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax激活函数"""
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Layer Normalization"""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    normalized = (x - mean) / np.sqrt(var + eps)
    return weight * normalized + bias


class ConvLayer:
    """卷积层 - 简化实现"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, groups: int = 1):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups
        
        self.weight = np.random.randn(out_channels, in_channels // groups, kernel_size, kernel_size) * 0.02
        self.bias = np.zeros(out_channels)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        n, c, h, w = x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding
        
        out_h = (h + 2 * p - k) // s + 1
        out_w = (w + 2 * p - k) // s + 1
        
        x_padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode='constant')
        
        output = np.zeros((n, self.out_channels, out_h, out_w))
        
        for i in range(out_h):
            for j in range(out_w):
                x_slice = x_padded[:, :, i * s:i * s + k, j * s:j * s + k]
                
                for g in range(self.groups):
                    in_start = g * (self.in_channels // self.groups)
                    in_end = in_start + (self.in_channels // self.groups)
                    out_start = g * (self.out_channels // self.groups)
                    out_end = out_start + (self.out_channels // self.groups)
                    
                    x_group = x_slice[:, in_start:in_end, :, :]
                    w_group = self.weight[out_start:out_end, :, :, :]
                    
                    for n_idx in range(n):
                        x_n = x_group[n_idx]
                        for oc in range(out_start, out_end):
                            output[n_idx, oc, i, j] = np.sum(x_n * w_group[oc - out_start]) + self.bias[oc]
        
        return output


class DepthwiseSeparableConv:
    """深度可分离卷积"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1):
        self.depthwise = ConvLayer(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels)
        self.pointwise = ConvLayer(in_channels, out_channels, 1, 1, 0)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        x = self.depthwise.forward(x)
        x = self.pointwise.forward(x)
        return x


class InvertedResidual:
    """MobileNetV2 倒残差块"""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, expand_ratio: int = 4):
        self.stride = stride
        self.use_residual = stride == 1 and in_channels == out_channels
        
        hidden_dim = int(in_channels * expand_ratio)
        
        self.expand_conv = ConvLayer(in_channels, hidden_dim, 1, 1, 0) if expand_ratio != 1 else None
        self.dw_conv = ConvLayer(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim)
        self.project_conv = ConvLayer(hidden_dim, out_channels, 1, 1, 0)
        
        self.norm1 = np.ones(hidden_dim) if self.expand_conv else None
        self.norm2 = np.ones(hidden_dim)
        self.norm3 = np.ones(out_channels)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        residual = x
        
        if self.expand_conv:
            x = self.expand_conv.forward(x)
            x = _gelu(x)
        
        x = self.dw_conv.forward(x)
        x = _gelu(x)
        
        x = self.project_conv.forward(x)
        
        if self.use_residual:
            x = x + residual
        
        return x


class MultiHeadAttention:
    """多头自注意力机制"""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = np.random.randn(embed_dim, embed_dim) * 0.02
        self.k_proj = np.random.randn(embed_dim, embed_dim) * 0.02
        self.v_proj = np.random.randn(embed_dim, embed_dim) * 0.02
        self.out_proj = np.random.randn(embed_dim, embed_dim) * 0.02
        
        self.q_bias = np.zeros(embed_dim)
        self.k_bias = np.zeros(embed_dim)
        self.v_bias = np.zeros(embed_dim)
        self.out_bias = np.zeros(embed_dim)
    
    def forward(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        前向传播
        
        Args:
            x: 输入 [batch, seq_len, embed_dim]
            mask: 注意力掩码
        
        Returns:
            输出 [batch, seq_len, embed_dim]
        """
        batch_size, seq_len, _ = x.shape
        
        q = np.dot(x, self.q_proj) + self.q_bias
        k = np.dot(x, self.k_proj) + self.k_bias
        v = np.dot(x, self.v_proj) + self.v_bias
        
        q = q.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        attn_weights = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)
        
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, -1e9)
        
        attn_weights = _softmax(attn_weights, axis=-1)
        
        out = np.matmul(attn_weights, v)
        out = out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.embed_dim)
        
        out = np.dot(out, self.out_proj) + self.out_bias
        
        return out


class TransformerEncoderLayer:
    """Transformer编码器层"""
    
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.1):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        
        self.norm1_weight = np.ones(embed_dim)
        self.norm1_bias = np.zeros(embed_dim)
        
        self.norm2_weight = np.ones(embed_dim)
        self.norm2_bias = np.zeros(embed_dim)
        
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.fc1 = np.random.randn(embed_dim, mlp_hidden) * 0.02
        self.fc1_bias = np.zeros(mlp_hidden)
        self.fc2 = np.random.randn(mlp_hidden, embed_dim) * 0.02
        self.fc2_bias = np.zeros(embed_dim)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        residual = x
        x = _layer_norm(x, self.norm1_weight, self.norm1_bias)
        x = self.attn.forward(x)
        x = x + residual
        
        residual = x
        x = _layer_norm(x, self.norm2_weight, self.norm2_bias)
        
        x = np.dot(x, self.fc1) + self.fc1_bias
        x = _gelu(x)
        x = np.dot(x, self.fc2) + self.fc2_bias
        
        x = x + residual
        
        return x


class MobileViTBlock:
    """MobileViT块 - 核心组件"""
    
    def __init__(self, in_channels: int, out_channels: int, d_model: int,
                 patch_size: int = 2, num_heads: int = 4, num_layers: int = 2,
                 mlp_ratio: float = 2.0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        
        self.local_rep = DepthwiseSeparableConv(in_channels, out_channels, 3, 1, 1)
        
        self.conv1x1_1 = ConvLayer(out_channels, d_model, 1, 1, 0)
        
        self.transformer_layers = [
            TransformerEncoderLayer(d_model, num_heads, mlp_ratio)
            for _ in range(num_layers)
        ]
        
        self.conv1x1_2 = ConvLayer(d_model, out_channels, 1, 1, 0)
        
        self.fusion = ConvLayer(2 * out_channels, out_channels, 3, 1, 1)
    
    def _unfold(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple]:
        """
        将特征图展开为patch序列
        
        Args:
            x: [batch, channels, height, width]
        
        Returns:
            展开的序列 [batch, num_patches, patch_size^2 * channels]
        """
        batch, channels, height, width = x.shape
        p = self.patch_size
        
        assert height % p == 0 and width % p == 0
        
        x = x.reshape(batch, channels, height // p, p, width // p, p)
        x = x.transpose(0, 2, 4, 1, 3, 5)
        x = x.reshape(batch, (height // p) * (width // p), p * p * channels)
        
        return x, (batch, channels, height, width)
    
    def _fold(self, x: np.ndarray, orig_shape: Tuple) -> np.ndarray:
        """
        将patch序列折叠回特征图
        
        Args:
            x: [batch, num_patches, patch_size^2 * channels]
            orig_shape: 原始形状
        
        Returns:
            [batch, channels, height, width]
        """
        batch, channels, height, width = orig_shape
        p = self.patch_size
        
        num_h_patches = height // p
        num_w_patches = width // p
        
        x = x.reshape(batch, num_h_patches, num_w_patches, channels, p, p)
        x = x.transpose(0, 3, 1, 4, 2, 5)
        x = x.reshape(batch, channels, height, width)
        
        return x
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        local_features = self.local_rep.forward(x)
        local_features = _gelu(local_features)
        
        proj_features = self.conv1x1_1.forward(local_features)
        
        unfolded, orig_shape = self._unfold(proj_features)
        
        global_features = unfolded
        for layer in self.transformer_layers:
            global_features = layer.forward(global_features)
        
        folded = self._fold(global_features, orig_shape)
        
        proj_back = self.conv1x1_2.forward(folded)
        proj_back = _gelu(proj_back)
        
        fused = np.concatenate([local_features, proj_back], axis=1)
        fused = self.fusion.forward(fused)
        fused = _gelu(fused)
        
        return fused


class MobileViTEncoder:
    """
    MobileViT编码器
    
    轻量化视觉Transformer架构，专为边缘设备设计
    支持 MobileViT-XXS, MobileViT-XS, MobileViT-S
    """
    
    def __init__(self, config: Optional[MobileViTConfig] = None):
        """
        初始化MobileViT编码器
        
        Args:
            config: MobileViT配置
        """
        self.config = config or MobileViTConfig()
        
        self._build_layers()
        
        self.norm_weight = np.ones(self._final_channels)
        self.norm_bias = np.zeros(self._final_channels)
    
    def _build_layers(self):
        """构建网络层"""
        self.layers = []
        in_channels = self.config.in_channels
        
        for i, stage_config in enumerate(self.config.stages):
            stage_type = stage_config['type']
            out_channels = stage_config['out_channels']
            stride = stage_config['stride']
            expand_ratio = stage_config.get('expand_ratio', 4)
            blocks = stage_config['blocks']
            
            for _ in range(blocks):
                if stage_type == 'conv':
                    layer = ConvLayer(in_channels, out_channels, 3, stride, 1)
                elif stage_type == 'mv2':
                    layer = InvertedResidual(in_channels, out_channels, stride, expand_ratio)
                elif stage_type == 'mobilevit':
                    patch_size = stage_config.get('patch_size', 2)
                    num_heads = stage_config.get('num_heads', 4)
                    d_model = out_channels // 2
                    layer = MobileViTBlock(
                        in_channels, out_channels, d_model,
                        patch_size, num_heads
                    )
                else:
                    raise ValueError(f"Unknown stage type: {stage_type}")
                
                self.layers.append(layer)
                in_channels = out_channels
            
            if i == 0:
                self._stem_channels = out_channels
        
        self._final_channels = in_channels
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        前向传播
        
        Args:
            x: 输入图像 [batch, channels, height, width]
        
        Returns:
            特征向量 [batch, embed_dim]
        """
        features = x
        
        for layer in self.layers:
            features = layer.forward(features)
            if hasattr(layer, 'forward') and not isinstance(layer, (ConvLayer, DepthwiseSeparableConv)):
                pass
            else:
                features = _gelu(features)
        
        pooled = np.mean(features, axis=(2, 3))
        
        pooled = _layer_norm(pooled, self.norm_weight, self.norm_bias)
        
        return pooled
    
    def get_features(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """
        获取多层特征
        
        Args:
            x: 输入图像
        
        Returns:
            各层特征字典
        """
        features = {}
        current = x
        
        for i, layer in enumerate(self.layers):
            current = layer.forward(current)
            if hasattr(layer, 'forward') and not isinstance(layer, (ConvLayer, DepthwiseSeparableConv)):
                pass
            else:
                current = _gelu(current)
            features[f'layer_{i}'] = current
        
        return features
    
    def get_output_dim(self) -> int:
        """获取输出维度"""
        return self._final_channels
    
    def load_pretrained_weights(self, weights_path: str) -> None:
        """
        加载预训练权重
        
        Args:
            weights_path: 权重文件路径
        """
        import json
        
        with open(weights_path, 'r') as f:
            weights = json.load(f)
        
        for key, value in weights.items():
            if hasattr(self, key):
                if isinstance(value, list):
                    setattr(self, key, np.array(value))
                else:
                    setattr(self, key, value)
        
        print(f"Loaded pretrained weights from {weights_path}")
    
    def save_weights(self, save_path: str) -> None:
        """
        保存权重
        
        Args:
            save_path: 保存路径
        """
        import json
        
        weights = {}
        
        def _to_list(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, list):
                return [_to_list(item) for item in obj]
            return obj
        
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if isinstance(attr, (np.ndarray, list)) and not attr_name.startswith('_'):
                weights[attr_name] = _to_list(attr)
        
        with open(save_path, 'w') as f:
            json.dump(weights, f, indent=2)
        
        print(f"Weights saved to {save_path}")
