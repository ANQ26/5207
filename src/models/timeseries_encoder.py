"""
时序数据编码器
==============

用于处理振动、温度等时序数据的Transformer编码器
支持多头注意力机制和位置编码
"""

import math
import numpy as np
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass


@dataclass
class TimeSeriesEncoderConfig:
    """时序编码器配置"""
    
    input_dim: int = 6
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    max_sequence_length: int = 1024
    use_position_encoding: bool = True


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


class PositionalEncoding:
    """位置编码"""
    
    def __init__(self, embedding_dim: int, max_len: int = 1024):
        self.embedding_dim = embedding_dim
        self.max_len = max_len
        
        pe = np.zeros((max_len, embedding_dim))
        position = np.arange(0, max_len, dtype=np.float32)[:, np.newaxis]
        div_term = np.exp(np.arange(0, embedding_dim, 2, dtype=np.float32) * (-math.log(10000.0) / embedding_dim))
        
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        self.pe = pe
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        添加位置编码
        
        Args:
            x: 输入 [batch, seq_len, embed_dim]
        
        Returns:
            添加位置编码后的张量
        """
        seq_len = x.shape[1]
        return x + self.pe[:seq_len, :][np.newaxis, :, :]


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
            attn_weights = np.where(mask == 0, -1e9, attn_weights)
        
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


class TimeSeriesEncoder:
    """
    时序数据编码器
    
    使用Transformer架构处理振动、温度等时序数据
    支持多通道输入和位置编码
    """
    
    def __init__(self, config: Optional[TimeSeriesEncoderConfig] = None):
        """
        初始化时序编码器
        
        Args:
            config: 配置参数
        """
        self.config = config or TimeSeriesEncoderConfig()
        
        self.input_dim = self.config.input_dim
        self.embedding_dim = self.config.embedding_dim
        self.hidden_dim = self.config.hidden_dim
        self.num_heads = self.config.num_heads
        self.num_layers = self.config.num_layers
        
        self.input_proj = np.random.randn(self.input_dim, self.embedding_dim) * 0.02
        self.input_bias = np.zeros(self.embedding_dim)
        
        if self.config.use_position_encoding:
            self.pos_encoder = PositionalEncoding(
                self.embedding_dim,
                self.config.max_sequence_length
            )
        else:
            self.pos_encoder = None
        
        self.encoder_layers = [
            TransformerEncoderLayer(self.embedding_dim, self.num_heads)
            for _ in range(self.num_layers)
        ]
        
        self.output_proj = np.random.randn(self.embedding_dim, self.hidden_dim) * 0.02
        self.output_bias = np.zeros(self.hidden_dim)
        
        self.norm_weight = np.ones(self.embedding_dim)
        self.norm_bias = np.zeros(self.embedding_dim)
    
    def forward(self, x: np.ndarray, return_sequence: bool = False) -> np.ndarray:
        """
        前向传播
        
        Args:
            x: 输入时序数据 [batch, seq_len, input_dim] 或 [batch, input_dim]
            return_sequence: 是否返回完整序列，否则返回 <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> 表示
        
        Returns:
            编码后的特征
        """
        if x.ndim == 2:
            x = x[:, np.newaxis, :]
        
        batch_size, seq_len, input_dim = x.shape
        
        x = x.reshape(-1, input_dim)
        x = np.dot(x, self.input_proj) + self.input_bias
        x = x.reshape(batch_size, seq_len, self.embedding_dim)
        
        if self.pos_encoder:
            x = self.pos_encoder.forward(x)
        
        for layer in self.encoder_layers:
            x = layer.forward(x)
        
        x = _layer_norm(x, self.norm_weight, self.norm_bias)
        
        if return_sequence:
            output = x
        else:
            x_cls = x[:, 0, :] if seq_len > 0 else x.mean(axis=1)
            output = np.dot(x_cls, self.output_proj) + self.output_bias
        
        return output
    
    def extract_features(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """
        提取多层特征
        
        Args:
            x: 输入时序数据
        
        Returns:
            各层特征字典
        """
        features = {}
        
        if x.ndim == 2:
            x = x[:, np.newaxis, :]
        
        batch_size, seq_len, input_dim = x.shape
        
        x = x.reshape(-1, input_dim)
        x = np.dot(x, self.input_proj) + self.input_bias
        x = x.reshape(batch_size, seq_len, self.embedding_dim)
        features['input_embedding'] = x
        
        if self.pos_encoder:
            x = self.pos_encoder.forward(x)
            features['pos_encoded'] = x
        
        for i, layer in enumerate(self.encoder_layers):
            x = layer.forward(x)
            features[f'encoder_layer_{i}'] = x
        
        x = _layer_norm(x, self.norm_weight, self.norm_bias)
        features['final_norm'] = x
        
        return features
    
    def get_output_dim(self) -> int:
        """获取输出维度"""
        return self.hidden_dim


class TemperatureEncoder:
    """
    温度数据专用编码器
    
    处理温度时序数据，支持趋势分析和异常检测
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        self.embedding_dim = self.config.get('embedding_dim', 64)
        self.hidden_dim = self.config.get('hidden_dim', 128)
        
        self.input_proj = np.random.randn(1, self.embedding_dim) * 0.02
        self.input_bias = np.zeros(self.embedding_dim)
        
        self.hidden_proj = np.random.randn(self.embedding_dim, self.hidden_dim) * 0.02
        self.hidden_bias = np.zeros(self.hidden_dim)
        
        self.temp_mean = self.config.get('temp_mean', 25.0)
        self.temp_std = self.config.get('temp_std', 5.0)
    
    def normalize(self, temp: np.ndarray) -> np.ndarray:
        """标准化温度数据"""
        return (temp - self.temp_mean) / (self.temp_std + 1e-8)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        前向传播
        
        Args:
            x: 温度数据 [batch, seq_len] 或 [batch]
        
        Returns:
            编码后的特征
        """
        if x.ndim == 1:
            x = x[:, np.newaxis]
        
        x = self.normalize(x)
        
        x = x[:, :, np.newaxis]
        x = np.dot(x, self.input_proj) + self.input_bias
        x = _gelu(x)
        
        x = np.mean(x, axis=1)
        
        x = np.dot(x, self.hidden_proj) + self.hidden_bias
        
        return x
    
    def detect_trend(self, temps: np.ndarray, window_size: int = 10) -> Dict[str, float]:
        """
        检测温度趋势
        
        Args:
            temps: 温度序列
            window_size: 滑动窗口大小
        
        Returns:
            趋势分析结果
        """
        if len(temps) < 2:
            return {'trend': 0.0, 'rate': 0.0, 'is_rising': False}
        
        temps = np.array(temps)
        
        if len(temps) >= window_size:
            recent = temps[-window_size:]
            historical = temps[:-window_size] if len(temps) > window_size else temps[:1]
        else:
            recent = temps[len(temps) // 2:]
            historical = temps[:len(temps) // 2]
        
        recent_mean = np.mean(recent)
        historical_mean = np.mean(historical)
        
        trend = recent_mean - historical_mean
        rate = trend / (len(temps) * 0.1)
        
        return {
            'trend': trend,
            'rate': rate,
            'is_rising': trend > 0,
            'recent_mean': recent_mean,
            'historical_mean': historical_mean
        }
    
    def get_output_dim(self) -> int:
        """获取输出维度"""
        return self.hidden_dim


class MultiChannelTimeSeriesEncoder:
    """
    多通道时序编码器
    
    处理振动（多通道）、温度（单通道）等多种时序数据
    支持跨通道注意力和特征融合
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        vibration_config = TimeSeriesEncoderConfig(
            input_dim=6,
            embedding_dim=128,
            hidden_dim=256,
            num_heads=4,
            num_layers=2
        )
        self.vibration_encoder = TimeSeriesEncoder(vibration_config)
        
        temp_config = {'embedding_dim': 64, 'hidden_dim': 128}
        self.temperature_encoder = TemperatureEncoder(temp_config)
        
        fusion_dim = self.vibration_encoder.get_output_dim() + self.temperature_encoder.get_output_dim()
        self.fusion_proj = np.random.randn(fusion_dim, 512) * 0.02
        self.fusion_bias = np.zeros(512)
    
    def forward(self, vibration: np.ndarray, temperature: np.ndarray) -> np.ndarray:
        """
        前向传播
        
        Args:
            vibration: 振动数据 [batch, seq_len, 6]
            temperature: 温度数据 [batch] 或 [batch, seq_len]
        
        Returns:
            融合后的特征
        """
        vib_features = self.vibration_encoder.forward(vibration)
        
        temp_features = self.temperature_encoder.forward(temperature)
        
        combined = np.concatenate([vib_features, temp_features], axis=-1)
        
        output = np.dot(combined, self.fusion_proj) + self.fusion_bias
        output = _gelu(output)
        
        return output
    
    def get_output_dim(self) -> int:
        """获取输出维度"""
        return 512
