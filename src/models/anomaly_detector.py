"""
异常检测模块
============

实现异常检测头和评分机制：
- 分类器头：二分类异常检测
- 重构误差：基于自编码器的异常检测
- 异常评分：综合多个指标的异常分数
"""

import math
import numpy as np
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class AnomalyScore:
    """异常分数"""
    
    score: float
    confidence: float
    is_anomaly: bool
    severity: str
    
    vibration_score: Optional[float] = None
    temperature_score: Optional[float] = None
    video_score: Optional[float] = None
    
    reconstruction_error: Optional[float] = None
    prediction_confidence: Optional[float] = None
    
    features: Optional[np.ndarray] = None
    timestamp: float = 0.0


@dataclass
class ReconstructionError:
    """重构误差"""
    
    total_error: float
    per_channel_error: np.ndarray
    error_map: Optional[np.ndarray] = None
    
    spatial_anomaly_mask: Optional[np.ndarray] = None
    temporal_anomaly_indices: Optional[List[int]] = None


def _gelu(x: np.ndarray) -> np.ndarray:
    """GELU激活函数"""
    cdf = 0.5 * (1.0 + math.erf(x / 1.41421356237309504880))
    return x * cdf


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoid激活函数"""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax激活函数"""
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class ClassifierHead:
    """分类器头"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = None, num_classes: int = 2):
        """
        初始化分类器头
        
        Args:
            input_dim: 输入维度
            hidden_dims: 隐藏层维度列表
            num_classes: 类别数
        """
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        if hidden_dims is None:
            hidden_dims = [256, 128]
        
        self._layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            weight = np.random.randn(prev_dim, hidden_dim) * 0.02
            bias = np.zeros(hidden_dim)
            self._layers.append({'weight': weight, 'bias': bias, 'type': 'linear'})
            prev_dim = hidden_dim
        
        final_weight = np.random.randn(prev_dim, num_classes) * 0.02
        final_bias = np.zeros(num_classes)
        self._layers.append({'weight': final_weight, 'bias': final_bias, 'type': 'linear'})
        
        self._norm_weights = []
        for hidden_dim in hidden_dims:
            self._norm_weights.append({
                'weight': np.ones(hidden_dim),
                'bias': np.zeros(hidden_dim)
            })
    
    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        前向传播
        
        Args:
            x: 输入特征 [batch, input_dim]
        
        Returns:
            (logits, probabilities)
        """
        for i, layer in enumerate(self._layers[:-1]):
            x = np.dot(x, layer['weight']) + layer['bias']
            x = _gelu(x)
            
            if i < len(self._norm_weights):
                norm = self._norm_weights[i]
                mean = np.mean(x, axis=-1, keepdims=True)
                var = np.var(x, axis=-1, keepdims=True)
                x = norm['weight'] * (x - mean) / np.sqrt(var + 1e-6) + norm['bias']
        
        last_layer = self._layers[-1]
        logits = np.dot(x, last_layer['weight']) + last_layer['bias']
        probs = _softmax(logits, axis=-1)
        
        return logits, probs
    
    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测
        
        Args:
            x: 输入特征
        
        Returns:
            (predicted_classes, confidence_scores)
        """
        logits, probs = self.forward(x)
        predicted = np.argmax(probs, axis=-1)
        confidence = np.max(probs, axis=-1)
        
        return predicted, confidence


class AutoEncoder:
    """自编码器（用于重构误差异常检测）"""
    
    def __init__(self, input_dim: int, latent_dim: int = 64, 
                 encoder_dims: List[int] = None, decoder_dims: List[int] = None):
        """
        初始化自编码器
        
        Args:
            input_dim: 输入维度
            latent_dim: 潜在空间维度
            encoder_dims: 编码器隐藏层
            decoder_dims: 解码器隐藏层
        """
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        if encoder_dims is None:
            encoder_dims = [256, 128]
        if decoder_dims is None:
            decoder_dims = [128, 256]
        
        self._encoder_layers = []
        prev_dim = input_dim
        
        for hidden_dim in encoder_dims:
            weight = np.random.randn(prev_dim, hidden_dim) * 0.02
            bias = np.zeros(hidden_dim)
            self._encoder_layers.append({'weight': weight, 'bias': bias})
            prev_dim = hidden_dim
        
        self._latent_weight = np.random.randn(prev_dim, latent_dim) * 0.02
        self._latent_bias = np.zeros(latent_dim)
        
        self._decoder_layers = []
        prev_dim = latent_dim
        
        for hidden_dim in decoder_dims:
            weight = np.random.randn(prev_dim, hidden_dim) * 0.02
            bias = np.zeros(hidden_dim)
            self._decoder_layers.append({'weight': weight, 'bias': bias})
            prev_dim = hidden_dim
        
        self._output_weight = np.random.randn(prev_dim, input_dim) * 0.02
        self._output_bias = np.zeros(input_dim)
    
    def encode(self, x: np.ndarray) -> np.ndarray:
        """编码"""
        for layer in self._encoder_layers:
            x = np.dot(x, layer['weight']) + layer['bias']
            x = _gelu(x)
        
        x = np.dot(x, self._latent_weight) + self._latent_bias
        return x
    
    def decode(self, z: np.ndarray) -> np.ndarray:
        """解码"""
        x = z
        for layer in self._decoder_layers:
            x = np.dot(x, layer['weight']) + layer['bias']
            x = _gelu(x)
        
        x = np.dot(x, self._output_weight) + self._output_bias
        return x
    
    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        前向传播
        
        Returns:
            (reconstructed, latent)
        """
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z
    
    def compute_reconstruction_error(self, x: np.ndarray) -> ReconstructionError:
        """
        计算重构误差
        
        Args:
            x: 输入数据
        
        Returns:
            ReconstructionError对象
        """
        x_recon, _ = self.forward(x)
        
        error = x - x_recon
        
        mse = np.mean(error ** 2, axis=-1)
        
        per_channel_mse = np.mean(error ** 2, axis=0) if x.ndim > 1 else np.array([mse])
        
        return ReconstructionError(
            total_error=float(np.mean(mse)),
            per_channel_error=per_channel_mse,
            error_map=error if x.ndim > 1 else error[np.newaxis, :]
        )


class AnomalyScorer:
    """异常评分器"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        self._threshold = self.config.get('initial_threshold', 0.5)
        self._severity_levels = self.config.get('severity_levels', {
            'low': 0.5,
            'medium': 0.7,
            'high': 0.9,
            'critical': 0.95
        })
        
        self._modality_weights = self.config.get('modality_weights', {
            'vibration': 0.5,
            'temperature': 0.2,
            'video': 0.3
        })
        
        self._use_reconstruction = self.config.get('use_reconstruction', True)
        self._reconstruction_weight = self.config.get('reconstruction_weight', 0.3)
    
    def compute_score(self, 
                      classifier_prob: np.ndarray,
                      reconstruction_error: Optional[float] = None,
                      modality_scores: Optional[Dict[str, float]] = None,
                      features: Optional[np.ndarray] = None) -> AnomalyScore:
        """
        计算综合异常分数
        
        Args:
            classifier_prob: 分类器异常概率
            reconstruction_error: 重构误差
            modality_scores: 各模态分数
            features: 原始特征
        
        Returns:
            AnomalyScore对象
        """
        if classifier_prob.ndim > 1:
            anomaly_prob = classifier_prob[:, 1] if classifier_prob.shape[1] > 1 else classifier_prob[:, 0]
        else:
            anomaly_prob = classifier_prob
        
        classification_score = float(np.mean(anomaly_prob))
        
        total_score = classification_score
        
        recon_score = 0.0
        if self._use_reconstruction and reconstruction_error is not None:
            normalized_recon = min(1.0, reconstruction_error / 0.5)
            recon_score = normalized_recon
            total_score = (1 - self._reconstruction_weight) * total_score + \
                         self._reconstruction_weight * recon_score
        
        if modality_scores:
            weighted_modality_score = 0.0
            total_weight = 0.0
            
            for modality, score in modality_scores.items():
                weight = self._modality_weights.get(modality, 0.0)
                weighted_modality_score += score * weight
                total_weight += weight
            
            if total_weight > 0:
                weighted_modality_score /= total_weight
                total_score = 0.7 * total_score + 0.3 * weighted_modality_score
        
        is_anomaly = total_score >= self._threshold
        
        severity = self._get_severity(total_score)
        
        confidence = self._compute_confidence(total_score, classifier_prob, reconstruction_error)
        
        return AnomalyScore(
            score=total_score,
            confidence=confidence,
            is_anomaly=is_anomaly,
            severity=severity,
            vibration_score=modality_scores.get('vibration') if modality_scores else None,
            temperature_score=modality_scores.get('temperature') if modality_scores else None,
            video_score=modality_scores.get('video') if modality_scores else None,
            reconstruction_error=reconstruction_error,
            prediction_confidence=float(np.max(classifier_prob, axis=-1).mean()) if classifier_prob.ndim > 1 else float(classifier_prob),
            features=features,
            timestamp=time.time()
        )
    
    def _get_severity(self, score: float) -> str:
        """获取严重程度"""
        if score >= self._severity_levels['critical']:
            return 'critical'
        elif score >= self._severity_levels['high']:
            return 'high'
        elif score >= self._severity_levels['medium']:
            return 'medium'
        elif score >= self._severity_levels['low']:
            return 'low'
        else:
            return 'normal'
    
    def _compute_confidence(self, score: float, probs: np.ndarray, 
                            recon_error: Optional[float]) -> float:
        """计算置信度"""
        prob_confidence = float(np.max(probs, axis=-1).mean()) if probs.ndim > 1 else float(probs)
        
        score_confidence = 1.0 - 2.0 * abs(score - self._threshold)
        score_confidence = max(0.0, min(1.0, score_confidence))
        
        confidence = 0.6 * prob_confidence + 0.4 * score_confidence
        
        return float(confidence)
    
    def update_threshold(self, new_threshold: float) -> None:
        """更新阈值"""
        self._threshold = max(0.0, min(1.0, new_threshold))
    
    def get_threshold(self) -> float:
        """获取当前阈值"""
        return self._threshold
    
    def set_modality_weights(self, weights: Dict[str, float]) -> None:
        """设置模态权重"""
        total = sum(weights.values())
        if total > 0:
            self._modality_weights = {k: v / total for k, v in weights.items()}


class AnomalyDetector:
    """
    异常检测器
    
    整合分类器、自编码器和评分器，实现端到端异常检测
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        input_dim = self.config.get('input_dim', 512)
        latent_dim = self.config.get('latent_dim', 64)
        num_classes = self.config.get('num_classes', 2)
        
        self._classifier = ClassifierHead(
            input_dim=input_dim,
            hidden_dims=self.config.get('classifier_hidden', [256, 128]),
            num_classes=num_classes
        )
        
        self._autoencoder = AutoEncoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            encoder_dims=self.config.get('encoder_dims', [256, 128]),
            decoder_dims=self.config.get('decoder_dims', [128, 256])
        )
        
        self._scorer = AnomalyScorer(self.config.get('scorer_config', {}))
        
        self._input_dim = input_dim
    
    def forward(self, features: np.ndarray, 
                modality_scores: Optional[Dict[str, float]] = None) -> AnomalyScore:
        """
        前向传播 - 完整的异常检测流程
        
        Args:
            features: 输入特征
            modality_scores: 各模态单独分数
        
        Returns:
            AnomalyScore对象
        """
        if features.ndim == 1:
            features = features[np.newaxis, :]
        
        logits, probs = self._classifier.forward(features)
        
        recon_error = self._autoencoder.compute_reconstruction_error(features)
        
        score = self._scorer.compute_score(
            classifier_prob=probs,
            reconstruction_error=recon_error.total_error,
            modality_scores=modality_scores,
            features=features
        )
        
        return score
    
    def predict(self, features: np.ndarray) -> Tuple[bool, float, str]:
        """
        简单预测接口
        
        Args:
            features: 输入特征
        
        Returns:
            (is_anomaly, score, severity)
        """
        score = self.forward(features)
        return score.is_anomaly, score.score, score.severity
    
    def get_classifier_probs(self, features: np.ndarray) -> np.ndarray:
        """获取分类器概率"""
        if features.ndim == 1:
            features = features[np.newaxis, :]
        
        _, probs = self._classifier.forward(features)
        return probs
    
    def get_reconstruction(self, features: np.ndarray) -> Tuple[np.ndarray, ReconstructionError]:
        """获取重构结果和误差"""
        if features.ndim == 1:
            features = features[np.newaxis, :]
        
        x_recon, _ = self._autoencoder.forward(features)
        error = self._autoencoder.compute_reconstruction_error(features)
        
        return x_recon, error
    
    def update_threshold(self, threshold: float) -> None:
        """更新异常阈值"""
        self._scorer.update_threshold(threshold)
    
    def get_threshold(self) -> float:
        """获取当前阈值"""
        return self._scorer.get_threshold()
    
    def set_modality_weights(self, weights: Dict[str, float]) -> None:
        """设置模态权重"""
        self._scorer.set_modality_weights(weights)
    
    def get_input_dim(self) -> int:
        """获取输入维度"""
        return self._input_dim


import time
