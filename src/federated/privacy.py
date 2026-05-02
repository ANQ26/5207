"""
隐私保护模块
============

实现差分隐私保护：
- 梯度裁剪
- 高斯噪声添加
- 隐私预算追踪
"""

import time
import numpy as np
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass, field
from collections import deque
import math


@dataclass
class PrivacyConfig:
    """隐私配置"""
    
    use_differential_privacy: bool = True
    
    epsilon: float = 1.0
    delta: float = 1e-5
    
    gradient_clip_norm: float = 1.0
    
    noise_multiplier: float = 1.0
    
    max_gradients_per_step: int = 1000
    
    privacy_accountant_type: str = "rdp"
    
    enable_adaptive_noise: bool = False
    target_delta: float = 1e-5


@dataclass
class PrivacyBudget:
    """隐私预算追踪"""
    
    spent_epsilon: float = 0.0
    spent_delta: float = 0.0
    
    remaining_epsilon: float = 0.0
    remaining_delta: float = 0.0
    
    total_queries: int = 0
    timestamp: float = field(default_factory=time.time)


class DifferentialPrivacy:
    """
    差分隐私保护
    
    实现：
    - 梯度裁剪
    - 高斯噪声添加
    - RDP/DP隐私会计
    """
    
    def __init__(self, config: Optional[PrivacyConfig] = None):
        """
        初始化差分隐私
        
        Args:
            config: 隐私配置
        """
        self._config = config or PrivacyConfig()
        
        self._spent_epsilon = 0.0
        self._spent_delta = 0.0
        
        self._query_history: deque = deque(maxlen=1000)
        
        self._noise_scale_cache: Dict[int, float] = {}
    
    def _compute_noise_scale(self, 
                             sensitivity: float,
                             epsilon: float,
                             delta: float,
                             num_samples: int = 1) -> float:
        """
        计算噪声尺度
        
        使用 Gaussian 机制：
        σ = sqrt(2 * ln(1.25/δ)) * Δ / ε
        """
        if epsilon <= 0:
            return float('inf')
        
        if delta <= 0 or delta >= 1:
            delta = self._config.target_delta
        
        privacy_loss = math.sqrt(2 * math.log(1.25 / delta))
        
        noise_scale = privacy_loss * sensitivity / epsilon
        
        if num_samples > 1:
            noise_scale = noise_scale / math.sqrt(num_samples)
        
        if self._config.noise_multiplier > 0:
            noise_scale = noise_scale * self._config.noise_multiplier
        
        return noise_scale
    
    def _clip_gradient(self, gradient: np.ndarray, clip_norm: float) -> np.ndarray:
        """
        裁剪梯度
        
        Args:
            gradient: 原始梯度
            clip_norm: 裁剪范数
        
        Returns:
            裁剪后的梯度
        """
        grad_norm = np.linalg.norm(gradient)
        
        if grad_norm > clip_norm:
            return gradient * clip_norm / grad_norm
        
        return gradient
    
    def add_gaussian_noise(self, 
                           data: np.ndarray,
                           sensitivity: float,
                           epsilon: Optional[float] = None,
                           delta: Optional[float] = None,
                           num_samples: int = 1) -> np.ndarray:
        """
        添加高斯噪声
        
        Args:
            data: 原始数据
            sensitivity: 敏感度
            epsilon: 隐私预算ε（覆盖配置）
            delta: 隐私预算δ（覆盖配置）
            num_samples: 样本数量
        
        Returns:
            添加噪声后的数据
        """
        if not self._config.use_differential_privacy:
            return data.copy()
        
        eps = epsilon if epsilon is not None else self._config.epsilon
        delt = delta if delta is not None else self._config.delta
        
        noise_scale = self._compute_noise_scale(sensitivity, eps, delt, num_samples)
        
        noise = np.random.normal(0, noise_scale, data.shape)
        
        noisy_data = data + noise
        
        self._update_privacy_budget(eps, delt)
        
        return noisy_data
    
    def clip_and_noise_gradient(self, 
                                 gradient: np.ndarray,
                                 clip_norm: Optional[float] = None,
                                 epsilon: Optional[float] = None,
                                 delta: Optional[float] = None) -> np.ndarray:
        """
        裁剪并添加噪声到梯度
        
        Args:
            gradient: 原始梯度
            clip_norm: 裁剪范数
            epsilon: 隐私预算
            delta: 隐私预算
        
        Returns:
            处理后的梯度
        """
        if not self._config.use_differential_privacy:
            return gradient.copy()
        
        cn = clip_norm if clip_norm is not None else self._config.gradient_clip_norm
        
        clipped = self._clip_gradient(gradient, cn)
        
        eps = epsilon if epsilon is not None else self._config.epsilon
        delt = delta if delta is not None else self._config.delta
        
        noise_scale = self._compute_noise_scale(cn, eps, delt)
        noise = np.random.normal(0, noise_scale, clipped.shape)
        
        noisy_gradient = clipped + noise
        
        self._update_privacy_budget(eps, delt)
        
        return noisy_gradient
    
    def _update_privacy_budget(self, epsilon: float, delta: float) -> None:
        """更新已使用的隐私预算"""
        if self._config.privacy_accountant_type == "rdp":
            self._spent_epsilon = max(self._spent_epsilon, epsilon)
        else:
            self._spent_epsilon += epsilon
        
        self._spent_delta = max(self._spent_delta, delta)
        
        self._query_history.append({
            'epsilon': epsilon,
            'delta': delta,
            'timestamp': time.time()
        })
    
    def get_privacy_budget(self) -> PrivacyBudget:
        """获取当前隐私预算状态"""
        return PrivacyBudget(
            spent_epsilon=self._spent_epsilon,
            spent_delta=self._spent_delta,
            remaining_epsilon=self._config.epsilon - self._spent_epsilon,
            remaining_delta=self._config.delta - self._spent_delta,
            total_queries=len(self._query_history)
        )
    
    def check_privacy_exhausted(self) -> bool:
        """检查隐私预算是否耗尽"""
        if self._config.privacy_accountant_type == "rdp":
            return self._spent_epsilon >= self._config.epsilon
        else:
            return self._spent_epsilon >= self._config.epsilon
    
    def reset(self) -> None:
        """重置隐私状态"""
        self._spent_epsilon = 0.0
        self._spent_delta = 0.0
        self._query_history.clear()
        self._noise_scale_cache.clear()


class PrivacyEngine:
    """
    隐私引擎
    
    整合差分隐私保护到训练流程：
    - 梯度裁剪
    - 噪声添加
    - 隐私预算管理
    """
    
    def __init__(self, 
                 config: Optional[PrivacyConfig] = None,
                 max_grad_norm: float = 1.0):
        """
        初始化隐私引擎
        
        Args:
            config: 隐私配置
            max_grad_norm: 最大梯度范数
        """
        self._config = config or PrivacyConfig()
        self._max_grad_norm = max_grad_norm
        
        self._dp = DifferentialPrivacy(self._config)
        
        self._gradient_norms: deque = deque(maxlen=1000)
        self._noise_scales: deque = deque(maxlen=1000)
        
        self._step_count = 0
    
    def clip_gradients(self, gradients: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        裁剪梯度字典
        
        Args:
            gradients: 梯度字典
        
        Returns:
            裁剪后的梯度
        """
        if not self._config.use_differential_privacy:
            return {k: v.copy() for k, v in gradients.items()}
        
        total_norm = 0.0
        for grad in gradients.values():
            if grad is not None:
                total_norm += np.sum(grad ** 2)
        
        total_norm = np.sqrt(total_norm)
        
        clip_coef = self._max_grad_norm / (total_norm + 1e-6)
        clip_coef_clamped = min(clip_coef, 1.0)
        
        self._gradient_norms.append(float(total_norm))
        
        clipped_gradients = {}
        for key, grad in gradients.items():
            if grad is not None:
                clipped_gradients[key] = grad * clip_coef_clamped
            else:
                clipped_gradients[key] = grad
        
        return clipped_gradients
    
    def add_noise(self, 
                  gradients: Dict[str, np.ndarray],
                  batch_size: int) -> Dict[str, np.ndarray]:
        """
        向梯度添加噪声
        
        Args:
            gradients: 梯度字典
            batch_size: 批次大小
        
        Returns:
            带噪声的梯度
        """
        if not self._config.use_differential_privacy:
            return {k: v.copy() for k, v in gradients.items()}
        
        sensitivity = self._max_grad_norm * 2
        
        epsilon = self._config.epsilon
        delta = self._config.delta
        
        noise_scale = self._dp._compute_noise_scale(
            sensitivity, epsilon, delta, batch_size
        )
        
        self._noise_scales.append(noise_scale)
        
        noisy_gradients = {}
        for key, grad in gradients.items():
            if grad is not None:
                noise = np.random.normal(0, noise_scale, grad.shape)
                noisy_gradients[key] = grad + noise
            else:
                noisy_gradients[key] = grad
        
        self._dp._update_privacy_budget(epsilon, delta)
        self._step_count += 1
        
        return noisy_gradients
    
    def process_gradients(self, 
                          gradients: Dict[str, np.ndarray],
                          batch_size: int) -> Dict[str, np.ndarray]:
        """
        处理梯度（裁剪 + 噪声）
        
        Args:
            gradients: 原始梯度
            batch_size: 批次大小
        
        Returns:
            处理后的梯度
        """
        clipped = self.clip_gradients(gradients)
        noisy = self.add_noise(clipped, batch_size)
        return noisy
    
    def get_privacy_budget(self) -> PrivacyBudget:
        """获取隐私预算"""
        return self._dp.get_privacy_budget()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        budget = self._dp.get_privacy_budget()
        
        avg_grad_norm = 0.0
        if self._gradient_norms:
            avg_grad_norm = sum(self._gradient_norms) / len(self._gradient_norms)
        
        avg_noise_scale = 0.0
        if self._noise_scales:
            avg_noise_scale = sum(self._noise_scales) / len(self._noise_scales)
        
        return {
            'privacy_budget': {
                'spent_epsilon': budget.spent_epsilon,
                'remaining_epsilon': budget.remaining_epsilon,
            },
            'gradient_stats': {
                'average_norm': avg_grad_norm,
                'max_norm': max(self._gradient_norms) if self._gradient_norms else 0.0,
                'samples': len(self._gradient_norms)
            },
            'noise_stats': {
                'average_scale': avg_noise_scale,
                'samples': len(self._noise_scales)
            },
            'steps': self._step_count,
            'config': {
                'use_dp': self._config.use_differential_privacy,
                'epsilon': self._config.epsilon,
                'delta': self._config.delta,
                'clip_norm': self._max_grad_norm
            }
        }
    
    def reset(self) -> None:
        """重置状态"""
        self._dp.reset()
        self._gradient_norms.clear()
        self._noise_scales.clear()
        self._step_count = 0
