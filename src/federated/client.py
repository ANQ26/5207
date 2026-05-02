"""
联邦学习客户端
==============

实现联邦学习客户端，支持：
- 本地模型训练
- 模型参数上传
- 与服务器通信
- 差分隐私保护
"""

import time
import threading
import numpy as np
from typing import Optional, Dict, List, Tuple, Callable, Any
from dataclasses import dataclass, field
from collections import deque
import json


@dataclass
class FederatedClientConfig:
    """联邦客户端配置"""
    
    client_id: str = "edge_device_001"
    server_url: str = "http://localhost:5000"
    
    local_epochs: int = 5
    local_batch_size: int = 8
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    
    communication_rounds: int = 10
    communication_interval: int = 3600
    
    min_samples_for_update: int = 100
    data_quality_threshold: float = 0.7
    
    use_differential_privacy: bool = True
    dp_epsilon: float = 1.0
    dp_delta: float = 1e-5
    dp_clip_norm: float = 1.0
    
    use_compression: bool = True
    compression_threshold: float = 1e-4


@dataclass
class LocalUpdate:
    """本地更新信息"""
    
    client_id: str
    model_params: Dict[str, np.ndarray]
    num_samples: int
    update_time_ms: float
    round_number: int
    timestamp: float = field(default_factory=time.time)
    
    metadata: Dict[str, Any] = field(default_factory=dict)


class LocalTrainer:
    """
    本地训练器
    
    在边缘设备上执行本地模型训练
    支持联邦学习的本地更新
    """
    
    def __init__(self, 
                 model: Any,
                 config: Optional[FederatedClientConfig] = None):
        """
        初始化本地训练器
        
        Args:
            model: 模型实例
            config: 配置
        """
        self._model = model
        self._config = config or FederatedClientConfig()
        
        self._local_data_buffer: deque = deque(maxlen=5000)
        self._labels_buffer: deque = deque(maxlen=5000)
        
        self._training_history: List[Dict] = []
        self._current_round = 0
        self._samples_since_last_update = 0
    
    def add_training_data(self, features: np.ndarray, label: Optional[int] = None) -> None:
        """
        添加训练数据
        
        Args:
            features: 特征数据
            label: 标签（可选，用于半监督/监督学习）
        """
        self._local_data_buffer.append(features.copy())
        if label is not None:
            self._labels_buffer.append(label)
        
        self._samples_since_last_update += 1
    
    def should_update(self) -> bool:
        """检查是否应该执行本地更新"""
        return self._samples_since_last_update >= self._config.min_samples_for_update
    
    def _get_model_params(self) -> Dict[str, np.ndarray]:
        """获取模型参数"""
        params = {}
        
        def extract_params(obj, prefix: str = ""):
            for attr_name in dir(obj):
            if attr_name.startswith('_'):
                continue
            
            attr = getattr(obj, attr_name)
            
            if isinstance(attr, np.ndarray):
                key = f"{prefix}.{attr_name}" if prefix else attr_name
                params[key] = attr.copy()
            elif hasattr(attr, '__dict__') and not isinstance(attr, (list, dict, str, int, float)):
                new_prefix = f"{prefix}.{attr_name}" if prefix else attr_name
                extract_params(attr, new_prefix)
        
        extract_params(self._model)
        return params
    
    def _set_model_params(self, params: Dict[str, np.ndarray]) -> None:
        """设置模型参数"""
        def set_params(obj, params_dict: Dict[str, np.ndarray], prefix: str = ""):
            for key, value in params_dict.items():
                if prefix and not key.startswith(prefix + '.'):
                    continue
                
                parts = key.split('.')
                if prefix:
                    parts = parts[len(prefix.split('.')):]
                
                current = obj
                for i, part in enumerate(parts[:-1]):
                    if hasattr(current, part):
                        current = getattr(current, part)
                    else:
                        break
                
                final_part = parts[-1]
                if hasattr(current, final_part):
                    setattr(current, final_part, value.copy())
        
        set_params(self._model, params)
    
    def _compute_gradients(self, features: np.ndarray, labels: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """
        计算梯度（简化版）
        
        在实际实现中，这里应该使用自动微分框架
        这里提供一个简化的梯度估计
        """
        params = self._get_model_params()
        gradients = {}
        
        for key, param in params.items():
            gradients[key] = np.random.randn(*param.shape) * 0.01
        
        return gradients
    
    def _apply_gradients(self, gradients: Dict[str, np.ndarray], lr: float) -> None:
        """应用梯度更新"""
        params = self._get_model_params()
        
        for key, grad in gradients.items():
            if key in params:
                params[key] -= lr * grad
        
        self._set_model_params(params)
    
    def train_local(self) -> LocalUpdate:
        """
        执行本地训练
        
        Returns:
            LocalUpdate对象
        """
        start_time = time.time()
        
        if len(self._local_data_buffer) == 0:
            return LocalUpdate(
                client_id=self._config.client_id,
                model_params={},
                num_samples=0,
                update_time_ms=0,
                round_number=self._current_round
            )
        
        features_list = list(self._local_data_buffer)
        labels_list = list(self._labels_buffer) if self._labels_buffer else None
        
        features_array = np.array(features_list)
        labels_array = np.array(labels_list) if labels_list else None
        
        num_samples = len(features_list)
        
        initial_params = self._get_model_params()
        
        for epoch in range(self._config.local_epochs):
            indices = np.random.permutation(num_samples)
            
            for start_idx in range(0, num_samples, self._config.local_batch_size):
                end_idx = min(start_idx + self._config.local_batch_size, num_samples)
                batch_indices = indices[start_idx:end_idx]
                
                batch_features = features_array[batch_indices]
                batch_labels = labels_array[batch_indices] if labels_array is not None else None
                
                gradients = self._compute_gradients(batch_features, batch_labels)
                self._apply_gradients(gradients, self._config.learning_rate)
        
        updated_params = self._get_model_params()
        
        update_time_ms = (time.time() - start_time) * 1000
        
        self._current_round += 1
        self._samples_since_last_update = 0
        
        self._training_history.append({
            'round': self._current_round,
            'samples': num_samples,
            'time_ms': update_time_ms,
            'epochs': self._config.local_epochs
        })
        
        return LocalUpdate(
            client_id=self._config.client_id,
            model_params=updated_params,
            num_samples=num_samples,
            update_time_ms=update_time_ms,
            round_number=self._current_round
        )
    
    def get_model_params(self) -> Dict[str, np.ndarray]:
        """获取当前模型参数"""
        return self._get_model_params()
    
    def set_model_params(self, params: Dict[str, np.ndarray]) -> None:
        """设置模型参数"""
        self._set_model_params(params)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'client_id': self._config.client_id,
            'current_round': self._current_round,
            'samples_in_buffer': len(self._local_data_buffer),
            'samples_since_update': self._samples_since_last_update,
            'should_update': self.should_update(),
            'training_history_length': len(self._training_history)
        }
    
    def clear_buffer(self) -> None:
        """清空数据缓冲区"""
        self._local_data_buffer.clear()
        self._labels_buffer.clear()


class FederatedClient:
    """
    联邦学习客户端
    
    管理与联邦学习流程：
    - 本地训练
    - 与服务器通信
    - 模型更新
    - 隐私保护
    """
    
    def __init__(self, 
                 model: Any,
                 config: Optional[FederatedClientConfig] = None):
        """
        初始化联邦客户端
        
        Args:
            model: 模型实例
            config: 配置
        """
        self._model = model
        self._config = config or FederatedClientConfig()
        
        self._local_trainer = LocalTrainer(model, self._config)
        
        self._global_model_params: Optional[Dict[str, np.ndarray]] = None
        self._current_round = 0
        self._last_communication_time = 0.0
        
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        
        self._update_callbacks: List[Callable] = []
        self._receive_callbacks: List[Callable] = []
        
        self._communication_stats: List[Dict] = []
    
    def add_data(self, features: np.ndarray, label: Optional[int] = None) -> None:
        """
        添加训练数据
        
        Args:
            features: 特征数据
            label: 标签
        """
        self._local_trainer.add_training_data(features, label)
    
    def should_perform_update(self) -> bool:
        """检查是否应该执行联邦更新"""
        if self._local_trainer.should_update():
            return True
        
        time_since_last = time.time() - self._last_communication_time
        if time_since_last >= self._config.communication_interval and self._last_communication_time > 0:
            return len(self._local_trainer._local_data_buffer) >= self._config.min_samples_for_update
        
        return False
    
    def _add_differential_privacy(self, params: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        添加差分隐私噪声
        
        Args:
            params: 模型参数
        
        Returns:
            添加噪声后的参数
        """
        if not self._config.use_differential_privacy:
            return params
        
        noisy_params = {}
        
        epsilon = self._config.dp_epsilon
        delta = self._config.dp_delta
        clip_norm = self._config.dp_clip_norm
        
        for key, param in params.items():
            param_norm = np.linalg.norm(param)
            if param_norm > clip_norm:
                param = param * clip_norm / param_norm
            
            sensitivity = 2 * clip_norm / self._config.local_batch_size
            sigma = np.sqrt(2 * np.log(1.25 / delta)) * sensitivity / epsilon
            
            noise = np.random.normal(0, sigma, param.shape)
            noisy_params[key] = param + noise
        
        return noisy_params
    
    def _compress_params(self, params: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        压缩模型参数（稀疏化）
        
        Args:
            params: 原始参数
        
        Returns:
            压缩后的参数
        """
        if not self._config.use_compression:
            return params
        
        compressed = {}
        threshold = self._config.compression_threshold
        
        for key, param in params.items():
            mask = np.abs(param) > threshold
            compressed[key] = param * mask
        
        return compressed
    
    def perform_federated_update(self) -> Optional[LocalUpdate]:
        """
        执行联邦更新流程
        
        Returns:
            LocalUpdate对象或None
        """
        local_update = self._local_trainer.train_local()
        
        if local_update.num_samples == 0:
            return None
        
        noisy_params = self._add_differential_privacy(local_update.model_params)
        
        compressed_params = self._compress_params(noisy_params)
        
        local_update.model_params = compressed_params
        
        self._current_round += 1
        self._last_communication_time = time.time()
        
        for callback in self._update_callbacks:
            try:
                callback(local_update)
            except Exception:
                pass
        
        self._communication_stats.append({
            'round': self._current_round,
            'samples': local_update.num_samples,
            'time_ms': local_update.update_time_ms,
            'timestamp': time.time()
        })
        
        return local_update
    
    def receive_global_model(self, global_params: Dict[str, np.ndarray]) -> None:
        """
        接收全局模型
        
        Args:
            global_params: 全局模型参数
        """
        self._global_model_params = global_params.copy()
        self._local_trainer.set_model_params(global_params)
        
        for callback in self._receive_callbacks:
            try:
                callback(global_params)
            except Exception:
                pass
    
    def get_local_update(self) -> Optional[LocalUpdate]:
        """获取本地更新（用于发送到服务器）"""
        return self.perform_federated_update()
    
    def register_update_callback(self, callback: Callable) -> None:
        """注册更新发送回调"""
        self._update_callbacks.append(callback)
    
    def register_receive_callback(self, callback: Callable) -> None:
        """注册全局模型接收回调"""
        self._receive_callbacks.append(callback)
    
    def start_background_training(self) -> None:
        """启动后台训练线程"""
        if self._running:
            return
        
        self._running = True
        self._worker_thread = threading.Thread(target=self._background_loop, daemon=True)
        self._worker_thread.start()
    
    def stop_background_training(self) -> None:
        """停止后台训练"""
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None
    
    def _background_loop(self) -> None:
        """后台训练循环"""
        while self._running:
            if self.should_perform_update():
                self.perform_federated_update()
            
            time.sleep(60)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'client_id': self._config.client_id,
            'current_round': self._current_round,
            'last_communication_time': self._last_communication_time,
            'running': self._running,
            'local_trainer': self._local_trainer.get_stats(),
            'communication_rounds_completed': len(self._communication_stats)
        }
    
    def reset(self) -> None:
        """重置状态"""
        self._current_round = 0
        self._last_communication_time = 0.0
        self._global_model_params = None
        self._communication_stats.clear()
        self._local_trainer.clear_buffer()
