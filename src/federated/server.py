"""
联邦学习服务器
==============

实现联邦学习服务器，支持：
- 联邦平均算法 (FedAvg)
- 模型参数聚合
- 客户端管理
- 全局模型更新
"""

import time
import threading
import numpy as np
from typing import Optional, Dict, List, Tuple, Callable, Any
from dataclasses import dataclass, field
from collections import defaultdict
from abc import ABC, abstractmethod


@dataclass
class FederatedServerConfig:
    """联邦服务器配置"""
    
    max_clients: int = 100
    min_clients_per_round: int = 3
    
    communication_rounds: int = 100
    communication_interval: int = 3600
    
    aggregation_strategy: str = "fedavg"
    
    use_weighted_average: bool = True
    clip_threshold: float = 1.0
    
    model_update_threshold: float = 0.01
    
    enable_staleness_aware: bool = True
    staleness_threshold: int = 5


@dataclass
class ClientUpdate:
    """客户端更新信息"""
    
    client_id: str
    model_params: Dict[str, np.ndarray]
    num_samples: int
    round_number: int
    timestamp: float = field(default_factory=time.time)
    
    staleness: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class ModelAggregator(ABC):
    """模型聚合器基类"""
    
    @abstractmethod
    def aggregate(self, updates: List[ClientUpdate]) -> Dict[str, np.ndarray]:
        """聚合模型更新"""
        pass


class FedAvgAggregator(ModelAggregator):
    """
    联邦平均聚合器
    
    实现FedAvg算法：
    - 按样本数量加权平均
    - 支持陈旧感知
    """
    
    def __init__(self, config: Optional[FederatedServerConfig] = None):
        self._config = config or FederatedServerConfig()
    
    def aggregate(self, updates: List[ClientUpdate]) -> Dict[str, np.ndarray]:
        """
        聚合客户端更新
        
        Args:
            updates: 客户端更新列表
        
        Returns:
            聚合后的模型参数
        """
        if not updates:
            return {}
        
        sample_counts = [u.num_samples for u in updates]
        total_samples = sum(sample_counts)
        
        if total_samples == 0:
            return {}
        
        weights = np.array(sample_counts) / total_samples
        
        if self._config.enable_staleness_aware:
            staleness_weights = []
            for u in updates:
                if u.staleness > self._config.staleness_threshold:
                    staleness_weights.append(0.0)
                else:
                    staleness_weights.append(1.0 / (1.0 + u.staleness))
            
            staleness_weights = np.array(staleness_weights)
            if staleness_weights.sum() > 0:
                weights = weights * staleness_weights
                weights = weights / weights.sum()
        
        aggregated_params = {}
        param_keys = set()
        for update in updates:
            param_keys.update(update.model_params.keys())
        
        for key in param_keys:
            params_list = []
            valid_weights = []
            
            for i, update in enumerate(updates):
                if key in update.model_params:
                    params_list.append(update.model_params[key])
                    valid_weights.append(weights[i])
            
            if not params_list:
                continue
            
            valid_weights = np.array(valid_weights)
            valid_weights = valid_weights / valid_weights.sum()
            
            params_stack = np.stack(params_list)
            
            if params_stack.ndim == 2:
                aggregated = np.zeros_like(params_stack[0])
                for i in range(len(params_list)):
                    aggregated += valid_weights[i] * params_stack[i]
            else:
                aggregated = np.average(params_stack, axis=0, weights=valid_weights)
            
            aggregated_params[key] = aggregated
        
        return aggregated_params


class FedProxAggregator(ModelAggregator):
    """
    FedProx 聚合器
    
    考虑客户端之间的异质性
    """
    
    def __init__(self, config: Optional[FederatedServerConfig] = None, mu: float = 0.1):
        self._config = config or FederatedServerConfig()
        self._mu = mu
        self._global_params: Optional[Dict[str, np.ndarray]] = None
    
    def set_global_params(self, params: Dict[str, np.ndarray]) -> None:
        """设置全局参数"""
        self._global_params = params.copy()
    
    def aggregate(self, updates: List[ClientUpdate]) -> Dict[str, np.ndarray]:
        """
        聚合（带近端项）
        
        注意：FedProx的近端项通常在客户端训练时应用
        这里服务器端聚合仍使用加权平均
        """
        if not updates:
            return {}
        
        sample_counts = [u.num_samples for u in updates]
        total_samples = sum(sample_counts)
        
        if total_samples == 0:
            return {}
        
        weights = np.array(sample_counts) / total_samples
        
        aggregated_params = {}
        param_keys = set()
        for update in updates:
            param_keys.update(update.model_params.keys())
        
        for key in param_keys:
            params_list = []
            valid_weights = []
            
            for i, update in enumerate(updates):
                if key in update.model_params:
                    params_list.append(update.model_params[key])
                    valid_weights.append(weights[i])
            
            if not params_list:
                continue
            
            valid_weights = np.array(valid_weights)
            valid_weights = valid_weights / valid_weights.sum()
            
            params_stack = np.stack(params_list)
            
            if params_stack.ndim == 2:
                aggregated = np.zeros_like(params_stack[0])
                for i in range(len(params_list)):
                    aggregated += valid_weights[i] * params_stack[i]
            else:
                aggregated = np.average(params_stack, axis=0, weights=valid_weights)
            
            aggregated_params[key] = aggregated
        
        return aggregated_params


class FederatedServer:
    """
    联邦学习服务器
    
    管理联邦学习流程：
    - 客户端注册
    - 模型分发
    - 更新聚合
    - 全局模型更新
    """
    
    def __init__(self, 
                 initial_model_params: Optional[Dict[str, np.ndarray]] = None,
                 config: Optional[FederatedServerConfig] = None):
        """
        初始化联邦服务器
        
        Args:
            initial_model_params: 初始模型参数
            config: 配置
        """
        self._config = config or FederatedServerConfig()
        
        self._global_model_params: Dict[str, np.ndarray] = initial_model_params or {}
        
        self._registered_clients: Dict[str, Dict] = {}
        self._pending_updates: Dict[int, List[ClientUpdate]] = defaultdict(list)
        
        self._current_round = 0
        self._round_start_time = time.time()
        
        strategy = self._config.aggregation_strategy
        if strategy == "fedprox":
            self._aggregator = FedProxAggregator(self._config)
        else:
            self._aggregator = FedAvgAggregator(self._config)
        
        self._update_history: List[Dict] = []
        self._model_update_callbacks: List[Callable] = []
        
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
    
    def register_client(self, client_id: str, metadata: Optional[Dict] = None) -> bool:
        """
        注册客户端
        
        Args:
            client_id: 客户端ID
            metadata: 元数据
        
        Returns:
            是否成功注册
        """
        if len(self._registered_clients) >= self._config.max_clients:
            return False
        
        self._registered_clients[client_id] = {
            'client_id': client_id,
            'metadata': metadata or {},
            'last_seen': time.time(),
            'last_update_round': -1,
            'update_count': 0
        }
        
        return True
    
    def unregister_client(self, client_id: str) -> bool:
        """注销客户端"""
        if client_id in self._registered_clients:
            del self._registered_clients[client_id]
            return True
        return False
    
    def get_global_model_params(self) -> Dict[str, np.ndarray]:
        """获取全局模型参数"""
        return self._global_model_params.copy()
    
    def submit_client_update(self, update: ClientUpdate) -> bool:
        """
        提交客户端更新
        
        Args:
            update: 客户端更新
        
        Returns:
            是否接受更新
        """
        if update.client_id not in self._registered_clients:
            return False
        
        client_info = self._registered_clients[update.client_id]
        client_info['last_seen'] = time.time()
        client_info['last_update_round'] = update.round_number
        client_info['update_count'] += 1
        
        update.staleness = self._current_round - update.round_number
        
        self._pending_updates[self._current_round].append(update)
        
        return True
    
    def should_aggregate(self) -> bool:
        """检查是否应该执行聚合"""
        current_updates = self._pending_updates[self._current_round]
        return len(current_updates) >= self._config.min_clients_per_round
    
    def perform_aggregation(self) -> Dict[str, np.ndarray]:
        """
        执行模型聚合
        
        Returns:
            新的全局模型参数
        """
        current_updates = self._pending_updates[self._current_round]
        
        if not current_updates:
            return self._global_model_params
        
        if isinstance(self._aggregator, FedProxAggregator):
            self._aggregator.set_global_params(self._global_model_params)
        
        aggregated = self._aggregator.aggregate(current_updates)
        
        if aggregated:
            self._update_history.append({
                'round': self._current_round,
                'num_clients': len(current_updates),
                'total_samples': sum(u.num_samples for u in current_updates),
                'timestamp': time.time()
            })
            
            self._global_model_params = aggregated
            
            for callback in self._model_update_callbacks:
                try:
                    callback(self._global_model_params, self._current_round)
                except Exception:
                    pass
        
        self._current_round += 1
        
        return self._global_model_params
    
    def start_round(self) -> None:
        """开始新一轮"""
        self._round_start_time = time.time()
    
    def get_client_stats(self) -> Dict[str, Any]:
        """获取客户端统计"""
        return {
            'registered_clients': len(self._registered_clients),
            'clients_in_current_round': len(self._pending_updates[self._current_round]),
            'current_round': self._current_round,
            'min_clients_required': self._config.min_clients_per_round
        }
    
    def get_model_stats(self) -> Dict[str, Any]:
        """获取模型统计"""
        param_count = 0
        if self._global_model_params:
            for param in self._global_model_params.values():
                param_count += param.size
        
        return {
            'num_parameters': param_count,
            'num_update_rounds': len(self._update_history),
            'current_round': self._current_round,
            'aggregation_strategy': self._config.aggregation_strategy
        }
    
    def register_update_callback(self, callback: Callable) -> None:
        """注册模型更新回调"""
        self._model_update_callbacks.append(callback)
    
    def start_background_aggregation(self) -> None:
        """启动后台聚合线程"""
        if self._running:
            return
        
        self._running = True
        self._worker_thread = threading.Thread(target=self._background_loop, daemon=True)
        self._worker_thread.start()
    
    def stop_background_aggregation(self) -> None:
        """停止后台聚合"""
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None
    
    def _background_loop(self) -> None:
        """后台循环"""
        while self._running:
            if self.should_aggregate():
                self.perform_aggregation()
            
            time.sleep(10)
    
    def get_updates_for_round(self, round_number: int) -> List[ClientUpdate]:
        """获取指定轮次的更新"""
        return self._pending_updates.get(round_number, [])
    
    def reset(self) -> None:
        """重置状态"""
        self._current_round = 0
        self._pending_updates.clear()
        self._update_history.clear()
        self._global_model_params = {}
        self._registered_clients.clear()
