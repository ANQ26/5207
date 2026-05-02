"""
自适应阈值算法
==============

实现多种自适应阈值方法：
- EWMA: 指数加权移动平均
- 百分位数法: 基于统计分布的动态阈值
- 孤立森林: 基于异常检测的阈值
"""

import numpy as np
from typing import Optional, Dict, List, Tuple, Callable
from dataclasses import dataclass
from abc import ABC, abstractmethod
from collections import deque


@dataclass
class ThresholdConfig:
    """阈值配置"""
    
    method: str = "ewma"
    initial_threshold: float = 0.5
    adaptation_rate: float = 0.01
    min_threshold: float = 0.3
    max_threshold: float = 0.9
    window_size: int = 100
    
    percentile: float = 95.0
    ewm_alpha: float = 0.3
    
    contamination: float = 0.05
    n_estimators: int = 100


class BaseThresholdMethod(ABC):
    """阈值方法基类"""
    
    def __init__(self, config: Optional[ThresholdConfig] = None):
        self.config = config or ThresholdConfig()
        self._threshold = self.config.initial_threshold
        self._initialized = False
    
    @abstractmethod
    def update(self, score: float, is_anomaly: bool = False) -> float:
        """更新阈值"""
        pass
    
    @abstractmethod
    def get_threshold(self) -> float:
        """获取当前阈值"""
        pass
    
    @abstractmethod
    def is_anomaly(self, score: float) -> Tuple[bool, float]:
        """判断是否异常"""
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """重置状态"""
        pass


class EWMAMethod(BaseThresholdMethod):
    """
    指数加权移动平均法
    
    使用指数加权移动平均来动态调整阈值
    对近期数据赋予更高权重，适合非平稳数据
    """
    
    def __init__(self, config: Optional[ThresholdConfig] = None):
        super().__init__(config)
        
        self._alpha = self.config.ewm_alpha
        self._mean = 0.0
        self._var = 0.0
        self._count = 0
        
        self._n_std = 3.0
    
    def update(self, score: float, is_anomaly: bool = False) -> float:
        """
        更新阈值
        
        Args:
            score: 当前分数
            is_anomaly: 是否标记为异常（异常点不用于更新统计量）
        
        Returns:
            新的阈值
        """
        if not is_anomaly:
            self._count += 1
            
            if self._count == 1:
                self._mean = score
                self._var = 0.0
            else:
                delta = score - self._mean
                self._mean += self._alpha * delta
                self._var = (1 - self._alpha) * (self._var + self._alpha * delta ** 2)
            
            std = np.sqrt(self._var + 1e-8)
            new_threshold = self._mean + self._n_std * std
            
            new_threshold = max(self.config.min_threshold, 
                                min(self.config.max_threshold, new_threshold))
            
            self._threshold = new_threshold
        
        return self._threshold
    
    def get_threshold(self) -> float:
        """获取当前阈值"""
        return self._threshold
    
    def get_stats(self) -> Dict[str, float]:
        """获取统计信息"""
        return {
            'mean': self._mean,
            'var': self._var,
            'std': np.sqrt(self._var + 1e-8),
            'count': self._count,
            'threshold': self._threshold
        }
    
    def is_anomaly(self, score: float) -> Tuple[bool, float]:
        """判断是否异常"""
        is_anom = score >= self._threshold
        deviation = score - self._threshold
        return is_anom, deviation
    
    def reset(self) -> None:
        """重置状态"""
        self._mean = 0.0
        self._var = 0.0
        self._count = 0
        self._threshold = self.config.initial_threshold


class PercentileMethod(BaseThresholdMethod):
    """
    百分位数法
    
    使用滑动窗口内数据的百分位数作为阈值
    适合数据分布相对稳定的场景
    """
    
    def __init__(self, config: Optional[ThresholdConfig] = None):
        super().__init__(config)
        
        self._window_size = self.config.window_size
        self._percentile = self.config.percentile
        self._scores = deque(maxlen=self._window_size)
        
        self._min_samples = max(10, self._window_size // 10)
    
    def update(self, score: float, is_anomaly: bool = False) -> float:
        """
        更新阈值
        
        Args:
            score: 当前分数
            is_anomaly: 是否为异常（异常点可选择是否加入窗口）
        
        Returns:
            新的阈值
        """
        if not is_anomaly:
            self._scores.append(score)
        
        if len(self._scores) >= self._min_samples:
            scores_array = np.array(self._scores)
            new_threshold = np.percentile(scores_array, self._percentile)
            
            new_threshold = max(self.config.min_threshold,
                                min(self.config.max_threshold, new_threshold))
            
            self._threshold = new_threshold
            self._initialized = True
        
        return self._threshold
    
    def get_threshold(self) -> float:
        """获取当前阈值"""
        return self._threshold
    
    def get_stats(self) -> Dict[str, float]:
        """获取统计信息"""
        if len(self._scores) == 0:
            return {
                'count': 0,
                'mean': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0,
                'threshold': self._threshold
            }
        
        scores_array = np.array(self._scores)
        return {
            'count': len(self._scores),
            'mean': float(np.mean(scores_array)),
            'std': float(np.std(scores_array)),
            'min': float(np.min(scores_array)),
            'max': float(np.max(scores_array)),
            f'p{self._percentile}': float(np.percentile(scores_array, self._percentile)),
            'threshold': self._threshold
        }
    
    def is_anomaly(self, score: float) -> Tuple[bool, float]:
        """判断是否异常"""
        is_anom = score >= self._threshold
        deviation = score - self._threshold
        return is_anom, deviation
    
    def reset(self) -> None:
        """重置状态"""
        self._scores.clear()
        self._threshold = self.config.initial_threshold
        self._initialized = False


class IsolationForestMethod(BaseThresholdMethod):
    """
    孤立森林法（简化版）
    
    使用隔离森林的思想来检测异常
    通过随机分割来估计异常分数
    """
    
    def __init__(self, config: Optional[ThresholdConfig] = None):
        super().__init__(config)
        
        self._contamination = self.config.contamination
        self._n_estimators = self.config.n_estimators
        self._max_samples = 256
        
        self._normal_data: deque = deque(maxlen=self._max_samples)
        self._forest: List[Dict] = []
        self._threshold_scores: deque = deque(maxlen=self.config.window_size)
        
        self._min_samples = 50
    
    def _build_tree(self, data: np.ndarray, max_depth: int = 10) -> Dict:
        """构建一棵隔离树"""
        if len(data) <= 1 or max_depth == 0:
            return {'type': 'leaf', 'size': len(data)}
        
        n_features = data.shape[1]
        feature = np.random.randint(0, n_features)
        
        min_val = np.min(data[:, feature])
        max_val = np.max(data[:, feature])
        
        if min_val == max_val:
            return {'type': 'leaf', 'size': len(data)}
        
        split_value = np.random.uniform(min_val, max_val)
        
        left_mask = data[:, feature] < split_value
        right_mask = ~left_mask
        
        left_data = data[left_mask]
        right_data = data[right_mask]
        
        return {
            'type': 'node',
            'feature': feature,
            'split_value': split_value,
            'left': self._build_tree(left_data, max_depth - 1),
            'right': self._build_tree(right_data, max_depth - 1)
        }
    
    def _path_length(self, sample: np.ndarray, tree: Dict, current_depth: int = 0) -> float:
        """计算样本在树中的路径长度"""
        if tree['type'] == 'leaf':
            if tree['size'] <= 1:
                return current_depth
            return current_depth + self._c_factor(tree['size'])
        
        feature = tree['feature']
        split_value = tree['split_value']
        
        if sample[feature] < split_value:
            return self._path_length(sample, tree['left'], current_depth + 1)
        else:
            return self._path_length(sample, tree['right'], current_depth + 1)
    
    def _c_factor(self, n: int) -> float:
        """隔离森林的调整因子"""
        if n <= 1:
            return 0.0
        elif n == 2:
            return 1.0
        else:
            return 2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n
    
    def _build_forest(self) -> None:
        """构建森林"""
        if len(self._normal_data) < self._min_samples:
            return
        
        data_array = np.array(self._normal_data)
        
        self._forest = []
        for _ in range(self._n_estimators):
            sample_size = min(self._max_samples, len(data_array))
            indices = np.random.choice(len(data_array), sample_size, replace=False)
            sample_data = data_array[indices]
            tree = self._build_tree(sample_data)
            self._forest.append(tree)
    
    def _compute_score(self, sample: np.ndarray) -> float:
        """计算异常分数"""
        if not self._forest:
            return 0.5
        
        path_lengths = []
        for tree in self._forest:
            pl = self._path_length(sample, tree)
            path_lengths.append(pl)
        
        avg_pl = np.mean(path_lengths)
        
        n = len(self._normal_data) if self._normal_data else 100
        c = self._c_factor(n)
        
        score = 2 ** (-avg_pl / c)
        
        return float(score)
    
    def update(self, score: float, is_anomaly: bool = False) -> float:
        """
        更新阈值
        
        Args:
            score: 当前分数（这里score是特征向量或原始分数）
            is_anomaly: 是否为异常
        
        Returns:
            新的阈值
        """
        if not is_anomaly:
            if isinstance(score, np.ndarray):
                self._normal_data.append(score.flatten())
            else:
                self._normal_data.append(np.array([score]))
        
        if len(self._normal_data) >= self._min_samples and len(self._forest) == 0:
            self._build_forest()
        
        self._threshold_scores.append(score if isinstance(score, (int, float)) else 0.5)
        
        if len(self._threshold_scores) >= self._min_samples:
            scores_array = np.array([s if isinstance(s, (int, float)) else 0.5 
                                    for s in self._threshold_scores])
            new_threshold = np.percentile(scores_array, 100 * (1 - self._contamination))
            
            new_threshold = max(self.config.min_threshold,
                                min(self.config.max_threshold, new_threshold))
            
            self._threshold = new_threshold
            self._initialized = True
        
        return self._threshold
    
    def get_threshold(self) -> float:
        """获取当前阈值"""
        return self._threshold
    
    def get_stats(self) -> Dict[str, float]:
        """获取统计信息"""
        return {
            'normal_samples': len(self._normal_data),
            'forest_trees': len(self._forest),
            'threshold': self._threshold,
            'contamination': self._contamination
        }
    
    def is_anomaly(self, score: float) -> Tuple[bool, float]:
        """判断是否异常"""
        if isinstance(score, np.ndarray) and len(self._forest) > 0:
            if_score = self._compute_score(score.flatten())
            combined_score = if_score
        else:
            combined_score = score if isinstance(score, (int, float)) else 0.5
        
        is_anom = combined_score >= self._threshold
        deviation = combined_score - self._threshold
        return is_anom, deviation
    
    def reset(self) -> None:
        """重置状态"""
        self._normal_data.clear()
        self._forest.clear()
        self._threshold_scores.clear()
        self._threshold = self.config.initial_threshold
        self._initialized = False


class AdaptiveThreshold:
    """
    自适应阈值管理器
    
    整合多种阈值方法，支持动态切换和组合
    """
    
    def __init__(self, config: Optional[ThresholdConfig] = None):
        """
        初始化自适应阈值
        
        Args:
            config: 阈值配置
        """
        self.config = config or ThresholdConfig()
        
        method = self.config.method
        
        if method == "percentile":
            self._method = PercentileMethod(self.config)
        elif method == "isolation_forest":
            self._method = IsolationForestMethod(self.config)
        else:
            self._method = EWMAMethod(self.config)
        
        self._method_type = method
        self._consecutive_anomalies = 0
        self._cooldown_counter = 0
        self._false_alarm_suppression = True
    
    def update(self, score: float, is_anomaly: bool = False) -> float:
        """
        更新阈值
        
        Args:
            score: 当前分数
            is_anomaly: 是否为异常
        
        Returns:
            新的阈值
        """
        if is_anomaly:
            self._consecutive_anomalies += 1
            self._cooldown_counter = 0
        else:
            if self._cooldown_counter > 0:
                self._cooldown_counter -= 1
            if self._cooldown_counter == 0:
                self._consecutive_anomalies = 0
        
        return self._method.update(score, is_anomaly)
    
    def get_threshold(self) -> float:
        """获取当前阈值"""
        return self._method.get_threshold()
    
    def is_anomaly(self, score: float) -> Tuple[bool, float, str]:
        """
        判断是否异常
        
        Args:
            score: 当前分数
        
        Returns:
            (是否异常, 偏差值, 状态说明)
        """
        is_anom, deviation = self._method.is_anomaly(score)
        
        if is_anom:
            self._consecutive_anomalies += 1
            status = "anomaly_detected"
        else:
            self._consecutive_anomalies = max(0, self._consecutive_anomalies - 1)
            status = "normal"
        
        return is_anom, deviation, status
    
    def should_alert(self, score: float, consecutive_threshold: int = 3) -> Tuple[bool, str]:
        """
        判断是否应该发出警报（带误报抑制）
        
        Args:
            score: 当前分数
            consecutive_threshold: 连续异常次数阈值
        
        Returns:
            (是否报警, 原因说明)
        """
        is_anom, deviation, status = self.is_anomaly(score)
        
        if not is_anom:
            return False, "normal"
        
        if not self._false_alarm_suppression:
            return True, "anomaly_detected"
        
        if self._consecutive_anomalies >= consecutive_threshold:
            reason = f"consecutive_anomalies_{self._consecutive_anomalies}"
            return True, reason
        
        return False, f"pending_{self._consecutive_anomalies}_of_{consecutive_threshold}"
    
    def set_false_alarm_suppression(self, enabled: bool) -> None:
        """设置误报抑制"""
        self._false_alarm_suppression = enabled
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        base_stats = self._method.get_stats() if hasattr(self._method, 'get_stats') else {}
        
        return {
            **base_stats,
            'method': self._method_type,
            'consecutive_anomalies': self._consecutive_anomalies,
            'cooldown_counter': self._cooldown_counter,
            'false_alarm_suppression': self._false_alarm_suppression
        }
    
    def reset(self) -> None:
        """重置状态"""
        self._method.reset()
        self._consecutive_anomalies = 0
        self._cooldown_counter = 0
    
    def switch_method(self, method: str) -> None:
        """
        切换阈值方法
        
        Args:
            method: 方法名称 ('ewma', 'percentile', 'isolation_forest')
        """
        current_threshold = self._method.get_threshold()
        
        if method == "percentile":
            self._method = PercentileMethod(self.config)
        elif method == "isolation_forest":
            self._method = IsolationForestMethod(self.config)
        else:
            self._method = EWMAMethod(self.config)
        
        self._method_type = method
