"""
实时异常检测器
==============

实现毫秒级实时异常检测引擎：
- 实时数据处理管道
- 低延迟推理
- 性能监控
- 结果缓存
"""

import time
import threading
import numpy as np
from typing import Optional, Dict, List, Tuple, Callable, Any
from dataclasses import dataclass, field
from collections import deque
from abc import ABC, abstractmethod
import queue


@dataclass
class DetectionResult:
    """检测结果"""
    
    is_anomaly: bool
    score: float
    confidence: float
    severity: str
    
    vibration_score: Optional[float] = None
    temperature_score: Optional[float] = None
    video_score: Optional[float] = None
    
    inference_time_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    
    features: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectionPipelineConfig:
    """检测管道配置"""
    
    inference_batch_size: int = 1
    max_queue_size: int = 100
    
    enable_caching: bool = True
    cache_size: int = 10
    
    performance_monitoring: bool = True
    latency_threshold_ms: float = 100.0
    
    consecutive_anomalies_threshold: int = 3
    cooldown_period: int = 10


class BaseProcessor(ABC):
    """处理器基类"""
    
    @abstractmethod
    def process(self, data: Any) -> Any:
        """处理数据"""
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """重置状态"""
        pass


class LatencyMonitor:
    """延迟监视器"""
    
    def __init__(self, window_size: int = 100):
        self._window_size = window_size
        self._latencies: deque = deque(maxlen=window_size)
        self._lock = threading.Lock()
    
    def record(self, latency_ms: float) -> None:
        """记录延迟"""
        with self._lock:
            self._latencies.append(latency_ms)
    
    def get_stats(self) -> Dict[str, float]:
        """获取延迟统计"""
        with self._lock:
            if not self._latencies:
                return {
                    'count': 0,
                    'mean': 0.0,
                    'median': 0.0,
                    'p95': 0.0,
                    'p99': 0.0,
                    'max': 0.0,
                    'min': 0.0
                }
            
            latencies = np.array(self._latencies)
            
            return {
                'count': len(latencies),
                'mean': float(np.mean(latencies)),
                'median': float(np.median(latencies)),
                'p95': float(np.percentile(latencies, 95)),
                'p99': float(np.percentile(latencies, 99)),
                'max': float(np.max(latencies)),
                'min': float(np.min(latencies))
            }
    
    def reset(self) -> None:
        """重置"""
        with self._lock:
            self._latencies.clear()


class ResultCache:
    """结果缓存"""
    
    def __init__(self, max_size: int = 10):
        self._max_size = max_size
        self._cache: Dict[int, Tuple[float, DetectionResult]] = {}
        self._lock = threading.Lock()
    
    def _hash_data(self, data: Any) -> int:
        """简单哈希"""
        if isinstance(data, np.ndarray):
            return hash(data.tobytes())
        elif isinstance(data, dict):
            return hash(tuple(sorted(data.items())))
        return hash(data)
    
    def get(self, data: Any) -> Optional[DetectionResult]:
        """获取缓存结果"""
        key = self._hash_data(data)
        with self._lock:
            if key in self._cache:
                return self._cache[key][1]
        return None
    
    def put(self, data: Any, result: DetectionResult) -> None:
        """存入缓存"""
        key = self._hash_data(data)
        with self._lock:
            if len(self._cache) >= self._max_size:
                oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][0])
                del self._cache[oldest_key]
            
            self._cache[key] = (time.time(), result)
    
    def clear(self) -> None:
        """清空缓存"""
        with self._lock:
            self._cache.clear()


class RealTimeDetector:
    """
    实时异常检测器
    
    实现低延迟、毫秒级的实时异常检测
    支持异步处理、结果缓存和性能监控
    """
    
    def __init__(self, 
                 model: Any,
                 adaptive_threshold: Any,
                 config: Optional[DetectionPipelineConfig] = None):
        """
        初始化实时检测器
        
        Args:
            model: 异常检测模型
            adaptive_threshold: 自适应阈值
            config: 检测配置
        """
        self._model = model
        self._threshold = adaptive_threshold
        self._config = config or DetectionPipelineConfig()
        
        self._latency_monitor = LatencyMonitor(window_size=100)
        self._result_cache = ResultCache(max_size=self._config.cache_size)
        
        self._input_queue: queue.Queue = queue.Queue(maxsize=self._config.max_queue_size)
        self._output_queue: queue.Queue = queue.Queue(maxsize=self._config.max_queue_size)
        
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        
        self._consecutive_anomalies = 0
        self._in_cooldown = False
        self._cooldown_counter = 0
        
        self._callbacks: List[Callable] = []
    
    def detect(self, 
               features: np.ndarray,
               modality_scores: Optional[Dict[str, float]] = None) -> DetectionResult:
        """
        同步检测
        
        Args:
            features: 输入特征
            modality_scores: 各模态分数
        
        Returns:
            检测结果
        """
        start_time = time.time()
        
        if self._config.enable_caching:
            cached = self._result_cache.get(features)
            if cached is not None:
                return cached
        
        if hasattr(self._model, 'forward'):
            anomaly_score = self._model.forward(features, modality_scores)
        else:
            anomaly_score = self._model.predict(features)
        
        score = anomaly_score.score if hasattr(anomaly_score, 'score') else float(anomaly_score)
        confidence = anomaly_score.confidence if hasattr(anomaly_score, 'confidence') else 0.5
        severity = anomaly_score.severity if hasattr(anomaly_score, 'severity') else 'normal'
        
        is_anomaly = score >= self._threshold.get_threshold()
        
        if is_anomaly:
            self._consecutive_anomalies += 1
        else:
            self._consecutive_anomalies = max(0, self._consecutive_anomalies - 1)
        
        should_alert = self._consecutive_anomalies >= self._config.consecutive_anomalies_threshold
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        if self._config.performance_monitoring:
            self._latency_monitor.record(inference_time_ms)
        
        result = DetectionResult(
            is_anomaly=should_alert,
            score=score,
            confidence=confidence,
            severity=severity,
            vibration_score=modality_scores.get('vibration') if modality_scores else None,
            temperature_score=modality_scores.get('temperature') if modality_scores else None,
            video_score=modality_scores.get('video') if modality_scores else None,
            inference_time_ms=inference_time_ms,
            features=features.copy() if features is not None else None,
            metadata={
                'consecutive_anomalies': self._consecutive_anomalies,
                'threshold': self._threshold.get_threshold(),
                'should_alert': should_alert
            }
        )
        
        if self._config.enable_caching:
            self._result_cache.put(features, result)
        
        return result
    
    def detect_async(self, 
                     features: np.ndarray,
                     modality_scores: Optional[Dict[str, float]] = None,
                     callback: Optional[Callable] = None) -> None:
        """
        异步检测
        
        Args:
            features: 输入特征
            modality_scores: 各模态分数
            callback: 完成回调
        """
        try:
            self._input_queue.put_nowait({
                'features': features,
                'modality_scores': modality_scores,
                'callback': callback,
                'timestamp': time.time()
            })
        except queue.Full:
            pass
    
    def _worker_loop(self) -> None:
        """工作线程循环"""
        while self._running:
            try:
                item = self._input_queue.get(timeout=0.1)
                
                result = self.detect(
                    item['features'],
                    item['modality_scores']
                )
                
                try:
                    self._output_queue.put_nowait(result)
                except queue.Full:
                    try:
                        self._output_queue.get_nowait()
                        self._output_queue.put_nowait(result)
                    except queue.Empty:
                        pass
                
                if item['callback']:
                    try:
                        item['callback'](result)
                    except Exception:
                        pass
                
                for callback in self._callbacks:
                    try:
                        callback(result)
                    except Exception:
                        pass
                
            except queue.Empty:
                continue
            except Exception:
                continue
    
    def start(self) -> None:
        """启动异步检测"""
        if self._running:
            return
        
        self._running = True
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
    
    def stop(self) -> None:
        """停止异步检测"""
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None
    
    def get_latest_result(self) -> Optional[DetectionResult]:
        """获取最新结果"""
        try:
            return self._output_queue.get_nowait()
        except queue.Empty:
            return None
    
    def get_all_results(self) -> List[DetectionResult]:
        """获取所有待处理结果"""
        results = []
        while True:
            try:
                result = self._output_queue.get_nowait()
                results.append(result)
            except queue.Empty:
                break
        return results
    
    def register_callback(self, callback: Callable) -> None:
        """注册结果回调"""
        with self._lock:
            self._callbacks.append(callback)
    
    def unregister_callback(self, callback: Callable) -> None:
        """注销回调"""
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计"""
        return {
            'latency': self._latency_monitor.get_stats(),
            'queue_size': {
                'input': self._input_queue.qsize(),
                'output': self._output_queue.qsize()
            },
            'consecutive_anomalies': self._consecutive_anomalies,
            'threshold': self._threshold.get_threshold()
        }
    
    def reset(self) -> None:
        """重置状态"""
        with self._lock:
            self._consecutive_anomalies = 0
            self._in_cooldown = False
            self._cooldown_counter = 0
            self._latency_monitor.reset()
            self._result_cache.clear()
            
            while not self._input_queue.empty():
                try:
                    self._input_queue.get_nowait()
                except queue.Empty:
                    break
            
            while not self._output_queue.empty():
                try:
                    self._output_queue.get_nowait()
                except queue.Empty:
                    break
    
    def is_running(self) -> bool:
        """检查是否运行中"""
        return self._running


class DetectionPipeline:
    """
    完整的检测管道
    
    整合数据预处理、模型推理、阈值判断和结果输出
    """
    
    def __init__(self, 
                 timeseries_processor: Any,
                 video_processor: Any,
                 timeseries_encoder: Any,
                 video_encoder: Any,
                 fusion_model: Any,
                 anomaly_detector: Any,
                 adaptive_threshold: Any,
                 config: Optional[DetectionPipelineConfig] = None):
        """
        初始化检测管道
        
        Args:
            timeseries_processor: 时序数据处理器
            video_processor: 视频处理器
            timeseries_encoder: 时序编码器
            video_encoder: 视频编码器
            fusion_model: 多模态融合模型
            anomaly_detector: 异常检测器
            adaptive_threshold: 自适应阈值
            config: 配置
        """
        self._ts_processor = timeseries_processor
        self._video_processor = video_processor
        self._ts_encoder = timeseries_encoder
        self._video_encoder = video_encoder
        self._fusion = fusion_model
        self._detector = anomaly_detector
        self._threshold = adaptive_threshold
        
        self._config = config or DetectionPipelineConfig()
        
        self._realtime_detector = RealTimeDetector(
            model=self._detector,
            adaptive_threshold=self._threshold,
            config=self._config
        )
        
        self._prev_frame: Optional[np.ndarray] = None
    
    def process(self, 
                vibration: np.ndarray,
                temperature: float,
                video_frame: Optional[np.ndarray] = None) -> DetectionResult:
        """
        完整处理流程
        
        Args:
            vibration: 振动数据
            temperature: 温度值
            video_frame: 视频帧（可选）
        
        Returns:
            检测结果
        """
        start_time = time.time()
        
        vibration_norm, vib_features = self._ts_processor.process_vibration_sequence(vibration)
        
        temp_norm = self._ts_processor.normalize_temperature(temperature)
        
        if hasattr(self._ts_processor, 'get_feature_vector'):
            vib_feature_vec = self._ts_processor.get_feature_vector(vib_features)
        else:
            vib_feature_vec = vibration_norm.flatten()
        
        video_features = None
        if video_frame is not None and self._video_encoder:
            processed_frame = self._video_processor.preprocess_for_model(video_frame)
            
            if self._prev_frame is not None:
                video_feat = self._video_processor.extract_features(video_frame, self._prev_frame)
            else:
                video_feat = self._video_processor.extract_features(video_frame)
            
            video_features = self._video_processor.get_feature_vector(video_feat)
            
            self._prev_frame = video_frame.copy()
        
        vib_encoded = self._ts_encoder.forward(vibration_norm)
        
        features_dict = {'vibration': vib_encoded.reshape(1, -1)}
        
        if video_features is not None:
            features_dict['video'] = video_features.reshape(1, -1)
        
        features_dict['temperature'] = np.array([[temp_norm]])
        
        fused_features = self._fusion.forward(features_dict)
        
        modality_scores = {}
        if hasattr(self._detector, '_scorer'):
            pass
        
        result = self._realtime_detector.detect(fused_features, modality_scores)
        
        self._threshold.update(result.score, result.is_anomaly)
        
        return result
    
    def process_async(self,
                      vibration: np.ndarray,
                      temperature: float,
                      video_frame: Optional[np.ndarray] = None,
                      callback: Optional[Callable] = None) -> None:
        """
        异步处理
        
        Args:
            vibration: 振动数据
            temperature: 温度值
            video_frame: 视频帧
            callback: 结果回调
        """
        if not self._realtime_detector.is_running():
            self._realtime_detector.start()
        
        self.process(vibration, temperature, video_frame)
        
        if callback:
            pass
    
    def start(self) -> None:
        """启动管道"""
        self._realtime_detector.start()
    
    def stop(self) -> None:
        """停止管道"""
        self._realtime_detector.stop()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'realtime_detector': self._realtime_detector.get_performance_stats(),
            'threshold': self._threshold.get_stats()
        }
    
    def reset(self) -> None:
        """重置状态"""
        self._realtime_detector.reset()
        self._threshold.reset()
        self._prev_frame = None
