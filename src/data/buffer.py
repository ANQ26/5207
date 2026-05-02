"""
数据缓冲区
==========

用于实时数据流处理的环形缓冲区和数据缓存
- 支持多线程访问
- 支持滑动窗口提取
- 支持时间戳同步
"""

import threading
import time
import numpy as np
from typing import Optional, Generic, TypeVar, List, Dict, Any, Tuple
from collections import deque
from dataclasses import dataclass, field
from abc import ABC, abstractmethod


T = TypeVar('T')


class DataBuffer(ABC, Generic[T]):
    """数据缓冲区基类"""
    
    def __init__(self, max_size: int = 1000):
        """
        初始化缓冲区
        
        Args:
            max_size: 最大缓冲区大小
        """
        self._max_size = max_size
        self._lock = threading.Lock()
        self._buffer: deque = deque(maxlen=max_size)
    
    @abstractmethod
    def add(self, item: T) -> None:
        """添加项目到缓冲区"""
        pass
    
    @abstractmethod
    def get(self, n: int = 1) -> List[T]:
        """获取最新的n个项目"""
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """清空缓冲区"""
        pass
    
    def size(self) -> int:
        """获取当前大小"""
        with self._lock:
            return len(self._buffer)
    
    def is_full(self) -> bool:
        """检查是否已满"""
        with self._lock:
            return len(self._buffer) >= self._max_size
    
    def is_empty(self) -> bool:
        """检查是否为空"""
        with self._lock:
            return len(self._buffer) == 0


class CircularBuffer(DataBuffer[Any]):
    """通用环形缓冲区"""
    
    def __init__(self, max_size: int = 1000):
        super().__init__(max_size)
    
    def add(self, item: Any) -> None:
        """添加项目"""
        with self._lock:
            self._buffer.append(item)
    
    def get(self, n: int = 1) -> List[Any]:
        """获取最新的n个项目"""
        with self._lock:
            if n <= 0:
                return list(self._buffer)
            return list(self._buffer)[-n:]
    
    def get_all(self) -> List[Any]:
        """获取所有项目"""
        with self._lock:
            return list(self._buffer)
    
    def clear(self) -> None:
        """清空缓冲区"""
        with self._lock:
            self._buffer.clear()
    
    def get_batch(self, batch_size: int, step: int = 1) -> List[List[Any]]:
        """
        按滑动窗口获取批数据
        
        Args:
            batch_size: 窗口大小
            step: 步长
        
        Returns:
            窗口列表
        """
        with self._lock:
            data = list(self._buffer)
        
        if len(data) < batch_size:
            return [data]
        
        batches = []
        for i in range(0, len(data) - batch_size + 1, step):
            batches.append(data[i:i + batch_size])
        
        return batches


@dataclass
class TimedData:
    """带时间戳的数据"""
    data: Any
    timestamp: float = field(default_factory=time.time)


class TimeSeriesBuffer(DataBuffer[TimedData]):
    """时序数据专用缓冲区"""
    
    def __init__(self, max_size: int = 10000, sample_rate: int = 1000):
        """
        初始化时序缓冲区
        
        Args:
            max_size: 最大样本数
            sample_rate: 采样率
        """
        super().__init__(max_size)
        self._sample_rate = sample_rate
        self._expected_interval = 1.0 / sample_rate
    
    def add(self, item: Any, timestamp: Optional[float] = None) -> None:
        """
        添加时序数据点
        
        Args:
            item: 数据
            timestamp: 时间戳（可选）
        """
        timed_item = TimedData(
            data=item,
            timestamp=timestamp if timestamp is not None else time.time()
        )
        
        with self._lock:
            self._buffer.append(timed_item)
    
    def get(self, n: int = 1) -> List[TimedData]:
        """获取最新的n个数据点"""
        with self._lock:
            if n <= 0:
                return list(self._buffer)
            return list(self._buffer)[-n:]
    
    def get_by_time_window(self, start_time: float, end_time: float) -> List[TimedData]:
        """
        按时间窗口获取数据
        
        Args:
            start_time: 开始时间
            end_time: 结束时间
        
        Returns:
            时间窗口内的数据
        """
        with self._lock:
            return [
                item for item in self._buffer
                if start_time <= item.timestamp <= end_time
            ]
    
    def get_last_seconds(self, seconds: float) -> List[TimedData]:
        """
        获取最近n秒的数据
        
        Args:
            seconds: 秒数
        
        Returns:
            最近的数据
        """
        now = time.time()
        return self.get_by_time_window(now - seconds, now)
    
    def to_numpy(self, include_timestamp: bool = False) -> np.ndarray:
        """
        转换为numpy数组
        
        Args:
            include_timestamp: 是否包含时间戳
        
        Returns:
            numpy数组
        """
        with self._lock:
            data_list = list(self._buffer)
        
        if not data_list:
            return np.array([])
        
        data_points = []
        for item in data_list:
            if include_timestamp:
                if isinstance(item.data, np.ndarray):
                    data_points.append(np.concatenate([[item.timestamp], item.data.flatten()]))
                else:
                    data_points.append([item.timestamp, item.data])
            else:
                if isinstance(item.data, np.ndarray):
                    data_points.append(item.data.flatten())
                else:
                    data_points.append([item.data])
        
        return np.array(data_points)
    
    def clear(self) -> None:
        """清空缓冲区"""
        with self._lock:
            self._buffer.clear()
    
    def get_sliding_windows(self, window_size: int, step: int = 1) -> List[np.ndarray]:
        """
        创建滑动窗口
        
        Args:
            window_size: 窗口大小
            step: 步长
        
        Returns:
            窗口数据列表
        """
        with self._lock:
            data = list(self._buffer)
        
        if len(data) < window_size:
            if not data:
                return []
            values = []
            for item in data:
                if isinstance(item.data, np.ndarray):
                    values.append(item.data.flatten())
                else:
                    values.append([item.data])
            return [np.array(values)]
        
        windows = []
        for i in range(0, len(data) - window_size + 1, step):
            window_data = data[i:i + window_size]
            values = []
            for item in window_data:
                if isinstance(item.data, np.ndarray):
                    values.append(item.data.flatten())
                else:
                    values.append([item.data])
            windows.append(np.array(values))
        
        return windows


class MultiModalBuffer:
    """多模态数据同步缓冲区"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化多模态缓冲区
        
        Args:
            config: 配置
        """
        self.config = config or {}
        
        max_size = self.config.get('max_size', 10000)
        
        self._vibration_buffer = TimeSeriesBuffer(
            max_size=max_size,
            sample_rate=self.config.get('vibration_sample_rate', 1000)
        )
        
        self._temperature_buffer = TimeSeriesBuffer(
            max_size=max_size // 10,
            sample_rate=self.config.get('temperature_sample_rate', 1)
        )
        
        self._video_buffer = TimeSeriesBuffer(
            max_size=max_size // 30,
            sample_rate=self.config.get('video_fps', 30)
        )
        
        self._sync_tolerance = self.config.get('sync_tolerance', 0.1)
        self._lock = threading.Lock()
    
    def add_vibration(self, data: Any, timestamp: Optional[float] = None) -> None:
        """添加振动数据"""
        self._vibration_buffer.add(data, timestamp)
    
    def add_temperature(self, data: Any, timestamp: Optional[float] = None) -> None:
        """添加温度数据"""
        self._temperature_buffer.add(data, timestamp)
    
    def add_video(self, frame: Any, timestamp: Optional[float] = None) -> None:
        """添加视频帧"""
        self._video_buffer.add(frame, timestamp)
    
    def get_synced_data(self, timestamp: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """
        获取同步的多模态数据
        
        Args:
            timestamp: 参考时间戳
        
        Returns:
            同步后的数据字典
        """
        if timestamp is None:
            timestamp = time.time()
        
        with self._lock:
            vibration_data = self._vibration_buffer.get_last_seconds(self._sync_tolerance)
            temperature_data = self._temperature_buffer.get_last_seconds(self._sync_tolerance)
            video_data = self._video_buffer.get_last_seconds(self._sync_tolerance)
        
        if not vibration_data and not temperature_data and not video_data:
            return None
        
        def get_closest(data_list: List[TimedData], target_time: float) -> Optional[TimedData]:
            if not data_list:
                return None
            
            closest = min(data_list, key=lambda x: abs(x.timestamp - target_time))
            if abs(closest.timestamp - target_time) <= self._sync_tolerance:
                return closest
            return None
        
        vib_closest = get_closest(vibration_data, timestamp)
        temp_closest = get_closest(temperature_data, timestamp)
        vid_closest = get_closest(video_data, timestamp)
        
        result = {
            'timestamp': timestamp,
            'vibration': vib_closest.data if vib_closest else None,
            'temperature': temp_closest.data if temp_closest else None,
            'video': vid_closest.data if vid_closest else None,
            'vibration_timestamp': vib_closest.timestamp if vib_closest else None,
            'temperature_timestamp': temp_closest.timestamp if temp_closest else None,
            'video_timestamp': vid_closest.timestamp if vid_closest else None,
        }
        
        return result
    
    def get_vibration_window(self, window_size: int, step: int = 1) -> List[np.ndarray]:
        """获取振动数据的滑动窗口"""
        return self._vibration_buffer.get_sliding_windows(window_size, step)
    
    def get_recent_frames(self, n: int = 1) -> List[Any]:
        """获取最近的n帧"""
        items = self._video_buffer.get(n)
        return [item.data for item in items]
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取缓冲区统计"""
        return {
            'vibration_count': self._vibration_buffer.size(),
            'temperature_count': self._temperature_buffer.size(),
            'video_count': self._video_buffer.size(),
            'vibration_full': self._vibration_buffer.is_full(),
            'temperature_full': self._temperature_buffer.is_full(),
            'video_full': self._video_buffer.is_full(),
        }
    
    def clear(self) -> None:
        """清空所有缓冲区"""
        with self._lock:
            self._vibration_buffer.clear()
            self._temperature_buffer.clear()
            self._video_buffer.clear()
