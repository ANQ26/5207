"""
时序数据处理器
==============

负责振动、温度等时序数据的预处理、特征提取和标准化
- 数据标准化/归一化
- 时域特征提取
- 频域特征提取
- 滑动窗口处理
"""

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass


@dataclass
class TimeSeriesFeatures:
    """时序特征"""
    
    # 时域特征
    mean: float
    std: float
    max_val: float
    min_val: float
    peak_to_peak: float
    rms: float
    skewness: float
    kurtosis: float
    crest_factor: float
    energy: float
    
    # 频域特征
    dominant_freq: float
    freq_band_energy: np.ndarray
    spectral_centroid: float
    spectral_bandwidth: float
    
    # 原始数据引用
    raw_data: Optional[np.ndarray] = None


class TimeSeriesProcessor:
    """时序数据处理器"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化时序处理器
        
        Args:
            config: 配置参数
        """
        self.config = config or {}
        
        self._sample_rate = self.config.get('sample_rate', 1000)
        self._window_size = self.config.get('window_size', 64)
        self._overlap = self.config.get('overlap', 0.5)
        self._num_freq_bands = self.config.get('num_freq_bands', 8)
        
        self._vibration_scale = self.config.get('vibration_scale', 1.0)
        self._temperature_scale = self.config.get('temperature_scale', 1.0)
        
        self._vibration_mean = self.config.get('vibration_mean', 0.0)
        self._vibration_std = self.config.get('vibration_std', 1.0)
        self._temperature_mean = self.config.get('temperature_mean', 25.0)
        self._temperature_std = self.config.get('temperature_std', 5.0)
        
        self._frequency_bands = self._initialize_frequency_bands()
    
    def _initialize_frequency_bands(self) -> np.ndarray:
        """初始化频带划分"""
        nyquist = self._sample_rate / 2
        return np.logspace(
            np.log10(1),
            np.log10(nyquist),
            self._num_freq_bands + 1
        )
    
    def normalize_vibration(self, data: np.ndarray) -> np.ndarray:
        """
        标准化振动数据
        
        Args:
            data: 原始振动数据 [channels, samples] 或 [samples]
        
        Returns:
            标准化后的数据
        """
        data = data * self._vibration_scale
        data = (data - self._vibration_mean) / (self._vibration_std + 1e-8)
        return data
    
    def normalize_temperature(self, data: float) -> float:
        """
        标准化温度数据
        
        Args:
            data: 原始温度值
        
        Returns:
            标准化后的温度值
        """
        normalized = (data - self._temperature_mean) / (self._temperature_std + 1e-8)
        return normalized * self._temperature_scale
    
    def extract_time_domain_features(self, data: np.ndarray) -> Dict[str, float]:
        """
        提取时域特征
        
        Args:
            data: 时序数据
        
        Returns:
            时域特征字典
        """
        if len(data) == 0:
            return {
                'mean': 0.0, 'std': 0.0, 'max_val': 0.0, 'min_val': 0.0,
                'peak_to_peak': 0.0, 'rms': 0.0, 'skewness': 0.0,
                'kurtosis': 0.0, 'crest_factor': 0.0, 'energy': 0.0
            }
        
        mean_val = np.mean(data)
        std_val = np.std(data)
        max_val = np.max(np.abs(data))
        min_val = np.min(data)
        peak_to_peak = np.max(data) - np.min(data)
        rms_val = np.sqrt(np.mean(data ** 2))
        
        n = len(data)
        if std_val > 1e-8:
            skewness = np.sum(((data - mean_val) / std_val) ** 3) / n
            kurtosis = np.sum(((data - mean_val) / std_val) ** 4) / n - 3
        else:
            skewness = 0.0
            kurtosis = 0.0
        
        crest_factor = max_val / (rms_val + 1e-8)
        energy = np.sum(data ** 2) / n
        
        return {
            'mean': mean_val,
            'std': std_val,
            'max_val': max_val,
            'min_val': min_val,
            'peak_to_peak': peak_to_peak,
            'rms': rms_val,
            'skewness': skewness,
            'kurtosis': kurtosis,
            'crest_factor': crest_factor,
            'energy': energy
        }
    
    def extract_frequency_domain_features(self, data: np.ndarray) -> Dict:
        """
        提取频域特征
        
        Args:
            data: 时序数据
        
        Returns:
            频域特征字典
        """
        n = len(data)
        if n == 0:
            return {
                'dominant_freq': 0.0,
                'freq_band_energy': np.zeros(self._num_freq_bands),
                'spectral_centroid': 0.0,
                'spectral_bandwidth': 0.0
            }
        
        yf = fft(data)
        xf = fftfreq(n, 1.0 / self._sample_rate)
        
        pos_mask = xf >= 0
        xf = xf[pos_mask]
        yf = np.abs(yf[pos_mask])
        
        if len(yf) > 0:
            dominant_idx = np.argmax(yf)
            dominant_freq = xf[dominant_idx]
        else:
            dominant_freq = 0.0
        
        freq_band_energy = np.zeros(self._num_freq_bands)
        for i in range(self._num_freq_bands):
            low = self._frequency_bands[i]
            high = self._frequency_bands[i + 1]
            mask = (xf >= low) & (xf < high)
            freq_band_energy[i] = np.sum(yf[mask] ** 2)
        
        total_energy = np.sum(yf ** 2) + 1e-8
        spectral_centroid = np.sum(xf * yf ** 2) / total_energy
        
        if len(xf) > 1:
            spectral_bandwidth = np.sqrt(
                np.sum(((xf - spectral_centroid) ** 2) * (yf ** 2)) / total_energy
            )
        else:
            spectral_bandwidth = 0.0
        
        return {
            'dominant_freq': dominant_freq,
            'freq_band_energy': freq_band_energy,
            'spectral_centroid': spectral_centroid,
            'spectral_bandwidth': spectral_bandwidth
        }
    
    def extract_features(self, data: np.ndarray, include_raw: bool = False) -> TimeSeriesFeatures:
        """
        提取完整的时序特征
        
        Args:
            data: 时序数据
            include_raw: 是否包含原始数据
        
        Returns:
            TimeSeriesFeatures对象
        """
        time_features = self.extract_time_domain_features(data)
        freq_features = self.extract_frequency_domain_features(data)
        
        return TimeSeriesFeatures(
            mean=time_features['mean'],
            std=time_features['std'],
            max_val=time_features['max_val'],
            min_val=time_features['min_val'],
            peak_to_peak=time_features['peak_to_peak'],
            rms=time_features['rms'],
            skewness=time_features['skewness'],
            kurtosis=time_features['kurtosis'],
            crest_factor=time_features['crest_factor'],
            energy=time_features['energy'],
            dominant_freq=freq_features['dominant_freq'],
            freq_band_energy=freq_features['freq_band_energy'],
            spectral_centroid=freq_features['spectral_centroid'],
            spectral_bandwidth=freq_features['spectral_bandwidth'],
            raw_data=data if include_raw else None
        )
    
    def create_sliding_windows(self, data: np.ndarray) -> List[np.ndarray]:
        """
        创建滑动窗口
        
        Args:
            data: 原始时序数据
        
        Returns:
            窗口数据列表
        """
        if len(data) < self._window_size:
            return [data]
        
        windows = []
        step = int(self._window_size * (1 - self._overlap))
        
        for i in range(0, len(data) - self._window_size + 1, step):
            windows.append(data[i:i + self._window_size])
        
        return windows
    
    def apply_filter(self, data: np.ndarray, filter_type: str = 'bandpass',
                     lowcut: float = 1.0, highcut: float = 500.0,
                     order: int = 4) -> np.ndarray:
        """
        应用数字滤波器
        
        Args:
            data: 输入数据
            filter_type: 滤波器类型 ('lowpass', 'highpass', 'bandpass', 'bandstop')
            lowcut: 低截止频率
            highcut: 高截止频率
            order: 滤波器阶数
        
        Returns:
            滤波后的数据
        """
        nyquist = 0.5 * self._sample_rate
        
        if filter_type == 'bandpass':
            low = lowcut / nyquist
            high = highcut / nyquist
            b, a = signal.butter(order, [low, high], btype='bandpass')
        elif filter_type == 'lowpass':
            high = highcut / nyquist
            b, a = signal.butter(order, high, btype='lowpass')
        elif filter_type == 'highpass':
            low = lowcut / nyquist
            b, a = signal.butter(order, low, btype='highpass')
        else:
            return data
        
        filtered_data = signal.filtfilt(b, a, data)
        return filtered_data
    
    def compute_envelope(self, data: np.ndarray) -> np.ndarray:
        """
        计算包络谱（用于轴承故障检测）
        
        Args:
            data: 输入振动数据
        
        Returns:
            包络谱
        """
        analytic_signal = signal.hilbert(data)
        amplitude_envelope = np.abs(analytic_signal)
        return amplitude_envelope
    
    def update_normalization_params(self, vibration_data: np.ndarray, temperature_data: np.ndarray) -> None:
        """
        在线更新归一化参数
        
        Args:
            vibration_data: 新的振动数据
            temperature_data: 新的温度数据
        """
        alpha = 0.01
        
        new_vib_mean = np.mean(vibration_data)
        new_vib_std = np.std(vibration_data)
        
        self._vibration_mean = (1 - alpha) * self._vibration_mean + alpha * new_vib_mean
        self._vibration_std = (1 - alpha) * self._vibration_std + alpha * new_vib_std
        
        new_temp_mean = np.mean(temperature_data)
        new_temp_std = np.std(temperature_data)
        
        self._temperature_mean = (1 - alpha) * self._temperature_mean + alpha * new_temp_mean
        self._temperature_std = (1 - alpha) * self._temperature_std + alpha * new_temp_std
    
    def process_vibration_sequence(self, data: np.ndarray) -> Tuple[np.ndarray, TimeSeriesFeatures]:
        """
        处理完整的振动序列
        
        Args:
            data: 原始振动数据 [samples, channels]
        
        Returns:
            (标准化数据, 特征对象)
        """
        normalized = self.normalize_vibration(data)
        
        if data.ndim == 2:
            combined_data = data.flatten()
        else:
            combined_data = data
        
        features = self.extract_features(combined_data)
        
        return normalized, features
    
    def get_feature_vector(self, features: TimeSeriesFeatures) -> np.ndarray:
        """
        将特征对象转换为向量
        
        Args:
            features: TimeSeriesFeatures对象
        
        Returns:
            特征向量
        """
        time_features = np.array([
            features.mean,
            features.std,
            features.max_val,
            features.min_val,
            features.peak_to_peak,
            features.rms,
            features.skewness,
            features.kurtosis,
            features.crest_factor,
            features.energy
        ])
        
        freq_features = np.array([
            features.dominant_freq,
            features.spectral_centroid,
            features.spectral_bandwidth
        ])
        
        return np.concatenate([time_features, freq_features, features.freq_band_energy])
