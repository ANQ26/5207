"""
视频处理器
==========

负责监控视频流的预处理、特征提取和帧处理
- 帧尺寸调整
- 归一化
- 光流计算
- 运动特征提取
"""

import numpy as np
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass


@dataclass
class VideoFeatures:
    """视频帧特征"""
    
    # 视觉特征
    mean_intensity: float
    std_intensity: float
    histogram: np.ndarray
    
    # 运动特征
    motion_magnitude: float
    motion_direction: float
    optical_flow_stats: Dict[str, float]
    
    # 边缘特征
    edge_density: float
    edge_strength: float
    
    # 原始帧
    raw_frame: Optional[np.ndarray] = None


class VideoProcessor:
    """视频帧处理器"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化视频处理器
        
        Args:
            config: 配置参数
        """
        self.config = config or {}
        
        self._target_size = self.config.get('target_size', (224, 224))
        self._normalize = self.config.get('normalize', True)
        self._mean = self.config.get('mean', np.array([0.485, 0.456, 0.406]))
        self._std = self.config.get('std', np.array([0.229, 0.224, 0.225]))
        
        self._histogram_bins = self.config.get('histogram_bins', 256)
        self._prev_frame: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None
    
    def _ensure_cv2(self) -> bool:
        """检查并导入OpenCV"""
        try:
            import cv2
            self._cv2 = cv2
            return True
        except ImportError:
            self._cv2 = None
            return False
    
    def resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        调整帧尺寸
        
        Args:
            frame: 原始帧 (H, W, C)
        
        Returns:
            调整后的帧
        """
        if not self._ensure_cv2():
            return self._simple_resize(frame)
        
        h, w = self._target_size
        return self._cv2.resize(frame, (w, h), interpolation=self._cv2.INTER_LINEAR)
    
    def _simple_resize(self, frame: np.ndarray) -> np.ndarray:
        """简单的调整尺寸（无OpenCV）"""
        h, w = self._target_size
        orig_h, orig_w = frame.shape[:2]
        
        y_step = orig_h // h
        x_step = orig_w // w
        
        if len(frame.shape) == 3:
            resized = frame[::y_step, ::x_step, :]
        else:
            resized = frame[::y_step, ::x_step]
        
        return resized[:h, :w]
    
    def normalize_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        标准化帧（用于深度学习）
        
        Args:
            frame: 原始帧 (uint8, 0-255)
        
        Returns:
            标准化后的帧 (float32, 0-1)
        """
        if frame.dtype == np.uint8:
            frame = frame.astype(np.float32) / 255.0
        
        if self._normalize:
            frame = (frame - self._mean) / self._std
        
        return frame
    
    def to_gray(self, frame: np.ndarray) -> np.ndarray:
        """
        转换为灰度图
        
        Args:
            frame: BGR/RGB帧
        
        Returns:
            灰度图
        """
        if len(frame.shape) == 3:
            if self._ensure_cv2():
                return self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)
            else:
                return np.mean(frame, axis=2).astype(frame.dtype)
        return frame
    
    def compute_histogram(self, frame: np.ndarray) -> np.ndarray:
        """
        计算颜色直方图
        
        Args:
            frame: 输入帧
        
        Returns:
            归一化直方图
        """
        if self._ensure_cv2():
            hist = []
            for i in range(3):
                h = self._cv2.calcHist([frame], [i], None, [self._histogram_bins], [0, 256])
                hist.append(h.flatten())
            hist = np.concatenate(hist)
        else:
            hist = np.zeros(3 * self._histogram_bins)
            for c in range(min(3, frame.shape[2] if len(frame.shape) > 2 else 1)):
                if len(frame.shape) > 2:
                    channel = frame[:, :, c]
                else:
                    channel = frame
                counts, _ = np.histogram(channel, bins=self._histogram_bins, range=(0, 256))
                hist[c * self._histogram_bins:(c + 1) * self._histogram_bins] = counts
        
        total = hist.sum() + 1e-8
        return hist / total
    
    def compute_optical_flow(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        计算光流
        
        Args:
            prev_gray: 前一帧灰度图
            curr_gray: 当前帧灰度图
        
        Returns:
            (光流矩阵, 统计特征字典)
        """
        if not self._ensure_cv2():
            return self._simple_motion(prev_gray, curr_gray)
        
        flow = self._cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        
        magnitude, angle = self._cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        stats = {
            'mean_magnitude': float(magnitude.mean()),
            'max_magnitude': float(magnitude.max()),
            'std_magnitude': float(magnitude.std()),
            'mean_angle': float(angle.mean()),
            'motion_density': float((magnitude > 1.0).mean())
        }
        
        return flow, stats
    
    def _simple_motion(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """简单的运动估计（无OpenCV）"""
        diff = curr_gray.astype(np.float32) - prev_gray.astype(np.float32)
        
        magnitude = np.abs(diff)
        angle = np.zeros_like(diff)
        
        stats = {
            'mean_magnitude': float(magnitude.mean()),
            'max_magnitude': float(magnitude.max()),
            'std_magnitude': float(magnitude.std()),
            'mean_angle': float(angle.mean()),
            'motion_density': float((magnitude > 10.0).mean())
        }
        
        flow = np.stack([diff, np.zeros_like(diff)], axis=-1)
        return flow, stats
    
    def detect_edges(self, gray: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        边缘检测
        
        Args:
            gray: 灰度图
        
        Returns:
            (边缘图, 统计特征)
        """
        if not self._ensure_cv2():
            return self._simple_edge_detect(gray)
        
        edges = self._cv2.Canny(gray, 50, 150)
        
        stats = {
            'edge_density': float(edges.sum() / (255.0 * edges.size)),
            'edge_strength': float(edges.mean())
        }
        
        return edges, stats
    
    def _simple_edge_detect(self, gray: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """简单的边缘检测（无OpenCV）"""
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
        
        def correlate(img, kernel):
            h, w = img.shape
            kh, kw = kernel.shape
            result = np.zeros((h - kh + 1, w - kw + 1))
            for i in range(h - kh + 1):
                for j in range(w - kw + 1):
                    result[i, j] = np.sum(img[i:i + kh, j:j + kw] * kernel)
            return result
        
        grad_x = correlate(gray.astype(np.float32), sobel_x)
        grad_y = correlate(gray.astype(np.float32), sobel_y)
        
        magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
        threshold = np.percentile(magnitude, 90)
        edges = (magnitude > threshold).astype(np.uint8) * 255
        
        stats = {
            'edge_density': float(edges.sum() / (255.0 * edges.size)),
            'edge_strength': float(magnitude.mean())
        }
        
        padded_edges = np.zeros_like(gray)
        h, w = edges.shape
        padded_edges[:h, :w] = edges
        
        return padded_edges, stats
    
    def extract_features(self, frame: np.ndarray, 
                         prev_frame: Optional[np.ndarray] = None) -> VideoFeatures:
        """
        提取视频帧特征
        
        Args:
            frame: 当前帧
            prev_frame: 前一帧（用于运动估计）
        
        Returns:
            VideoFeatures对象
        """
        gray = self.to_gray(frame)
        
        mean_intensity = float(gray.mean())
        std_intensity = float(gray.std())
        histogram = self.compute_histogram(frame)
        
        _, edge_stats = self.detect_edges(gray)
        
        motion_stats = {
            'mean_magnitude': 0.0,
            'max_magnitude': 0.0,
            'std_magnitude': 0.0,
            'mean_angle': 0.0,
            'motion_density': 0.0
        }
        
        if prev_frame is not None:
            prev_gray = self.to_gray(prev_frame)
            _, motion_stats = self.compute_optical_flow(prev_gray, gray)
        
        return VideoFeatures(
            mean_intensity=mean_intensity,
            std_intensity=std_intensity,
            histogram=histogram,
            motion_magnitude=motion_stats['mean_magnitude'],
            motion_direction=motion_stats['mean_angle'],
            optical_flow_stats=motion_stats,
            edge_density=edge_stats['edge_density'],
            edge_strength=edge_stats['edge_strength'],
            raw_frame=frame
        )
    
    def preprocess_for_model(self, frame: np.ndarray) -> np.ndarray:
        """
        预处理帧供模型输入
        
        Args:
            frame: 原始帧 (H, W, C)
        
        Returns:
            预处理后的帧 (1, C, H, W) 或 (C, H, W)
        """
        frame = self.resize_frame(frame)
        frame = self.normalize_frame(frame)
        
        if len(frame.shape) == 3:
            frame = np.transpose(frame, (2, 0, 1))
        
        return frame.astype(np.float32)
    
    def process_frame_sequence(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """
        处理视频帧序列
        
        Args:
            frames: 帧列表
        
        Returns:
            预处理后的帧列表
        """
        processed = []
        for frame in frames:
            processed.append(self.preprocess_for_model(frame))
        return processed
    
    def get_feature_vector(self, features: VideoFeatures) -> np.ndarray:
        """
        将视频特征转换为向量
        
        Args:
            features: VideoFeatures对象
        
        Returns:
            特征向量
        """
        basic_features = np.array([
            features.mean_intensity / 255.0,
            features.std_intensity / 255.0,
            features.motion_magnitude,
            features.motion_direction,
            features.edge_density,
            features.edge_strength
        ])
        
        histogram = features.histogram[::16]
        
        return np.concatenate([basic_features, histogram])
    
    def update_state(self, frame: np.ndarray) -> None:
        """
        更新内部状态（保存前一帧）
        
        Args:
            frame: 当前帧
        """
        self._prev_frame = frame.copy()
        self._prev_gray = self.to_gray(frame)
