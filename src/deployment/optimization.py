"""
模型优化模块
============

实现边缘部署优化：
- 模型量化
- 稀疏化
- 知识蒸馏
- 延迟优化
"""

import time
import numpy as np
from typing import Optional, Dict, List, Tuple, Callable, Any
from dataclasses import dataclass, field
from collections import deque
import math


@dataclass
class QuantizationConfig:
    """量化配置"""
    
    quant_type: str = "dynamic"
    
    num_bits: int = 8
    
    per_channel: bool = False
    
    symmetric: bool = True
    
    calibration_method: str = "minmax"
    
    quantization_threshold: float = 0.001
    
    preserve_sparsity: bool = True


@dataclass
class QuantizationStats:
    """量化统计"""
    
    original_size_bytes: int = 0
    quantized_size_bytes: int = 0
    compression_ratio: float = 0.0
    
    max_abs_error: float = 0.0
    mean_abs_error: float = 0.0
    relative_error: float = 0.0
    
    num_parameters: int = 0
    num_zero_parameters: int = 0
    sparsity_ratio: float = 0.0
    
    timestamp: float = field(default_factory=time.time)


class ModelOptimizer:
    """
    模型优化器
    
    实现：
    - 动态量化
    - 静态量化
    - 稀疏化
    - 模型修剪
    """
    
    def __init__(self, config: Optional[QuantizationConfig] = None):
        """
        初始化模型优化器
        
        Args:
            config: 量化配置
        """
        self._config = config or QuantizationConfig()
        
        self._calibration_stats: Dict[str, Dict] = {}
        self._quantization_ranges: Dict[str, Tuple[float, float]] = {}
    
    def _compute_scale_zero_point(self, 
                                   min_val: float, 
                                   max_val: float,
                                   num_bits: int = 8,
                                   symmetric: bool = True) -> Tuple[float, int]:
        """
        计算缩放因子和零点
        
        Args:
            min_val: 最小值
            max_val: 最大值
            num_bits: 位数
            symmetric: 是否对称
        
        Returns:
            (scale, zero_point)
        """
        q_min = -(2 ** (num_bits - 1))
        q_max = 2 ** (num_bits - 1) - 1
        
        if symmetric:
            max_abs = max(abs(min_val), abs(max_val))
            if max_abs == 0:
                return 1.0, 0
            
            scale = max_abs / q_max
            zero_point = 0
        else:
            if max_val == min_val:
                return 1.0, 0
            
            scale = (max_val - min_val) / (q_max - q_min)
            zero_point = int(round(q_min - min_val / scale))
            zero_point = max(q_min, min(q_max, zero_point))
        
        return scale, zero_point
    
    def _quantize_tensor(self, 
                          tensor: np.ndarray,
                          scale: float,
                          zero_point: int,
                          num_bits: int = 8) -> np.ndarray:
        """
        量化张量
        
        Args:
            tensor: 原始张量
            scale: 缩放因子
            zero_point: 零点
            num_bits: 位数
        
        Returns:
            量化后的int8张量
        """
        q_min = -(2 ** (num_bits - 1))
        q_max = 2 ** (num_bits - 1) - 1
        
        quantized = np.round(tensor / scale + zero_point)
        quantized = np.clip(quantized, q_min, q_max)
        
        return quantized.astype(np.int8)
    
    def _dequantize_tensor(self,
                            quantized: np.ndarray,
                            scale: float,
                            zero_point: int) -> np.ndarray:
        """
        反量化张量
        
        Args:
            quantized: 量化张量
            scale: 缩放因子
            zero_point: 零点
        
        Returns:
            反量化后的浮点张量
        """
        return (quantized.astype(np.float32) - zero_point) * scale
    
    def calibrate(self, calibration_data: List[np.ndarray], param_name: str = "default") -> None:
        """
        校准（用于静态量化）
        
        Args:
            calibration_data: 校准数据列表
            param_name: 参数名称
        """
        if not calibration_data:
            return
        
        all_values = np.concatenate([d.flatten() for d in calibration_data])
        
        if self._config.calibration_method == "minmax":
            min_val = float(all_values.min())
            max_val = float(all_values.max())
        elif self._config.calibration_method == "percentile":
            min_val = float(np.percentile(all_values, 1))
            max_val = float(np.percentile(all_values, 99))
        else:
            min_val = float(all_values.min())
            max_val = float(all_values.max())
        
        self._calibration_stats[param_name] = {
            'min': min_val,
            'max': max_val,
            'mean': float(all_values.mean()),
            'std': float(all_values.std()),
            'num_samples': len(calibration_data)
        }
        
        self._quantization_ranges[param_name] = (min_val, max_val)
    
    def quantize_dynamic(self, params: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict]]:
        """
        动态量化（运行时量化）
        
        Args:
            params: 参数字典
        
        Returns:
            (量化参数, 量化信息)
        """
        quantized_params = {}
        quant_info = {}
        
        for key, param in params.items():
            min_val = float(param.min())
            max_val = float(param.max())
            
            scale, zero_point = self._compute_scale_zero_point(
                min_val, max_val,
                self._config.num_bits,
                self._config.symmetric
            )
            
            if self._config.preserve_sparsity:
                sparse_mask = np.abs(param) < self._config.quantization_threshold
                quantized = self._quantize_tensor(param, scale, zero_point, self._config.num_bits)
                quantized[sparse_mask] = 0
            else:
                quantized = self._quantize_tensor(param, scale, zero_point, self._config.num_bits)
            
            quantized_params[key] = quantized
            quant_info[key] = {
                'scale': scale,
                'zero_point': zero_point,
                'min': min_val,
                'max': max_val,
                'shape': param.shape
            }
        
        return quantized_params, quant_info
    
    def quantize_static(self, params: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict]]:
        """
        静态量化（使用校准数据）
        
        Args:
            params: 参数字典
        
        Returns:
            (量化参数, 量化信息)
        """
        quantized_params = {}
        quant_info = {}
        
        for key, param in params.items():
            if key in self._quantization_ranges:
                min_val, max_val = self._quantization_ranges[key]
            elif "default" in self._quantization_ranges:
                min_val, max_val = self._quantization_ranges["default"]
            else:
                min_val = float(param.min())
                max_val = float(param.max())
            
            scale, zero_point = self._compute_scale_zero_point(
                min_val, max_val,
                self._config.num_bits,
                self._config.symmetric
            )
            
            quantized = self._quantize_tensor(param, scale, zero_point, self._config.num_bits)
            
            quantized_params[key] = quantized
            quant_info[key] = {
                'scale': scale,
                'zero_point': zero_point,
                'min': min_val,
                'max': max_val,
                'shape': param.shape
            }
        
        return quantized_params, quant_info
    
    def dequantize(self, 
                   quantized_params: Dict[str, np.ndarray],
                   quant_info: Dict[str, Dict]) -> Dict[str, np.ndarray]:
        """
        反量化参数
        
        Args:
            quantized_params: 量化参数
            quant_info: 量化信息
        
        Returns:
            反量化后的浮点参数
        """
        dequantized = {}
        
        for key, q_param in quantized_params.items():
            if key in quant_info:
                info = quant_info[key]
                dequantized[key] = self._dequantize_tensor(
                    q_param, info['scale'], info['zero_point']
                )
            else:
                dequantized[key] = q_param.astype(np.float32)
        
        return dequantized
    
    def sparsify(self, 
                  params: Dict[str, np.ndarray],
                  threshold: Optional[float] = None) -> Dict[str, np.ndarray]:
        """
        稀疏化参数（将小值设为0）
        
        Args:
            params: 参数字典
            threshold: 阈值，默认使用配置中的值
        
        Returns:
            稀疏化后的参数
        """
        if threshold is None:
            threshold = self._config.quantization_threshold
        
        sparse_params = {}
        
        for key, param in params.items():
            mask = np.abs(param) >= threshold
            sparse_params[key] = param * mask
        
        return sparse_params
    
    def compute_quantization_error(self,
                                    original: Dict[str, np.ndarray],
                                    quantized: Dict[str, np.ndarray],
                                    quant_info: Dict[str, Dict]) -> QuantizationStats:
        """
        计算量化误差
        
        Args:
            original: 原始参数
            quantized: 量化参数
            quant_info: 量化信息
        
        Returns:
            量化统计
        """
        dequantized = self.dequantize(quantized, quant_info)
        
        total_params = 0
        total_zeros = 0
        
        max_abs_error = 0.0
        total_abs_error = 0.0
        total_elements = 0
        
        original_size = 0
        quantized_size = 0
        
        for key in original.keys():
            orig = original[key]
            deq = dequantized.get(key, orig)
            q = quantized.get(key, None)
            
            original_size += orig.nbytes
            if q is not None:
                quantized_size += q.nbytes
            else:
                quantized_size += orig.nbytes
            
            error = np.abs(orig - deq)
            max_abs_error = max(max_abs_error, float(error.max()))
            total_abs_error += float(error.sum())
            total_elements += error.size
            
            total_params += orig.size
            if q is not None:
                total_zeros += int(np.sum(q == 0))
        
        mean_abs_error = total_abs_error / total_elements if total_elements > 0 else 0.0
        
        original_norm = sum(np.linalg.norm(v) for v in original.values())
        error_norm = sum(np.linalg.norm(original[k] - dequantized.get(k, original[k])) for k in original.keys())
        relative_error = error_norm / original_norm if original_norm > 0 else 0.0
        
        compression_ratio = original_size / quantized_size if quantized_size > 0 else 1.0
        sparsity_ratio = total_zeros / total_params if total_params > 0 else 0.0
        
        return QuantizationStats(
            original_size_bytes=original_size,
            quantized_size_bytes=quantized_size,
            compression_ratio=compression_ratio,
            max_abs_error=max_abs_error,
            mean_abs_error=mean_abs_error,
            relative_error=relative_error,
            num_parameters=total_params,
            num_zero_parameters=total_zeros,
            sparsity_ratio=sparsity_ratio
        )


class EdgeOptimizer:
    """
    边缘设备优化器
    
    整合多种优化技术：
    - 量化
    - 稀疏化
    - 知识蒸馏辅助
    - 延迟优化
    """
    
    def __init__(self, 
                 quantization_config: Optional[QuantizationConfig] = None,
                 enable_quantization: bool = True,
                 enable_sparsification: bool = True):
        """
        初始化边缘优化器
        
        Args:
            quantization_config: 量化配置
            enable_quantization: 是否启用量化
            enable_sparsification: 是否启用稀疏化
        """
        self._quantization_config = quantization_config or QuantizationConfig()
        self._enable_quantization = enable_quantization
        self._enable_sparsification = enable_sparsification
        
        self._model_optimizer = ModelOptimizer(self._quantization_config)
        
        self._optimization_stats: List[Dict] = []
        self._current_optimization: Optional[Dict] = None
    
    def optimize_for_inference(self, 
                                params: Dict[str, np.ndarray],
                                calibration_data: Optional[List[np.ndarray]] = None) -> Dict:
        """
        为推理优化模型
        
        Args:
            params: 原始模型参数
            calibration_data: 校准数据（可选，用于静态量化）
        
        Returns:
            优化信息字典，包含优化后的参数和元数据
        """
        start_time = time.time()
        
        working_params = {k: v.copy() for k, v in params.items()}
        
        if self._enable_sparsification:
            working_params = self._model_optimizer.sparsify(working_params)
        
        if self._enable_quantization:
            if calibration_data is not None:
                self._model_optimizer.calibrate(calibration_data)
            
            quantized_params, quant_info = self._model_optimizer.quantize_dynamic(working_params)
            
            dequantized = self._model_optimizer.dequantize(quantized_params, quant_info)
            
            stats = self._model_optimizer.compute_quantization_error(
                working_params, quantized_params, quant_info
            )
            
            optimization_time = (time.time() - start_time) * 1000
            
            result = {
                'optimized_params': quantized_params,
                'quantization_info': quant_info,
                'dequantized_params': dequantized,
                'stats': {
                    'compression_ratio': stats.compression_ratio,
                    'sparsity_ratio': stats.sparsity_ratio,
                    'relative_error': stats.relative_error,
                    'optimization_time_ms': optimization_time,
                    'original_size_bytes': stats.original_size_bytes,
                    'quantized_size_bytes': stats.quantized_size_bytes,
                }
            }
        else:
            optimization_time = (time.time() - start_time) * 1000
            
            result = {
                'optimized_params': working_params,
                'quantization_info': None,
                'dequantized_params': working_params,
                'stats': {
                    'compression_ratio': 1.0,
                    'sparsity_ratio': 0.0,
                    'relative_error': 0.0,
                    'optimization_time_ms': optimization_time,
                    'original_size_bytes': sum(v.nbytes for v in params.values()),
                    'quantized_size_bytes': sum(v.nbytes for v in params.values()),
                }
            }
        
        self._current_optimization = result
        self._optimization_stats.append(result['stats'])
        
        return result
    
    def get_optimized_params(self) -> Optional[Dict[str, np.ndarray]]:
        """获取优化后的参数"""
        if self._current_optimization:
            return self._current_optimization['optimized_params']
        return None
    
    def get_dequantized_params(self) -> Optional[Dict[str, np.ndarray]]:
        """获取反量化后的参数（用于推理）"""
        if self._current_optimization:
            return self._current_optimization['dequantized_params']
        return None
    
    def get_stats(self) -> Dict[str, Any]:
        """获取优化统计"""
        return {
            'enable_quantization': self._enable_quantization,
            'enable_sparsification': self._enable_sparsification,
            'num_optimizations': len(self._optimization_stats),
            'current_optimization': self._current_optimization['stats'] if self._current_optimization else None
        }
    
    def reset(self) -> None:
        """重置状态"""
        self._optimization_stats.clear()
        self._current_optimization = None
