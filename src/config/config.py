"""
系统配置管理
============

提供生产级别的配置管理，支持：
- 环境变量覆盖
- JSON序列化与嵌套解析
- 配置项校验（类型、范围、枚举）
- 线程安全单例
- 配置热更新
- 敏感信息加密
- 自动创建目录
- 日志与异常捕获
- 默认配置备份
"""

import os
import json
import time
import threading
import logging
import hashlib
import base64
from dataclasses import dataclass, field, asdict, is_dataclass
from typing import (
    Optional, List, Dict, Any, Tuple, 
    Type, TypeVar, Callable, Union, 
    Set, Generic
)
from pathlib import Path
from datetime import datetime
from abc import ABC, abstractmethod
from enum import Enum
import copy

try:
    from cryptography.fernet import Fernet
    CRYPTOGRAPHY_AVAILABLE = True
except ImportError:
    CRYPTOGRAPHY_AVAILABLE = False


T = TypeVar('T')

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """配置错误基类"""
    pass


class ConfigValidationError(ConfigError):
    """配置校验错误"""
    
    def __init__(self, field: str, value: Any, reason: str):
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"配置校验失败 [{field}]: {reason} (值: {value})")


class ConfigLoadError(ConfigError):
    """配置加载错误"""
    pass


class ConfigSaveError(ConfigError):
    """配置保存错误"""
    pass


class EncryptionError(ConfigError):
    """加密错误"""
    pass


class ValidationRule(ABC, Generic[T]):
    """校验规则基类"""
    
    @abstractmethod
    def validate(self, field_name: str, value: T) -> None:
        """
        校验值
        
        Args:
            field_name: 字段名
            value: 字段值
        
        Raises:
            ConfigValidationError: 校验失败
        """
        pass


class RangeRule(ValidationRule[Union[int, float]]):
    """范围校验规则"""
    
    def __init__(self, min_val: Optional[Union[int, float]] = None, 
                 max_val: Optional[Union[int, float]] = None):
        self.min_val = min_val
        self.max_val = max_val
    
    def validate(self, field_name: str, value: Union[int, float]) -> None:
        if self.min_val is not None and value < self.min_val:
            raise ConfigValidationError(field_name, value, f"必须大于等于 {self.min_val}")
        if self.max_val is not None and value > self.max_val:
            raise ConfigValidationError(field_name, value, f"必须小于等于 {self.max_val}")


class EnumRule(ValidationRule[str]):
    """枚举校验规则"""
    
    def __init__(self, valid_values: Set[str]):
        self.valid_values = valid_values
    
    def validate(self, field_name: str, value: str) -> None:
        if value not in self.valid_values:
            valid = ", ".join(repr(v) for v in self.valid_values)
            raise ConfigValidationError(field_name, value, f"必须是以下值之一: {valid}")


class TypeRule(ValidationRule[Any]):
    """类型校验规则"""
    
    def __init__(self, expected_type: Type[Any]):
        self.expected_type = expected_type
    
    def validate(self, field_name: str, value: Any) -> None:
        if not isinstance(value, self.expected_type):
            raise ConfigValidationError(
                field_name, value, 
                f"类型错误，期望 {self.expected_type.__name__}，实际 {type(value).__name__}"
            )


class NotEmptyRule(ValidationRule[str]):
    """非空校验规则"""
    
    def validate(self, field_name: str, value: str) -> None:
        if not value or not value.strip():
            raise ConfigValidationError(field_name, value, "不能为空字符串")


class PathRule(ValidationRule[str]):
    """路径校验规则"""
    
    def __init__(self, check_exists: bool = False, check_writable: bool = False):
        self.check_exists = check_exists
        self.check_writable = check_writable
    
    def validate(self, field_name: str, value: str) -> None:
        if not value:
            raise ConfigValidationError(field_name, value, "路径不能为空")
        
        path = Path(value)
        
        if self.check_exists and not path.exists():
            raise ConfigValidationError(field_name, value, f"路径不存在: {path}")
        
        if self.check_writable:
            parent = path.parent if path.suffix else path
            if not parent.exists():
                try:
                    parent.mkdir(parents=True, exist_ok=True)
                except Exception as e:
                    raise ConfigValidationError(field_name, value, f"无法创建目录: {e}")


SENSITIVE_FIELDS = {
    'api_key', 'secret', 'password', 'token', 
    'credential', 'private_key', 'auth'
}


def is_sensitive_field(field_name: str) -> bool:
    """
    判断字段是否为敏感字段
    
    Args:
        field_name: 字段名（小写）
    
    Returns:
        是否敏感
    """
    name_lower = field_name.lower()
    return any(sensitive in name_lower for sensitive in SENSITIVE_FIELDS)


def mask_sensitive(value: Any) -> Any:
    """
    掩码敏感值
    
    Args:
        value: 原始值
    
    Returns:
        掩码后的值
    """
    if value is None:
        return None
    
    if isinstance(value, str):
        if len(value) <= 4:
            return "****"
        return value[:2] + "****" + value[-2:]
    
    if isinstance(value, (int, float)):
        return "****"
    
    return "****"


class EncryptionManager:
    """
    加密管理器
    
    负责敏感信息的加密和解密，使用Fernet对称加密
    """
    
    ENV_KEY_NAME = "EDGEAI_CONFIG_KEY"
    
    def __init__(self, key: Optional[bytes] = None):
        """
        初始化加密管理器
        
        Args:
            key: 加密密钥（32字节，base64编码），如果为None则从环境变量读取
        """
        self._key = key or self._get_key_from_env()
        self._fernet: Optional[Any] = None
        
        if self._key and CRYPTOGRAPHY_AVAILABLE:
            try:
                self._fernet = Fernet(self._key)
            except Exception as e:
                logger.warning(f"初始化加密器失败: {e}")
    
    @classmethod
    def _get_key_from_env(cls) -> Optional[bytes]:
        """从环境变量获取密钥"""
        key_str = os.environ.get(cls.ENV_KEY_NAME)
        if key_str:
            try:
                return key_str.encode('utf-8')
            except Exception:
                pass
        return None
    
    @classmethod
    def generate_key(cls) -> bytes:
        """
        生成新的加密密钥
        
        Returns:
            Base64编码的密钥
        """
        if not CRYPTOGRAPHY_AVAILABLE:
            raise EncryptionError("需要安装 cryptography 库: pip install cryptography")
        return Fernet.generate_key()
    
    def is_available(self) -> bool:
        """检查加密是否可用"""
        return self._fernet is not None
    
    def encrypt(self, plaintext: str) -> str:
        """
        加密字符串
        
        Args:
            plaintext: 明文字符串
        
        Returns:
            加密后的字符串（Base64编码）
        
        Raises:
            EncryptionError: 加密失败
        """
        if not self.is_available():
            return plaintext
        
        try:
            encrypted = self._fernet.encrypt(plaintext.encode('utf-8'))
            return base64.b64encode(encrypted).decode('utf-8')
        except Exception as e:
            raise EncryptionError(f"加密失败: {e}")
    
    def decrypt(self, ciphertext: str) -> str:
        """
        解密字符串
        
        Args:
            ciphertext: 加密后的字符串
        
        Returns:
            明文字符串
        
        Raises:
            EncryptionError: 解密失败
        """
        if not self.is_available():
            return ciphertext
        
        try:
            encrypted = base64.b64decode(ciphertext.encode('utf-8'))
            decrypted = self._fernet.decrypt(encrypted)
            return decrypted.decode('utf-8')
        except Exception as e:
            raise EncryptionError(f"解密失败: {e}")
    
    def encrypt_if_needed(self, field_name: str, value: Any) -> Any:
        """
        如果是敏感字段则加密
        
        Args:
            field_name: 字段名
            value: 字段值
        
        Returns:
            加密后的值（如果是敏感字段）
        """
        if is_sensitive_field(field_name) and isinstance(value, str) and self.is_available():
            try:
                return self.encrypt(value)
            except Exception as e:
                logger.warning(f"加密敏感字段 {field_name} 失败: {e}")
        
        return value
    
    def decrypt_if_needed(self, field_name: str, value: Any) -> Any:
        """
        如果是敏感字段则解密
        
        Args:
            field_name: 字段名
            value: 字段值
        
        Returns:
            解密后的值（如果是敏感字段）
        """
        if is_sensitive_field(field_name) and isinstance(value, str) and self.is_available():
            try:
                return self.decrypt(value)
            except Exception:
                pass
        
        return value


@dataclass
class SensorConfig:
    """
    传感器配置
    
    Attributes:
        vibration_sensor_type: 振动传感器类型
        vibration_sample_rate: 振动采样率 (Hz)
        vibration_channels: 振动通道数
        temperature_sensor_type: 温度传感器类型
        temperature_sample_rate: 温度采样率 (Hz)
        temperature_channels: 温度通道数
        i2c_bus: I2C总线号
        gpio_pin: GPIO引脚号
    """
    
    vibration_sensor_type: str = "MPU6050"
    vibration_sample_rate: int = 1000
    vibration_channels: int = 3
    
    temperature_sensor_type: str = "DS18B20"
    temperature_sample_rate: int = 1
    temperature_channels: int = 1
    
    i2c_bus: int = 1
    gpio_pin: int = 4
    
    VALIDATION_RULES: Dict[str, List[ValidationRule]] = field(default_factory=lambda: {
        'vibration_sample_rate': [TypeRule(int), RangeRule(min_val=1, max_val=8000)],
        'vibration_channels': [TypeRule(int), RangeRule(min_val=1, max_val=10)],
        'temperature_sample_rate': [TypeRule(int), RangeRule(min_val=1, max_val=100)],
        'temperature_channels': [TypeRule(int), RangeRule(min_val=1, max_val=10)],
        'i2c_bus': [TypeRule(int), RangeRule(min_val=0, max_val=10)],
        'gpio_pin': [TypeRule(int), RangeRule(min_val=0, max_val=40)],
    })


@dataclass
class CameraConfig:
    """
    摄像头配置
    
    Attributes:
        camera_type: 摄像头类型
        resolution: 分辨率 (宽, 高)
        fps: 帧率
        rotation: 旋转角度
        brightness: 亮度 (0-100)
        contrast: 对比度 (0-100)
    """
    
    camera_type: str = "RaspberryPiCamera"
    resolution: Tuple[int, int] = (640, 480)
    fps: int = 30
    rotation: int = 0
    brightness: int = 50
    contrast: int = 50
    
    VALIDATION_RULES: Dict[str, List[ValidationRule]] = field(default_factory=lambda: {
        'fps': [TypeRule(int), RangeRule(min_val=1, max_val=120)],
        'rotation': [TypeRule(int), RangeRule(min_val=0, max_val=360)],
        'brightness': [TypeRule(int), RangeRule(min_val=0, max_val=100)],
        'contrast': [TypeRule(int), RangeRule(min_val=0, max_val=100)],
    })
    
    VALID_CAMERA_TYPES = {"RaspberryPiCamera", "USBCamera", "WebCamera", "MockCamera"}


@dataclass
class ModelConfig:
    """
    模型配置
    
    Attributes:
        mobilevit_version: MobileViT版本
        image_size: 图像尺寸
        patch_size: Patch大小
        num_classes: 类别数
        timeseries_embedding_dim: 时序嵌入维度
        timeseries_hidden_dim: 时序隐藏层维度
        timeseries_num_heads: 时序注意力头数
        timeseries_num_layers: 时序层数
        fusion_embedding_dim: 融合嵌入维度
        fusion_num_heads: 融合注意力头数
        fusion_dropout: 融合Dropout率
        anomaly_threshold: 异常阈值
        use_adaptive_threshold: 是否使用自适应阈值
        adaptive_window_size: 自适应窗口大小
        pretrained_model_path: 预训练模型路径
        checkpoint_dir: 检查点目录
    """
    
    mobilevit_version: str = "mobilevit_s"
    image_size: int = 224
    patch_size: int = 2
    num_classes: int = 2
    
    timeseries_embedding_dim: int = 128
    timeseries_hidden_dim: int = 256
    timeseries_num_heads: int = 4
    timeseries_num_layers: int = 2
    
    fusion_embedding_dim: int = 512
    fusion_num_heads: int = 8
    fusion_dropout: float = 0.1
    
    anomaly_threshold: float = 0.5
    use_adaptive_threshold: bool = True
    adaptive_window_size: int = 100
    
    pretrained_model_path: Optional[str] = None
    checkpoint_dir: str = "./checkpoints"
    
    VALIDATION_RULES: Dict[str, List[ValidationRule]] = field(default_factory=lambda: {
        'image_size': [TypeRule(int), RangeRule(min_val=32, max_val=1024)],
        'patch_size': [TypeRule(int), RangeRule(min_val=1, max_val=32)],
        'num_classes': [TypeRule(int), RangeRule(min_val=2, max_val=100)],
        'timeseries_embedding_dim': [TypeRule(int), RangeRule(min_val=16, max_val=1024)],
        'timeseries_hidden_dim': [TypeRule(int), RangeRule(min_val=32, max_val=2048)],
        'timeseries_num_heads': [TypeRule(int), RangeRule(min_val=1, max_val=32)],
        'timeseries_num_layers': [TypeRule(int), RangeRule(min_val=1, max_val=12)],
        'fusion_embedding_dim': [TypeRule(int), RangeRule(min_val=64, max_val=2048)],
        'fusion_num_heads': [TypeRule(int), RangeRule(min_val=1, max_val=32)],
        'fusion_dropout': [TypeRule(float), RangeRule(min_val=0.0, max_val=0.9)],
        'anomaly_threshold': [TypeRule(float), RangeRule(min_val=0.0, max_val=1.0)],
        'adaptive_window_size': [TypeRule(int), RangeRule(min_val=10, max_val=10000)],
    })
    
    VALID_MOBILEVIT_VERSIONS = {"mobilevit_xxs", "mobilevit_xs", "mobilevit_s"}


@dataclass
class DetectionConfig:
    """
    检测配置
    
    Attributes:
        real_time_enabled: 是否启用实时检测
        inference_batch_size: 推理批次大小
        inference_device: 推理设备
        threshold_adaptation_rate: 阈值自适应率
        threshold_min: 最小阈值
        threshold_max: 最大阈值
        detection_window_size: 检测窗口大小
        detection_step: 检测步长
        false_alarm_suppression: 是否启用误报抑制
        consecutive_anomalies_threshold: 连续异常阈值
        cooldown_period: 冷却期（秒）
    """
    
    real_time_enabled: bool = True
    inference_batch_size: int = 1
    inference_device: str = "cpu"
    
    threshold_adaptation_rate: float = 0.01
    threshold_min: float = 0.3
    threshold_max: float = 0.9
    
    detection_window_size: int = 64
    detection_step: int = 32
    
    false_alarm_suppression: bool = True
    consecutive_anomalies_threshold: int = 3
    cooldown_period: int = 10
    
    VALIDATION_RULES: Dict[str, List[ValidationRule]] = field(default_factory=lambda: {
        'inference_batch_size': [TypeRule(int), RangeRule(min_val=1, max_val=64)],
        'threshold_adaptation_rate': [TypeRule(float), RangeRule(min_val=0.0001, max_val=1.0)],
        'threshold_min': [TypeRule(float), RangeRule(min_val=0.0, max_val=1.0)],
        'threshold_max': [TypeRule(float), RangeRule(min_val=0.0, max_val=1.0)],
        'detection_window_size': [TypeRule(int), RangeRule(min_val=1, max_val=10000)],
        'detection_step': [TypeRule(int), RangeRule(min_val=1, max_val=10000)],
        'consecutive_anomalies_threshold': [TypeRule(int), RangeRule(min_val=1, max_val=100)],
        'cooldown_period': [TypeRule(int), RangeRule(min_val=0, max_val=3600)],
    })
    
    VALID_DEVICES = {"cpu", "cuda", "mps"}


@dataclass
class FederatedConfig:
    """
    联邦学习配置
    
    Attributes:
        federated_enabled: 是否启用联邦学习
        client_id: 客户端ID
        server_url: 服务器URL
        server_api_key: 服务器API密钥（敏感）
        local_epochs: 本地训练轮数
        local_batch_size: 本地批次大小
        learning_rate: 学习率
        communication_rounds: 通信轮数
        communication_interval: 通信间隔（秒）
        model_update_threshold: 模型更新阈值
        differential_privacy: 是否启用差分隐私
        dp_epsilon: 差分隐私ε
        dp_delta: 差分隐私δ
        min_samples_for_update: 更新所需最小样本数
        data_quality_threshold: 数据质量阈值
    """
    
    federated_enabled: bool = True
    client_id: str = "edge_device_001"
    server_url: str = "http://localhost:5000"
    server_api_key: Optional[str] = None
    
    local_epochs: int = 5
    local_batch_size: int = 8
    learning_rate: float = 0.001
    
    communication_rounds: int = 10
    communication_interval: int = 3600
    model_update_threshold: float = 0.01
    
    differential_privacy: bool = True
    dp_epsilon: float = 1.0
    dp_delta: float = 1e-5
    
    min_samples_for_update: int = 100
    data_quality_threshold: float = 0.7
    
    VALIDATION_RULES: Dict[str, List[ValidationRule]] = field(default_factory=lambda: {
        'local_epochs': [TypeRule(int), RangeRule(min_val=1, max_val=100)],
        'local_batch_size': [TypeRule(int), RangeRule(min_val=1, max_val=256)],
        'learning_rate': [TypeRule(float), RangeRule(min_val=1e-8, max_val=1.0)],
        'communication_rounds': [TypeRule(int), RangeRule(min_val=1, max_val=10000)],
        'communication_interval': [TypeRule(int), RangeRule(min_val=60, max_val=86400)],
        'model_update_threshold': [TypeRule(float), RangeRule(min_val=0.0, max_val=1.0)],
        'dp_epsilon': [TypeRule(float), RangeRule(min_val=0.01, max_val=100.0)],
        'dp_delta': [TypeRule(float), RangeRule(min_val=1e-10, max_val=1.0)],
        'min_samples_for_update': [TypeRule(int), RangeRule(min_val=10, max_val=100000)],
        'data_quality_threshold': [TypeRule(float), RangeRule(min_val=0.0, max_val=1.0)],
    })


@dataclass
class EdgeConfig:
    """
    边缘设备配置
    
    Attributes:
        raspberry_pi_model: 树莓派型号
        cpu_cores: CPU核心数
        memory_limit_mb: 内存限制（MB）
        use_quantization: 是否使用量化
        quantization_bits: 量化位数
        use_pruning: 是否使用剪枝
        pruning_ratio: 剪枝比例
        performance_monitoring: 是否启用性能监控
        cpu_threshold: CPU使用率阈值（%）
        memory_threshold: 内存使用率阈值（%）
        power_saving_mode: 是否启用省电模式
        inference_fps_limit: 推理FPS限制
    """
    
    raspberry_pi_model: str = "4B"
    cpu_cores: int = 4
    memory_limit_mb: int = 1024
    
    use_quantization: bool = True
    quantization_bits: int = 8
    use_pruning: bool = False
    pruning_ratio: float = 0.3
    
    performance_monitoring: bool = True
    cpu_threshold: float = 80.0
    memory_threshold: float = 85.0
    
    power_saving_mode: bool = False
    inference_fps_limit: int = 15
    
    VALIDATION_RULES: Dict[str, List[ValidationRule]] = field(default_factory=lambda: {
        'cpu_cores': [TypeRule(int), RangeRule(min_val=1, max_val=16)],
        'memory_limit_mb': [TypeRule(int), RangeRule(min_val=256, max_val=16384)],
        'quantization_bits': [TypeRule(int), RangeRule(min_val=4, max_val=32)],
        'pruning_ratio': [TypeRule(float), RangeRule(min_val=0.0, max_val=0.9)],
        'cpu_threshold': [TypeRule(float), RangeRule(min_val=10.0, max_val=100.0)],
        'memory_threshold': [TypeRule(float), RangeRule(min_val=10.0, max_val=100.0)],
        'inference_fps_limit': [TypeRule(int), RangeRule(min_val=1, max_val=120)],
    })
    
    VALID_PI_MODELS = {"Zero", "Zero W", "1A", "1B", "2B", "3A", "3B", "3B+", "4B", "5", "Unknown"}


@dataclass
class AlarmConfig:
    """
    告警配置
    
    Attributes:
        alarm_types: 告警类型列表
        webhook_url: Webhook URL
        webhook_headers: Webhook请求头
        webhook_secret: Webhook密钥（敏感）
        log_level: 日志级别
        log_file: 日志文件路径
        max_log_size_mb: 最大日志大小（MB）
        max_log_files: 最大日志文件数
        notification_enabled: 是否启用通知
        notification_threshold: 通知阈值
        severity_levels: 严重级别映射
    """
    
    alarm_types: List[str] = field(default_factory=lambda: ["log", "console", "webhook"])
    
    webhook_url: Optional[str] = None
    webhook_headers: Dict[str, str] = field(default_factory=dict)
    webhook_secret: Optional[str] = None
    
    log_level: str = "INFO"
    log_file: str = "./logs/anomaly_detection.log"
    max_log_size_mb: int = 10
    max_log_files: int = 5
    
    notification_enabled: bool = True
    notification_threshold: float = 0.7
    
    severity_levels: Dict[str, float] = field(
        default_factory=lambda: {
            "low": 0.5,
            "medium": 0.7,
            "high": 0.9,
            "critical": 0.95
        }
    )
    
    VALIDATION_RULES: Dict[str, List[ValidationRule]] = field(default_factory=lambda: {
        'log_level': [TypeRule(str), EnumRule({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})],
        'max_log_size_mb': [TypeRule(int), RangeRule(min_val=1, max_val=1000)],
        'max_log_files': [TypeRule(int), RangeRule(min_val=1, max_val=100)],
        'notification_threshold': [TypeRule(float), RangeRule(min_val=0.0, max_val=1.0)],
    })


@dataclass
class SystemConfig:
    """
    完整的系统配置
    
    Attributes:
        system_name: 系统名称
        system_version: 系统版本
        environment: 运行环境
        sensor: 传感器配置
        camera: 摄像头配置
        model: 模型配置
        detection: 检测配置
        federated: 联邦学习配置
        edge: 边缘设备配置
        alarm: 告警配置
        data_dir: 数据目录
        model_dir: 模型目录
        log_dir: 日志目录
        modalities: 启用的模态列表
        fusion_strategy: 融合策略
        config_version: 配置版本号
        created_at: 创建时间
        updated_at: 更新时间
    """
    
    system_name: str = "EdgeAI Anomaly Detection System"
    system_version: str = "1.0.0"
    environment: str = "production"
    
    sensor: SensorConfig = field(default_factory=SensorConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    edge: EdgeConfig = field(default_factory=EdgeConfig)
    alarm: AlarmConfig = field(default_factory=AlarmConfig)
    
    data_dir: str = "./data"
    model_dir: str = "./models"
    log_dir: str = "./logs"
    
    modalities: List[str] = field(default_factory=lambda: ["vibration", "temperature", "video"])
    fusion_strategy: str = "attention"
    
    config_version: int = 1
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    VALIDATION_RULES: Dict[str, List[ValidationRule]] = field(default_factory=lambda: {
        'environment': [TypeRule(str), EnumRule({"development", "testing", "staging", "production"})],
        'fusion_strategy': [TypeRule(str), EnumRule({"early", "late", "attention", "hybrid"})],
        'config_version': [TypeRule(int), RangeRule(min_val=1, max_val=100000)],
    })
    
    NESTED_CONFIG_CLASSES: Dict[str, Type[Any]] = field(default_factory=lambda: {
        'sensor': SensorConfig,
        'camera': CameraConfig,
        'model': ModelConfig,
        'detection': DetectionConfig,
        'federated': FederatedConfig,
        'edge': EdgeConfig,
        'alarm': AlarmConfig,
    })
    
    DIRECTORY_FIELDS: List[str] = field(default_factory=lambda: [
        'data_dir', 'model_dir', 'log_dir'
    ])
    
    def validate(self) -> None:
        """
        校验整个配置
        
        Raises:
            ConfigValidationError: 校验失败
        """
        logger.debug("开始校验配置...")
        
        for field_name, rules in self.VALIDATION_RULES.items():
            if not hasattr(self, field_name):
                continue
            
            value = getattr(self, field_name)
            
            for rule in rules:
                rule.validate(field_name, value)
        
        self._validate_enums()
        
        for attr_name, config_class in self.NESTED_CONFIG_CLASSES.items():
            nested_config = getattr(self, attr_name)
            
            if hasattr(nested_config, 'VALIDATION_RULES'):
                for field_name, rules in nested_config.VALIDATION_RULES.items():
                    if not hasattr(nested_config, field_name):
                        continue
                    
                    value = getattr(nested_config, field_name)
                    full_field_name = f"{attr_name}.{field_name}"
                    
                    for rule in rules:
                        rule.validate(full_field_name, value)
        
        self._validate_threshold_order()
        
        logger.debug("配置校验通过")
    
    def _validate_enums(self) -> None:
        """校验枚举类型字段"""
        if self.camera.camera_type not in CameraConfig.VALID_CAMERA_TYPES:
            valid = ", ".join(CameraConfig.VALID_CAMERA_TYPES)
            raise ConfigValidationError(
                'camera.camera_type', self.camera.camera_type,
                f"必须是以下值之一: {valid}"
            )
        
        if self.model.mobilevit_version not in ModelConfig.VALID_MOBILEVIT_VERSIONS:
            valid = ", ".join(ModelConfig.VALID_MOBILEVIT_VERSIONS)
            raise ConfigValidationError(
                'model.mobilevit_version', self.model.mobilevit_version,
                f"必须是以下值之一: {valid}"
            )
        
        if self.detection.inference_device not in DetectionConfig.VALID_DEVICES:
            valid = ", ".join(DetectionConfig.VALID_DEVICES)
            raise ConfigValidationError(
                'detection.inference_device', self.detection.inference_device,
                f"必须是以下值之一: {valid}"
            )
        
        if self.edge.raspberry_pi_model not in EdgeConfig.VALID_PI_MODELS:
            valid = ", ".join(EdgeConfig.VALID_PI_MODELS)
            raise ConfigValidationError(
                'edge.raspberry_pi_model', self.edge.raspberry_pi_model,
                f"必须是以下值之一: {valid}"
            )
    
    def _validate_threshold_order(self) -> None:
        """校验阈值顺序"""
        if self.detection.threshold_min >= self.detection.threshold_max:
            raise ConfigValidationError(
                'detection.threshold_min', self.detection.threshold_min,
                f"必须小于 threshold_max ({self.detection.threshold_max})"
            )
    
    def create_directories(self) -> List[str]:
        """
        创建所有需要的目录
        
        Returns:
            创建的目录列表
        """
        created = []
        
        directories = [
            getattr(self, field) 
            for field in self.DIRECTORY_FIELDS
            if hasattr(self, field)
        ]
        
        directories.extend([
            self.model.checkpoint_dir,
            os.path.dirname(self.alarm.log_file) if self.alarm.log_file else None,
        ])
        
        for directory in directories:
            if directory is None:
                continue
            
            try:
                path = Path(directory)
                if not path.exists():
                    path.mkdir(parents=True, exist_ok=True)
                    created.append(str(path))
                    logger.info(f"创建目录: {path}")
            except Exception as e:
                logger.warning(f"创建目录失败 {directory}: {e}")
        
        return created
    
    def to_dict(self, mask_sensitive: bool = False) -> Dict[str, Any]:
        """
        转换为字典
        
        Args:
            mask_sensitive: 是否掩码敏感字段
        
        Returns:
            配置字典
        """
        def convert_value(obj: Any, field_name: str = "") -> Any:
            if is_dataclass(obj):
                result = {}
                for f in obj.__dataclass_fields__.keys():
                    value = getattr(obj, f)
                    full_name = f"{field_name}.{f}" if field_name else f
                    
                    if mask_sensitive and is_sensitive_field(f):
                        result[f] = mask_sensitive(value)
                    else:
                        result[f] = convert_value(value, full_name)
                return result
            
            elif isinstance(obj, tuple):
                return list(obj)
            
            elif isinstance(obj, list):
                return [convert_value(item, field_name) for item in obj]
            
            elif isinstance(obj, dict):
                return {k: convert_value(v, f"{field_name}.{k}") for k, v in obj.items()}
            
            elif isinstance(obj, Enum):
                return obj.value
            
            return obj
        
        return convert_value(self)
    
    def to_json(self, 
                 file_path: str, 
                 encrypt_sensitive: bool = True,
                 indent: int = 2) -> None:
        """
        保存为JSON文件
        
        Args:
            file_path: 文件路径
            encrypt_sensitive: 是否加密敏感字段
            indent: 缩进空格数
        
        Raises:
            ConfigSaveError: 保存失败
        """
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            config_dict = self.to_dict(mask_sensitive=False)
            
            if encrypt_sensitive:
                enc_manager = EncryptionManager()
                if enc_manager.is_available():
                    def encrypt_dict(d: Dict, parent: str = "") -> Dict:
                        result = {}
                        for k, v in d.items():
                            full_key = f"{parent}.{k}" if parent else k
                            
                            if isinstance(v, dict):
                                result[k] = encrypt_dict(v, full_key)
                            elif isinstance(v, list):
                                result[k] = [
                                    encrypt_dict(item, full_key) if isinstance(item, dict) else item
                                    for item in v
                                ]
                            elif is_sensitive_field(k) and isinstance(v, str):
                                result[k] = enc_manager.encrypt_if_needed(k, v)
                            else:
                                result[k] = v
                        return result
                    
                    config_dict = encrypt_dict(config_dict)
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=indent, ensure_ascii=False, default=str)
            
            logger.info(f"配置已保存到: {file_path}")
            
        except Exception as e:
            raise ConfigSaveError(f"保存配置失败: {e}") from e
    
    @classmethod
    def from_dict(cls, 
                  config_dict: Dict[str, Any], 
                  decrypt_sensitive: bool = True) -> 'SystemConfig':
        """
        从字典创建配置实例
        
        Args:
            config_dict: 配置字典
            decrypt_sensitive: 是否解密敏感字段
        
        Returns:
            SystemConfig实例
        
        Raises:
            ConfigLoadError: 加载失败
        """
        try:
            if decrypt_sensitive:
                enc_manager = EncryptionManager()
                if enc_manager.is_available():
                    def decrypt_dict(d: Dict, parent: str = "") -> Dict:
                        result = {}
                        for k, v in d.items():
                            full_key = f"{parent}.{k}" if parent else k
                            
                            if isinstance(v, dict):
                                result[k] = decrypt_dict(v, full_key)
                            elif isinstance(v, list):
                                result[k] = [
                                    decrypt_dict(item, full_key) if isinstance(item, dict) else item
                                    for item in v
                                ]
                            elif is_sensitive_field(k) and isinstance(v, str):
                                try:
                                    result[k] = enc_manager.decrypt(v)
                                except Exception:
                                    result[k] = v
                            else:
                                result[k] = v
                        return result
                    
                    config_dict = decrypt_dict(config_dict.copy())
            
            def create_nested_config(data: Dict[str, Any], config_class: Type[T]) -> T:
                """创建嵌套配置"""
                if not isinstance(data, dict):
                    raise ConfigLoadError(f"期望字典类型，实际: {type(data)}")
                
                processed = {}
                for key, value in data.items():
                    if key == 'resolution' and isinstance(value, list):
                        processed[key] = tuple(value)
                    elif key == 'VALIDATION_RULES':
                        continue
                    elif key == 'NESTED_CONFIG_CLASSES':
                        continue
                    elif key == 'DIRECTORY_FIELDS':
                        continue
                    else:
                        processed[key] = value
                
                return config_class(**processed)
            
            instance_kwargs = {}
            
            for key, value in config_dict.items():
                if key in cls.NESTED_CONFIG_CLASSES.__dict__.get('default_factory', lambda: {})():
                    if isinstance(value, dict):
                        config_class = cls.NESTED_CONFIG_CLASSES.__dict__.get('default_factory', lambda: {})()[key]
                        instance_kwargs[key] = create_nested_config(value, config_class)
                    else:
                        instance_kwargs[key] = value
                elif key == 'resolution' and isinstance(value, list):
                    instance_kwargs[key] = tuple(value)
                else:
                    instance_kwargs[key] = value
            
            if 'alarm' not in instance_kwargs:
                instance_kwargs['alarm'] = AlarmConfig()
            
            instance = cls(**instance_kwargs)
            
            return instance
            
        except ConfigValidationError:
            raise
        except Exception as e:
            raise ConfigLoadError(f"从字典创建配置失败: {e}") from e
    
    @classmethod
    def from_json(cls, 
                  file_path: str,
                  decrypt_sensitive: bool = True,
                  validate: bool = True) -> 'SystemConfig':
        """
        从JSON文件加载配置
        
        Args:
            file_path: 文件路径
            decrypt_sensitive: 是否解密敏感字段
            validate: 是否校验配置
        
        Returns:
            SystemConfig实例
        
        Raises:
            ConfigLoadError: 加载失败
        """
        try:
            if not os.path.exists(file_path):
                raise ConfigLoadError(f"配置文件不存在: {file_path}")
            
            with open(file_path, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
            
            logger.info(f"从文件加载配置: {file_path}")
            
            config = cls.from_dict(config_dict, decrypt_sensitive=decrypt_sensitive)
            
            if validate:
                config.validate()
            
            return config
            
        except json.JSONDecodeError as e:
            raise ConfigLoadError(f"配置文件JSON格式错误: {e}") from e
        except Exception as e:
            if isinstance(e, ConfigError):
                raise
            raise ConfigLoadError(f"加载配置失败: {e}") from e
    
    def clone(self) -> 'SystemConfig':
        """
        创建配置的深拷贝
        
        Returns:
            配置副本
        """
        return copy.deepcopy(self)
    
    def apply_env_overrides(self, prefix: str = "EDGEAI_") -> int:
        """
        应用环境变量覆盖
        
        环境变量命名规则: EDGEAI_<大写字段名>
        嵌套字段: EDGEAI_<父类>_<字段名>
        
        示例:
            EDGEAI_ENVIRONMENT=development
            EDGEAI_MODEL_ANOMALY_THRESHOLD=0.6
            EDGEAI_FEDERATED_SERVER_URL=http://new-server:5000
        
        Args:
            prefix: 环境变量前缀
        
        Returns:
            应用的覆盖数量
        """
        count = 0
        
        for key, value in os.environ.items():
            if not key.startswith(prefix):
                continue
            
            config_key = key[len(prefix):].lower()
            
            try:
                applied = self._apply_single_env_override(config_key, value)
                if applied:
                    count += 1
                    logger.info(f"环境变量覆盖: {key} = {mask_sensitive(value) if is_sensitive_field(config_key) else value}")
            except Exception as e:
                logger.warning(f"应用环境变量 {key} 失败: {e}")
        
        if count > 0:
            logger.info(f"共应用 {count} 个环境变量覆盖")
        
        return count
    
    def _apply_single_env_override(self, key: str, value: str) -> bool:
        """
        应用单个环境变量覆盖
        
        Args:
            key: 配置键（小写，可能包含下划线表示嵌套）
            value: 字符串值
        
        Returns:
            是否成功应用
        """
        parts = key.split('_', 1)
        
        if len(parts) == 1:
            return self._set_field_value(self, key, value)
        
        first_part, rest = parts
        
        nested_classes = self.NESTED_CONFIG_CLASSES.__dict__.get('default_factory', lambda: {})()
        
        if first_part in nested_classes:
            nested_config = getattr(self, first_part)
            return self._set_field_value(nested_config, rest, value)
        
        return self._set_field_value(self, key, value)
    
    @staticmethod
    def _set_field_value(obj: Any, field_name: str, value: str) -> bool:
        """
        设置字段值，自动类型转换
        
        Args:
            obj: 对象
            field_name: 字段名（可能包含下划线）
            value: 字符串值
        
        Returns:
            是否成功设置
        """
        snake_name = field_name
        
        if not hasattr(obj, snake_name):
            parts = field_name.split('_')
            for i in range(1, len(parts)):
                candidate = '_'.join(parts[:i]) + '_' + '_'.join(parts[i:])
                if hasattr(obj, candidate):
                    snake_name = candidate
                    break
            else:
                return False
        
        current_value = getattr(obj, snake_name)
        current_type = type(current_value)
        
        try:
            if current_type == bool:
                parsed_value = value.lower() in ('true', '1', 'yes', 'on')
            elif current_type == int:
                parsed_value = int(value)
            elif current_type == float:
                parsed_value = float(value)
            elif current_type == list:
                parsed_value = [v.strip() for v in value.split(',')]
            elif current_type == tuple:
                parsed_value = tuple(int(v.strip()) if v.strip().isdigit() else v.strip() 
                                     for v in value.split(','))
            elif current_type == dict:
                try:
                    parsed_value = json.loads(value)
                except json.JSONDecodeError:
                    parsed_value = value
            else:
                parsed_value = value
            
            setattr(obj, snake_name, parsed_value)
            return True
            
        except Exception as e:
            logger.debug(f"类型转换失败 {field_name}: {e}")
            return False
    
    def update_timestamp(self) -> None:
        """更新时间戳"""
        self.updated_at = datetime.now().isoformat()


class ConfigHotReloader:
    """
    配置热更新器
    
    监控配置文件变化，支持热更新
    """
    
    def __init__(self, 
                 config_path: str,
                 check_interval: float = 5.0,
                 auto_reload: bool = True):
        """
        初始化热更新器
        
        Args:
            config_path: 配置文件路径
            check_interval: 检查间隔（秒）
            auto_reload: 是否自动重载
        """
        self._config_path = config_path
        self._check_interval = check_interval
        self._auto_reload = auto_reload
        
        self._last_mtime: Optional[float] = None
        self._last_hash: Optional[str] = None
        
        self._callbacks: List[Callable[[SystemConfig], None]] = []
        self._error_callbacks: List[Callable[[Exception], None]] = []
        
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
    
    def _compute_file_hash(self) -> Optional[str]:
        """计算文件哈希"""
        try:
            with open(self._config_path, 'rb') as f:
                content = f.read()
                return hashlib.md5(content).hexdigest()
        except Exception:
            return None
    
    def _get_file_mtime(self) -> Optional[float]:
        """获取文件修改时间"""
        try:
            return os.path.getmtime(self._config_path)
        except Exception:
            return None
    
    def has_changed(self) -> bool:
        """
        检查配置文件是否已更改
        
        Returns:
            是否已更改
        """
        current_mtime = self._get_file_mtime()
        current_hash = self._compute_file_hash()
        
        if self._last_mtime is None:
            self._last_mtime = current_mtime
            self._last_hash = current_hash
            return False
        
        if current_mtime != self._last_mtime:
            if current_hash != self._last_hash:
                self._last_mtime = current_mtime
                self._last_hash = current_hash
                return True
        
        return False
    
    def reload(self) -> Optional[SystemConfig]:
        """
        重载配置
        
        Returns:
            新的配置实例，如果失败返回None
        """
        try:
            logger.info(f"重载配置文件: {self._config_path}")
            
            new_config = SystemConfig.from_json(self._config_path, validate=True)
            new_config.update_timestamp()
            
            for callback in self._callbacks:
                try:
                    callback(new_config)
                except Exception as e:
                    logger.warning(f"配置更新回调执行失败: {e}")
            
            self._last_mtime = self._get_file_mtime()
            self._last_hash = self._compute_file_hash()
            
            return new_config
            
        except Exception as e:
            logger.error(f"重载配置失败: {e}")
            
            for callback in self._error_callbacks:
                try:
                    callback(e)
                except Exception:
                    pass
            
            return None
    
    def register_callback(self, callback: Callable[[SystemConfig], None]) -> None:
        """
        注册配置更新回调
        
        Args:
            callback: 回调函数，接收新配置作为参数
        """
        with self._lock:
            self._callbacks.append(callback)
    
    def register_error_callback(self, callback: Callable[[Exception], None]) -> None:
        """
        注册错误回调
        
        Args:
            callback: 错误回调
        """
        with self._lock:
            self._error_callbacks.append(callback)
    
    def start(self) -> None:
        """启动后台监控"""
        if self._running:
            return
        
        self._last_mtime = self._get_file_mtime()
        self._last_hash = self._compute_file_hash()
        
        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        
        logger.info(f"配置热更新监控已启动: {self._config_path}")
    
    def stop(self) -> None:
        """停止监控"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        
        logger.info("配置热更新监控已停止")
    
    def _monitor_loop(self) -> None:
        """监控循环"""
        while self._running:
            try:
                if self.has_changed() and self._auto_reload:
                    self.reload()
            except Exception as e:
                logger.warning(f"配置监控出错: {e}")
            
            time.sleep(self._check_interval)


class ConfigManager:
    """
    配置管理器（线程安全单例）
    
    整合所有配置功能：
    - 环境变量覆盖
    - 配置校验
    - 热更新
    - 敏感信息加密
    - 目录创建
    """
    
    _instance: Optional['ConfigManager'] = None
    _lock = threading.RLock()
    
    def __new__(cls, *args, **kwargs) -> 'ConfigManager':
        """单例模式"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, 
                 config_path: Optional[str] = None,
                 auto_create_dirs: bool = True,
                 enable_hot_reload: bool = False,
                 hot_reload_interval: float = 5.0):
        """
        初始化配置管理器
        
        Args:
            config_path: 配置文件路径
            auto_create_dirs: 是否自动创建目录
            enable_hot_reload: 是否启用热更新
            hot_reload_interval: 热更新检查间隔
        """
        if hasattr(self, '_initialized') and self._initialized:
            return
        
        with self._lock:
            if hasattr(self, '_initialized') and self._initialized:
                return
            
            self._config_path: Optional[str] = config_path
            self._auto_create_dirs = auto_create_dirs
            self._enable_hot_reload = enable_hot_reload
            
            self._config: Optional[SystemConfig] = None
            self._default_config: Optional[SystemConfig] = None
            self._backup_config: Optional[SystemConfig] = None
            
            self._hot_reloader: Optional[ConfigHotReloader] = None
            self._hot_reload_interval = hot_reload_interval
            
            self._update_callbacks: List[Callable[[SystemConfig], None]] = []
            self._lock = threading.RLock()
            
            self._initialized = True
            
            logger.info("配置管理器初始化")
    
    @classmethod
    def reset_instance(cls) -> None:
        """重置单例（用于测试）"""
        with cls._lock:
            if cls._instance:
                if cls._instance._hot_reloader:
                    cls._instance._hot_reloader.stop()
            cls._instance = None
    
    def _ensure_loaded(self) -> SystemConfig:
        """确保配置已加载"""
        if self._config is None:
            with self._lock:
                if self._config is None:
                    self.load()
        return self._config
    
    def load(self, 
             config_path: Optional[str] = None,
             apply_env: bool = True,
             validate: bool = True) -> SystemConfig:
        """
        加载配置
        
        Args:
            config_path: 配置文件路径，如果为None则使用默认值
            apply_env: 是否应用环境变量覆盖
            validate: 是否校验配置
        
        Returns:
            系统配置实例
        """
        with self._lock:
            path = config_path or self._config_path
            
            if path and os.path.exists(path):
                logger.info(f"从文件加载配置: {path}")
                config = SystemConfig.from_json(path, validate=False)
                self._config_path = path
            else:
                logger.info("使用默认配置")
                config = SystemConfig()
            
            self._default_config = config.clone()
            self._backup_config = config.clone()
            
            if apply_env:
                count = config.apply_env_overrides()
                if count > 0:
                    logger.info(f"应用了 {count} 个环境变量覆盖")
            
            if validate:
                config.validate()
            
            if self._auto_create_dirs:
                created = config.create_directories()
                if created:
                    logger.info(f"创建了 {len(created)} 个目录")
            
            config.update_timestamp()
            self._config = config
            
            if self._enable_hot_reload and self._config_path:
                self._setup_hot_reload()
            
            return config
    
    def _setup_hot_reload(self) -> None:
        """设置热更新"""
        if self._hot_reloader:
            self._hot_reloader.stop()
        
        self._hot_reloader = ConfigHotReloader(
            config_path=self._config_path,
            check_interval=self._hot_reload_interval,
            auto_reload=True
        )
        
        def on_config_update(new_config: SystemConfig) -> None:
            with self._lock:
                if self._auto_create_dirs:
                    new_config.create_directories()
                
                self._config = new_config
                
                for callback in self._update_callbacks:
                    try:
                        callback(new_config)
                    except Exception as e:
                        logger.warning(f"配置更新回调执行失败: {e}")
                
                logger.info("配置已热更新")
        
        self._hot_reloader.register_callback(on_config_update)
        self._hot_reloader.start()
    
    def get(self) -> SystemConfig:
        """
        获取当前配置
        
        Returns:
            系统配置实例
        """
        return self._ensure_loaded()
    
    def get_copy(self) -> SystemConfig:
        """
        获取配置的副本
        
        Returns:
            配置副本
        """
        with self._lock:
            return self._ensure_loaded().clone()
    
    def update(self, 
               updates: Dict[str, Any],
               validate: bool = True,
               save: bool = False) -> SystemConfig:
        """
        批量更新配置
        
        Args:
            updates: 更新字典，支持嵌套键如 'model.anomaly_threshold'
            validate: 是否校验
            save: 是否保存到文件
        
        Returns:
            更新后的配置
        """
        with self._lock:
            config = self._ensure_loaded().clone()
            
            for key, value in updates.items():
                parts = key.split('.')
                
                if len(parts) == 1:
                    if hasattr(config, key):
                        setattr(config, key, value)
                else:
                    first = parts[0]
                    rest = '.'.join(parts[1:])
                    
                    if hasattr(config, first):
                        nested = getattr(config, first)
                        SystemConfig._set_field_value(nested, rest.replace('.', '_'), str(value))
            
            if validate:
                config.validate()
            
            config.update_timestamp()
            self._config = config
            
            if save and self._config_path:
                self.save(self._config_path)
            
            for callback in self._update_callbacks:
                try:
                    callback(config)
                except Exception as e:
                    logger.warning(f"配置更新回调执行失败: {e}")
            
            return config
    
    def save(self, file_path: Optional[str] = None, 
             encrypt_sensitive: bool = True) -> None:
        """
        保存配置
        
        Args:
            file_path: 文件路径，如果为None则使用加载时的路径
            encrypt_sensitive: 是否加密敏感字段
        
        Raises:
            ConfigSaveError: 保存失败
        """
        with self._lock:
            config = self._ensure_loaded()
            path = file_path or self._config_path
            
            if not path:
                raise ConfigSaveError("没有指定保存路径")
            
            config.to_json(path, encrypt_sensitive=encrypt_sensitive)
            
            if path == self._config_path:
                self._backup_config = config.clone()
    
    def restore_default(self, validate: bool = True) -> SystemConfig:
        """
        恢复默认配置
        
        Args:
            validate: 是否校验
        
        Returns:
            默认配置
        """
        with self._lock:
            if self._default_config is None:
                self._default_config = SystemConfig()
            
            config = self._default_config.clone()
            
            if validate:
                config.validate()
            
            config.update_timestamp()
            self._config = config
            
            logger.info("已恢复默认配置")
            return config
    
    def restore_backup(self, validate: bool = True) -> Optional[SystemConfig]:
        """
        恢复备份配置
        
        Args:
            validate: 是否校验
        
        Returns:
            备份配置，如果没有备份则返回None
        """
        with self._lock:
            if self._backup_config is None:
                logger.warning("没有可用的备份配置")
                return None
            
            config = self._backup_config.clone()
            
            if validate:
                config.validate()
            
            config.update_timestamp()
            self._config = config
            
            logger.info("已恢复备份配置")
            return config
    
    def register_update_callback(self, callback: Callable[[SystemConfig], None]) -> None:
        """
        注册配置更新回调
        
        Args:
            callback: 回调函数
        """
        with self._lock:
            self._update_callbacks.append(callback)
    
    def hot_reload_now(self) -> Optional[SystemConfig]:
        """
        立即执行热更新
        
        Returns:
            新配置，如果失败返回None
        """
        with self._lock:
            if self._hot_reloader:
                return self._hot_reloader.reload()
            elif self._config_path:
                return self.load(self._config_path)
            return None
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取配置管理器状态
        
        Returns:
            状态字典
        """
        with self._lock:
            return {
                'config_loaded': self._config is not None,
                'config_path': self._config_path,
                'auto_create_dirs': self._auto_create_dirs,
                'hot_reload_enabled': self._hot_reloader is not None and self._hot_reloader._running,
                'hot_reload_interval': self._hot_reload_interval,
                'has_default_backup': self._default_config is not None,
                'has_save_backup': self._backup_config is not None,
                'update_callbacks': len(self._update_callbacks),
                'config_version': self._config.config_version if self._config else None,
                'updated_at': self._config.updated_at if self._config else None,
            }
    
    def shutdown(self) -> None:
        """关闭配置管理器"""
        with self._lock:
            if self._hot_reloader:
                self._hot_reloader.stop()
                self._hot_reloader = None
            
            logger.info("配置管理器已关闭")


def get_config_manager() -> ConfigManager:
    """
    获取全局配置管理器实例
    
    Returns:
        ConfigManager单例
    """
    return ConfigManager()


def get_config() -> SystemConfig:
    """
    便捷函数：获取当前配置
    
    Returns:
        系统配置实例
    """
    return get_config_manager().get()


def load_config(config_path: str, 
                apply_env: bool = True,
                enable_hot_reload: bool = False,
                hot_reload_interval: float = 5.0) -> SystemConfig:
    """
    便捷函数：加载配置
    
    Args:
        config_path: 配置文件路径
        apply_env: 是否应用环境变量
        enable_hot_reload: 是否启用热更新
        hot_reload_interval: 热更新间隔
    
    Returns:
        系统配置实例
    """
    ConfigManager.reset_instance()
    
    manager = ConfigManager(
        config_path=config_path,
        auto_create_dirs=True,
        enable_hot_reload=enable_hot_reload,
        hot_reload_interval=hot_reload_interval
    )
    
    return manager.load(apply_env=apply_env)
