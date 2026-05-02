"""
系统配置管理
============

提供系统级别的配置管理，支持从文件加载和环境变量覆盖
"""

import os
import json
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
from pathlib import Path


@dataclass
class SensorConfig:
    """传感器配置"""
    
    vibration_sensor_type: str = "MPU6050"
    vibration_sample_rate: int = 1000
    vibration_channels: int = 3
    
    temperature_sensor_type: str = "DS18B20"
    temperature_sample_rate: int = 1
    temperature_channels: int = 1
    
    i2c_bus: int = 1
    gpio_pin: int = 4


@dataclass
class CameraConfig:
    """摄像头配置"""
    
    camera_type: str = "RaspberryPiCamera"
    resolution: tuple = (640, 480)
    fps: int = 30
    rotation: int = 0
    brightness: int = 50
    contrast: int = 50


@dataclass
class ModelConfig:
    """模型配置"""
    
    # MobileViT 配置
    mobilevit_version: str = "mobilevit_s"
    image_size: int = 224
    patch_size: int = 2
    num_classes: int = 2
    
    # 时序模型配置
    timeseries_embedding_dim: int = 128
    timeseries_hidden_dim: int = 256
    timeseries_num_heads: int = 4
    timeseries_num_layers: int = 2
    
    # 多模态融合配置
    fusion_embedding_dim: int = 512
    fusion_num_heads: int = 8
    fusion_dropout: float = 0.1
    
    # 异常检测配置
    anomaly_threshold: float = 0.5
    use_adaptive_threshold: bool = True
    adaptive_window_size: int = 100
    
    # 模型路径
    pretrained_model_path: Optional[str] = None
    checkpoint_dir: str = "./checkpoints"


@dataclass
class DetectionConfig:
    """检测配置"""
    
    # 实时检测
    real_time_enabled: bool = True
    inference_batch_size: int = 1
    inference_device: str = "cpu"
    
    # 自适应阈值
    threshold_adaptation_rate: float = 0.01
    threshold_min: float = 0.3
    threshold_max: float = 0.9
    
    # 窗口配置
    detection_window_size: int = 64
    detection_step: int = 32
    
    # 报警配置
    false_alarm_suppression: bool = True
    consecutive_anomalies_threshold: int = 3
    cooldown_period: int = 10


@dataclass
class FederatedConfig:
    """联邦学习配置"""
    
    # 联邦学习模式
    federated_enabled: bool = True
    client_id: str = "edge_device_001"
    server_url: str = "http://localhost:5000"
    
    # 训练配置
    local_epochs: int = 5
    local_batch_size: int = 8
    learning_rate: float = 0.001
    
    # 通信配置
    communication_rounds: int = 10
    communication_interval: int = 3600
    model_update_threshold: float = 0.01
    
    # 隐私保护
    differential_privacy: bool = True
    dp_epsilon: float = 1.0
    dp_delta: float = 1e-5
    
    # 数据采样
    min_samples_for_update: int = 100
    data_quality_threshold: float = 0.7


@dataclass
class EdgeConfig:
    """边缘设备配置"""
    
    # 树莓派特定配置
    raspberry_pi_model: str = "4B"
    cpu_cores: int = 4
    memory_limit_mb: int = 1024
    
    # 优化配置
    use_quantization: bool = True
    quantization_bits: int = 8
    use_pruning: bool = False
    pruning_ratio: float = 0.3
    
    # 性能监控
    performance_monitoring: bool = True
    cpu_threshold: float = 80.0
    memory_threshold: float = 85.0
    
    # 电源管理
    power_saving_mode: bool = False
    inference_fps_limit: int = 15


@dataclass
class AlarmConfig:
    """告警配置"""
    
    # 告警类型
    alarm_types: List[str] = field(default_factory=lambda: ["log", "console", "webhook"])
    
    # Webhook 配置
    webhook_url: Optional[str] = None
    webhook_headers: Dict[str, str] = field(default_factory=dict)
    
    # 日志配置
    log_level: str = "INFO"
    log_file: str = "./logs/anomaly_detection.log"
    max_log_size_mb: int = 10
    max_log_files: int = 5
    
    # 通知配置
    notification_enabled: bool = True
    notification_threshold: float = 0.7
    
    # 严重程度分级
    severity_levels: Dict[str, float] = field(
        default_factory=lambda: {
            "low": 0.5,
            "medium": 0.7,
            "high": 0.9,
            "critical": 0.95
        }
    )


@dataclass
class SystemConfig:
    """完整的系统配置"""
    
    # 系统信息
    system_name: str = "EdgeAI Anomaly Detection System"
    system_version: str = "1.0.0"
    
    # 传感器配置
    sensor: SensorConfig = field(default_factory=SensorConfig)
    
    # 摄像头配置
    camera: CameraConfig = field(default_factory=CameraConfig)
    
    # 模型配置
    model: ModelConfig = field(default_factory=ModelConfig)
    
    # 检测配置
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    
    # 联邦学习配置
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    
    # 边缘设备配置
    edge: EdgeConfig = field(default_factory=EdgeConfig)
    
    # 告警配置
    alarm: AlarmConfig = field(default_factory=AlarmConfig)
    
    # 数据存储
    data_dir: str = "./data"
    model_dir: str = "./models"
    log_dir: str = "./logs"
    
    # 多模态配置
    modalities: List[str] = field(default_factory=lambda: ["vibration", "temperature", "video"])
    fusion_strategy: str = "attention"
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'SystemConfig':
        """从字典创建配置实例"""
        
        def create_nested_config(data: Dict[str, Any], config_class) -> Any:
            if isinstance(data, dict):
                return config_class(**{k: create_nested_config(v, type(v)) 
                                       if isinstance(v, dict) else v 
                                       for k, v in data.items()})
            return data
        
        sensor_data = config_dict.get('sensor', {})
        camera_data = config_dict.get('camera', {})
        model_data = config_dict.get('model', {})
        detection_data = config_dict.get('detection', {})
        federated_data = config_dict.get('federated', {})
        edge_data = config_dict.get('edge', {})
        alarm_data = config_dict.get('alarm', {})
        
        return cls(
            system_name=config_dict.get('system_name', "EdgeAI Anomaly Detection System"),
            system_version=config_dict.get('system_version', "1.0.0"),
            sensor=SensorConfig(**sensor_data) if isinstance(sensor_data, dict) else sensor_data,
            camera=CameraConfig(**camera_data) if isinstance(camera_data, dict) else camera_data,
            model=ModelConfig(**model_data) if isinstance(model_data, dict) else model_data,
            detection=DetectionConfig(**detection_data) if isinstance(detection_data, dict) else detection_data,
            federated=FederatedConfig(**federated_data) if isinstance(federated_data, dict) else federated_data,
            edge=EdgeConfig(**edge_data) if isinstance(edge_data, dict) else edge_data,
            alarm=AlarmConfig(**alarm_data) if isinstance(alarm_data, dict) else alarm_data,
            data_dir=config_dict.get('data_dir', "./data"),
            model_dir=config_dict.get('model_dir', "./models"),
            log_dir=config_dict.get('log_dir', "./logs"),
            modalities=config_dict.get('modalities', ["vibration", "temperature", "video"]),
            fusion_strategy=config_dict.get('fusion_strategy', "attention")
        )
    
    @classmethod
    def from_json(cls, file_path: str) -> 'SystemConfig':
        """从JSON文件加载配置"""
        with open(file_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    def to_json(self, file_path: str) -> None:
        """保存为JSON文件"""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


_config_instance: Optional[SystemConfig] = None


def get_config(reload: bool = False, config_path: Optional[str] = None) -> SystemConfig:
    """
    获取全局配置实例
    
    Args:
        reload: 是否重新加载配置
        config_path: 配置文件路径
    
    Returns:
        系统配置实例
    """
    global _config_instance
    
    if _config_instance is None or reload:
        if config_path and os.path.exists(config_path):
            _config_instance = SystemConfig.from_json(config_path)
        else:
            _config_instance = SystemConfig()
    
    return _config_instance
