"""
多模态边缘端实时异常检测系统
============================

系统架构：
1. 数据采集层：振动、温度时序数据 + 监控视频流
2. 数据预处理层：时序数据处理、视频帧处理
3. 特征提取层：MobileViT 轻量化 Transformer
4. 多模态融合层：时序特征与视觉特征融合
5. 异常检测层：自适应阈值算法
6. 联邦学习层：本地训练、模型聚合
7. 告警系统：实时预警

作者：Edge AI Team
版本：1.0.0
"""

__version__ = "1.0.0"
__author__ = "Edge AI Team"

from .config import SystemConfig, get_config
from .data import DataCollector, TimeSeriesProcessor, VideoProcessor
from .models import MobileViTEncoder, MultiModalFusionModel, AnomalyDetector
from .detection import AdaptiveThreshold, RealTimeDetector
from .federated import FederatedClient, FederatedServer, ModelAggregator
from .edge import RaspberryPiOptimizer, EdgeInferenceEngine
from .alarm import AlarmSystem, AlertManager
from .utils import Logger, PerformanceMonitor, DataBuffer

__all__ = [
    # 配置
    "SystemConfig",
    "get_config",
    # 数据采集
    "DataCollector",
    "TimeSeriesProcessor",
    "VideoProcessor",
    # 模型
    "MobileViTEncoder",
    "MultiModalFusionModel",
    "AnomalyDetector",
    # 检测
    "AdaptiveThreshold",
    "RealTimeDetector",
    # 联邦学习
    "FederatedClient",
    "FederatedServer",
    "ModelAggregator",
    # 边缘部署
    "RaspberryPiOptimizer",
    "EdgeInferenceEngine",
    # 告警
    "AlarmSystem",
    "AlertManager",
    # 工具
    "Logger",
    "PerformanceMonitor",
    "DataBuffer",
]
