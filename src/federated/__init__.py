"""
联邦学习模块
============

实现联邦学习框架，支持：
- 联邦平均算法 (FedAvg)
- 本地模型训练
- 模型参数聚合
- 差分隐私保护
- 客户端-服务器通信
"""

from .client import FederatedClient, LocalTrainer
from .server import FederatedServer, ModelAggregator
from .privacy import DifferentialPrivacy, PrivacyEngine

__all__ = [
    "FederatedClient",
    "LocalTrainer",
    "FederatedServer",
    "ModelAggregator",
    "DifferentialPrivacy",
    "PrivacyEngine",
]
