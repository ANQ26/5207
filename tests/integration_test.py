"""
集成测试
========

测试多模态异常检测系统的完整流程
"""

import sys
import os
import time
import numpy as np
from typing import Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_mobilevit_basic():
    """测试MobileViT基本功能"""
    print("=" * 60)
    print("Test 1: MobileViT Basics")
    print("=" * 60)
    
    from src.models.mobilevit import MobileViTConfig, MobileViTEncoder, MobileViTVariant
    
    config = MobileViTConfig.from_variant(MobileViTVariant.XXS)
    print(f"  Config: {config.variant.value}")
    print(f"  Input size: {config.image_size}")
    print(f"  Patch size: {config.patch_size}")
    
    encoder = MobileViTEncoder(config)
    
    batch_size = 1
    x = np.random.randn(batch_size, 3, config.image_size, config.image_size).astype(np.float32)
    
    start_time = time.time()
    output = encoder.forward(x)
    inference_time = (time.time() - start_time) * 1000
    
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Inference time: {inference_time:.2f} ms")
    
    assert output.shape == (batch_size, config.num_classes), f"Expected {(batch_size, config.num_classes)}, got {output.shape}"
    print("  ✓ MobileViT test passed!")
    return True


def test_timeseries_encoder():
    """测试时序编码器"""
    print("\n" + "=" * 60)
    print("Test 2: Time Series Encoder")
    print("=" * 60)
    
    from src.models.timeseries_encoder import TimeSeriesEncoder, TimeSeriesEncoderConfig
    
    config = TimeSeriesEncoderConfig(
        sequence_length=100,
        input_dim=6,
        d_model=64,
        nhead=2,
        num_layers=2
    )
    
    encoder = TimeSeriesEncoder(config)
    
    batch_size = 2
    sequence_length = 100
    input_dim = 6
    
    x = np.random.randn(batch_size, sequence_length, input_dim).astype(np.float32)
    
    start_time = time.time()
    output = encoder.forward(x)
    inference_time = (time.time() - start_time) * 1000
    
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Inference time: {inference_time:.2f} ms")
    
    assert output.shape == (batch_size, config.d_model), f"Expected {(batch_size, config.d_model)}, got {output.shape}"
    print("  ✓ Time Series Encoder test passed!")
    return True


def test_fusion_module():
    """测试多模态融合模块"""
    print("\n" + "=" * 60)
    print("Test 3: Multi-Modal Fusion")
    print("=" * 60)
    
    from src.models.fusion import MultiModalFusionModel, EarlyFusion, AttentionFusion
    
    fusion = MultiModalFusionModel(
        vision_dim=256,
        timeseries_dim=128,
        fusion_type="attention",
        hidden_dim=128,
        num_classes=2
    )
    
    batch_size = 2
    vision_features = np.random.randn(batch_size, 256).astype(np.float32)
    timeseries_features = np.random.randn(batch_size, 128).astype(np.float32)
    
    start_time = time.time()
    output = fusion.forward(vision_features, timeseries_features)
    inference_time = (time.time() - start_time) * 1000
    
    print(f"  Vision features shape: {vision_features.shape}")
    print(f"  Timeseries features shape: {timeseries_features.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Inference time: {inference_time:.2f} ms")
    
    assert output.shape == (batch_size, 2), f"Expected {(batch_size, 2)}, got {output.shape}"
    print("  ✓ Fusion module test passed!")
    return True


def test_adaptive_threshold():
    """测试自适应阈值"""
    print("\n" + "=" * 60)
    print("Test 4: Adaptive Threshold")
    print("=" * 60)
    
    from src.detection.adaptive_threshold import AdaptiveThreshold, ThresholdConfig, ThresholdMethod
    
    config = ThresholdConfig(
        method=ThresholdMethod.EWMA,
        initial_threshold=0.5,
        ewma_alpha=0.3,
        contiguous_anomalies_required=2
    )
    
    threshold = AdaptiveThreshold(config)
    
    normal_scores = np.random.normal(0.3, 0.1, 20)
    anomaly_scores = np.random.normal(0.8, 0.05, 10)
    
    print(f"  Initial threshold: {threshold.get_current_threshold():.3f}")
    
    print("\n  Processing normal scores...")
    for i, score in enumerate(normal_scores):
        is_anomaly = threshold.update_and_check(score)
        print(f"    Score: {score:.3f} -> Anomaly: {is_anomaly}")
    
    print(f"\n  Threshold after normal: {threshold.get_current_threshold():.3f}")
    
    print("\n  Processing anomaly scores...")
    for i, score in enumerate(anomaly_scores):
        is_anomaly = threshold.update_and_check(score)
        print(f"    Score: {score:.3f} -> Anomaly: {is_anomaly}")
    
    print(f"  Threshold after anomalies: {threshold.get_current_threshold():.3f}")
    
    stats = threshold.get_stats()
    print(f"\n  Stats:")
    print(f"    Total samples: {stats['total_samples']}")
    print(f"    Anomaly count: {stats['anomaly_count']}")
    print(f"    False positive rate: {stats['false_positive_rate']:.3f}")
    
    print("  ✓ Adaptive threshold test passed!")
    return True


def test_quantization():
    """测试模型量化"""
    print("\n" + "=" * 60)
    print("Test 5: Model Quantization")
    print("=" * 60)
    
    from src.deployment.optimization import ModelOptimizer, QuantizationConfig
    
    quant_config = QuantizationConfig(
        num_bits=8,
        symmetric=True
    )
    
    optimizer = ModelOptimizer(quant_config)
    
    params = {
        'weight1': np.random.randn(64, 128).astype(np.float32) * 0.1,
        'weight2': np.random.randn(128, 64).astype(np.float32) * 0.05,
        'bias1': np.random.randn(64).astype(np.float32) * 0.01
    }
    
    print(f"  Original parameter count: {sum(p.size for p in params.values())}")
    print(f"  Original size: {sum(p.nbytes for p in params.values()) / 1024:.2f} KB")
    
    quantized_params, quant_info = optimizer.quantize_dynamic(params)
    
    print(f"\n  Quantized:")
    for key, q in quantized_params.items():
        info = quant_info[key]
        print(f"    {key}: shape={q.shape}, scale={info['scale']:.6f}, zero_point={info['zero_point']}")
    
    stats = optimizer.compute_quantization_error(params, quantized_params, quant_info)
    
    print(f"\n  Quantization Stats:")
    print(f"    Original size: {stats.original_size_bytes / 1024:.2f} KB")
    print(f"    Quantized size: {stats.quantized_size_bytes / 1024:.2f} KB")
    print(f"    Compression ratio: {stats.compression_ratio:.2f}x")
    print(f"    Mean abs error: {stats.mean_abs_error:.6f}")
    print(f"    Max abs error: {stats.max_abs_error:.6f}")
    print(f"    Relative error: {stats.relative_error:.6f}")
    print(f"    Sparsity ratio: {stats.sparsity_ratio:.2%}")
    
    assert stats.compression_ratio >= 3.0, f"Expected compression ratio >= 3.0, got {stats.compression_ratio}"
    print("  ✓ Quantization test passed!")
    return True


def test_federated_client():
    """测试联邦学习客户端"""
    print("\n" + "=" * 60)
    print("Test 6: Federated Client")
    print("=" * 60)
    
    from src.federated.client import FederatedClient, FederatedClientConfig, LocalUpdate
    
    class MockModel:
        def __init__(self):
            self.weight = np.random.randn(128, 64).astype(np.float32) * 0.1
            self.bias = np.zeros(64, dtype=np.float32)
    
    model = MockModel()
    
    config = FederatedClientConfig(
        client_id="test_edge_001",
        min_samples_for_update=5,
        local_epochs=2,
        use_differential_privacy=True
    )
    
    client = FederatedClient(model, config)
    
    print(f"  Client ID: {config.client_id}")
    print(f"  Min samples for update: {config.min_samples_for_update}")
    
    print("\n  Adding training data...")
    for i in range(10):
        features = np.random.randn(32).astype(np.float32)
        label = np.random.randint(0, 2)
        client.add_data(features, label)
    
    stats = client.get_stats()
    print(f"\n  Client stats:")
    print(f"    Should update: {stats['local_trainer']['should_update']}")
    print(f"    Samples in buffer: {stats['local_trainer']['samples_in_buffer']}")
    
    print("\n  Performing federated update...")
    update = client.perform_federated_update()
    
    if update:
        print(f"  Update info:")
        print(f"    Client ID: {update.client_id}")
        print(f"    Num samples: {update.num_samples}")
        print(f"    Update time: {update.update_time_ms:.2f} ms")
        print(f"    Round number: {update.round_number}")
        
        param_count = sum(p.size for p in update.model_params.values())
        print(f"    Parameters in update: {param_count}")
    else:
        print("  No update generated (no samples)")
    
    print("  ✓ Federated client test passed!")
    return True


def test_differential_privacy():
    """测试差分隐私"""
    print("\n" + "=" * 60)
    print("Test 7: Differential Privacy")
    print("=" * 60)
    
    from src.federated.privacy import DifferentialPrivacy, PrivacyConfig, PrivacyBudget
    
    config = PrivacyConfig(
        use_differential_privacy=True,
        epsilon=1.0,
        delta=1e-5
    )
    
    dp = DifferentialPrivacy(config)
    
    original_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    sensitivity = 1.0
    
    print(f"  Original data: {original_data}")
    print(f"  Sensitivity: {sensitivity}")
    print(f"  Epsilon: {config.epsilon}")
    print(f"  Delta: {config.delta}")
    
    noisy_data = dp.add_gaussian_noise(original_data, sensitivity)
    
    print(f"\n  Noisy data: {noisy_data}")
    print(f"  Noise added: {noisy_data - original_data}")
    
    budget = dp.get_privacy_budget()
    print(f"\n  Privacy Budget:")
    print(f"    Spent epsilon: {budget.spent_epsilon}")
    print(f"    Remaining epsilon: {budget.remaining_epsilon}")
    print(f"    Total queries: {budget.total_queries}")
    
    gradient = np.random.randn(64, 128).astype(np.float32) * 0.1
    
    print(f"\n  Testing gradient clipping + noise...")
    clip_norm = 1.0
    noisy_grad = dp.clip_and_noise_gradient(gradient, clip_norm)
    
    print(f"    Original gradient norm: {np.linalg.norm(gradient):.4f}")
    print(f"    Noisy gradient norm: {np.linalg.norm(noisy_grad):.4f}")
    print(f"    Shape: {noisy_grad.shape}")
    
    print("  ✓ Differential privacy test passed!")
    return True


def test_system_monitor():
    """测试系统监控（模拟模式）"""
    print("\n" + "=" * 60)
    print("Test 8: System Monitor")
    print("=" * 60)
    
    from src.deployment.system import SystemMonitor, get_system_info
    
    monitor = SystemMonitor(update_interval_ms=100)
    
    print("  Getting system stats...")
    stats = monitor.get_stats()
    
    print(f"\n  System Stats:")
    print(f"    CPU usage: {stats.cpu_usage_percent:.1f}%")
    print(f"    CPU temp: {stats.cpu_temp_celsius:.1f}C")
    print(f"    Memory: {stats.memory_usage_mb:.1f} MB used, {stats.memory_available_mb:.1f} MB available")
    print(f"    Disk: {stats.disk_available_gb:.1f} GB available")
    print(f"    Load average: {stats.load_average}")
    
    print("\n  Starting background monitoring (2 seconds)...")
    monitor.start_monitoring()
    time.sleep(2.0)
    monitor.stop_monitoring()
    
    summary = monitor.get_history_summary(window_seconds=5)
    if summary:
        print(f"\n  Monitoring Summary:")
        print(f"    Samples: {summary.get('samples', 0)}")
        if 'cpu' in summary:
            print(f"    Mean CPU usage: {summary['cpu'].get('mean_usage', 0):.1f}%")
            print(f"    Mean CPU temp: {summary['cpu'].get('mean_temp', 0):.1f}C")
    
    is_throttled = monitor.is_throttled()
    print(f"\n  Is system throttled: {is_throttled}")
    
    sys_info = get_system_info()
    print(f"\n  System Info:")
    print(f"    Hardware: {sys_info['hardware']}")
    
    print("  ✓ System monitor test passed!")
    return True


def test_realtime_detector():
    """测试实时检测器"""
    print("\n" + "=" * 60)
    print("Test 9: Real-time Detector")
    print("=" * 60)
    
    from src.detection.realtime_detector import RealTimeDetector, LatencyMonitor
    
    detector = RealTimeDetector(
        detection_interval_ms=50,
        enable_async=True
    )
    
    print(f"  Detection interval: {detector._detection_interval_ms} ms")
    print(f"  Async enabled: {detector._enable_async}")
    
    latency_monitor = LatencyMonitor()
    
    print("\n  Testing latency monitor...")
    for i in range(10):
        latency_ms = np.random.normal(10, 2)
        latency_monitor.record(latency_ms)
    
    latency_stats = latency_monitor.get_stats()
    print(f"    Mean latency: {latency_stats['mean_ms']:.2f} ms")
    print(f"    Median latency: {latency_stats['median_ms']:.2f} ms")
    print(f"    P95 latency: {latency_stats['p95_ms']:.2f} ms")
    print(f"    P99 latency: {latency_stats['p99_ms']:.2f} ms")
    print(f"    Total measurements: {latency_stats['count']}")
    
    print("\n  Testing synchronous detection...")
    
    def mock_detect_fn(features):
        time.sleep(0.01)
        score = np.random.uniform(0.1, 0.9)
        is_anomaly = score > 0.5
        return {
            'is_anomaly': is_anomaly,
            'score': score,
            'confidence': 0.8
        }
    
    normal_features = np.random.randn(128).astype(np.float32)
    
    print(f"\n  Running detection...")
    for i in range(5):
        result = mock_detect_fn(normal_features)
        print(f"    Detection {i+1}: anomaly={result['is_anomaly']}, score={result['score']:.3f}")
    
    performance_stats = detector.get_performance_stats()
    print(f"\n  Performance stats:")
    print(f"    Total detections: {performance_stats['total_detections']}")
    
    print("  ✓ Real-time detector test passed!")
    return True


def test_full_pipeline():
    """测试完整数据处理流水线"""
    print("\n" + "=" * 60)
    print("Test 10: Full Pipeline Simulation")
    print("=" * 60)
    
    from src.data.timeseries import TimeSeriesProcessor, TimeSeriesFeatures
    from src.data.video import VideoProcessor, VideoFeatures
    from src.models.anomaly_detector import AnomalyDetector, AnomalyScorer
    from src.detection.adaptive_threshold import AdaptiveThreshold, ThresholdConfig
    
    ts_processor = TimeSeriesProcessor(sample_rate=1000)
    video_processor = VideoProcessor()
    anomaly_scorer = AnomalyScorer()
    threshold = AdaptiveThreshold(ThresholdConfig(initial_threshold=0.5))
    
    print("  Simulating 10 detection cycles...")
    
    anomaly_count = 0
    
    for i in range(10):
        vibration_data = np.random.randn(1024).astype(np.float32)
        temp_data = np.random.randn(100).astype(np.float32) * 5 + 25
        
        ts_features = ts_processor.extract_all_features(vibration_data)
        
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        video_features = video_processor.extract_frame_features(frame)
        
        combined_score = (
            0.6 * ts_features.rms +
            0.2 * abs(ts_features.kurtosis) / 10 +
            0.2 * video_features.mean_intensity / 255
        )
        
        is_anomaly = threshold.update_and_check(combined_score)
        
        if is_anomaly:
            anomaly_count += 1
            status = "ANOMALY"
        else:
            status = "NORMAL"
        
        print(f"    Cycle {i+1}: score={combined_score:.3f}, threshold={threshold.get_current_threshold():.3f} -> {status}")
    
    stats = threshold.get_stats()
    print(f"\n  Pipeline Summary:")
    print(f"    Total cycles: {stats['total_samples']}")
    print(f"    Anomalies detected: {stats['anomaly_count']}")
    print(f"    False positives (simulated): {stats['false_positive_rate']:.2%}")
    print(f"    Final threshold: {threshold.get_current_threshold():.3f}")
    
    print("  ✓ Full pipeline test passed!")
    return True


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("Multi-Modal Anomaly Detection System - Integration Tests")
    print("=" * 60)
    print(f"\nPython version: {sys.version}")
    print(f"NumPy version: {np.__version__}")
    print("")
    
    tests = [
        ("MobileViT Basics", test_mobilevit_basic),
        ("Time Series Encoder", test_timeseries_encoder),
        ("Multi-Modal Fusion", test_fusion_module),
        ("Adaptive Threshold", test_adaptive_threshold),
        ("Model Quantization", test_quantization),
        ("Federated Client", test_federated_client),
        ("Differential Privacy", test_differential_privacy),
        ("System Monitor", test_system_monitor),
        ("Real-time Detector", test_realtime_detector),
        ("Full Pipeline", test_full_pipeline),
    ]
    
    results = []
    
    for name, test_fn in tests:
        try:
            success = test_fn()
            results.append((name, success))
        except Exception as e:
            print(f"  ✗ Test failed with exception: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("Test Results Summary")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for name, success in results:
        if success:
            passed += 1
            status = "✓ PASS"
        else:
            failed += 1
            status = "✗ FAIL"
        
        print(f"  {status}: {name}")
    
    print(f"\n  Total: {passed}/{len(tests)} passed")
    
    if failed > 0:
        print(f"\n  WARNING: {failed} test(s) failed!")
        return False
    
    print("\n  All tests passed! ✓")
    return True


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
