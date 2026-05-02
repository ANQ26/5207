"""
数据采集器
==========

负责从传感器和摄像头采集多模态数据，支持：
- 振动传感器数据采集（MPU6050）
- 温度传感器数据采集（DS18B20）
- 摄像头视频流采集
- 模拟模式（用于开发测试）
"""

import time
import threading
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, Callable, Tuple
from dataclasses import dataclass
from datetime import datetime


@dataclass
class SensorReading:
    """传感器读数"""
    timestamp: float
    vibration: np.ndarray
    temperature: float
    device_id: str = ""


@dataclass
class VideoFrame:
    """视频帧数据"""
    timestamp: float
    frame: np.ndarray
    frame_id: int
    device_id: str = ""


class BaseSensor(ABC):
    """传感器基类"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._callback: Optional[Callable] = None
    
    @abstractmethod
    def read(self) -> Any:
        """读取传感器数据"""
        pass
    
    @abstractmethod
    def initialize(self) -> bool:
        """初始化传感器"""
        pass
    
    @abstractmethod
    def cleanup(self) -> None:
        """清理传感器资源"""
        pass
    
    def start(self, callback: Callable) -> None:
        """启动异步采集"""
        self._callback = callback
        self._running = True
        self._thread = threading.Thread(target=self._collect_loop, daemon=True)
        self._thread.start()
    
    def stop(self) -> None:
        """停止异步采集"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
    
    def _collect_loop(self) -> None:
        """采集循环"""
        while self._running:
            try:
                data = self.read()
                if self._callback:
                    self._callback(data)
            except Exception as e:
                print(f"Sensor read error: {e}")
            time.sleep(1.0 / self.config.get('sample_rate', 10))


class VibrationSensor(BaseSensor):
    """振动传感器（支持MPU6050和模拟模式）"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._sensor = None
        self._use_simulated = config.get('simulated', True)
    
    def initialize(self) -> bool:
        """初始化振动传感器"""
        if self._use_simulated:
            print("Using simulated vibration sensor")
            return True
        
        try:
            import smbus2
            from mpu6050 import mpu6050
            
            i2c_bus = self.config.get('i2c_bus', 1)
            self._sensor = mpu6050(0x68, bus=i2c_bus)
            print("MPU6050 vibration sensor initialized")
            return True
        except ImportError:
            print("MPU6050 library not found, using simulated mode")
            self._use_simulated = True
            return True
        except Exception as e:
            print(f"Failed to initialize vibration sensor: {e}, using simulated mode")
            self._use_simulated = True
            return True
    
    def read(self) -> np.ndarray:
        """读取振动数据"""
        if self._use_simulated:
            return self._simulate_vibration()
        
        if self._sensor:
            accel_data = self._sensor.get_accel_data()
            gyro_data = self._sensor.get_gyro_data()
            return np.array([
                accel_data['x'], accel_data['y'], accel_data['z'],
                gyro_data['x'], gyro_data['y'], gyro_data['z']
            ])
        
        return np.zeros(6)
    
    def _simulate_vibration(self) -> np.ndarray:
        """模拟振动数据"""
        t = time.time()
        freq = self.config.get('simulated_freq', 50)
        
        base_signal = np.sin(2 * np.pi * freq * t) * 0.5
        noise = np.random.normal(0, 0.1, 6)
        
        vibration = np.array([
            base_signal + noise[0],
            base_signal * 0.8 + noise[1],
            base_signal * 0.5 + noise[2],
            base_signal * 0.3 + noise[3],
            base_signal * 0.2 + noise[4],
            base_signal * 0.1 + noise[5]
        ])
        
        return vibration
    
    def cleanup(self) -> None:
        """清理资源"""
        self._sensor = None


class TemperatureSensor(BaseSensor):
    """温度传感器（支持DS18B20和模拟模式）"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._use_simulated = config.get('simulated', True)
    
    def initialize(self) -> bool:
        """初始化温度传感器"""
        if self._use_simulated:
            print("Using simulated temperature sensor")
            return True
        
        try:
            import os
            import glob
            
            base_dir = '/sys/bus/w1/devices/'
            device_folder = glob.glob(base_dir + '28*')[0]
            self._device_file = device_folder + '/w1_slave'
            print("DS18B20 temperature sensor initialized")
            return True
        except (IndexError, ImportError):
            print("DS18B20 sensor not found, using simulated mode")
            self._use_simulated = True
            return True
    
    def read(self) -> float:
        """读取温度数据"""
        if self._use_simulated:
            return self._simulate_temperature()
        
        return self._read_ds18b20()
    
    def _simulate_temperature(self) -> float:
        """模拟温度数据"""
        base_temp = self.config.get('simulated_base_temp', 25.0)
        variation = np.random.normal(0, 0.2)
        
        t = time.time()
        daily_cycle = np.sin(2 * np.pi * t / (24 * 3600)) * 2.0
        
        return base_temp + daily_cycle + variation
    
    def _read_ds18b20(self) -> float:
        """读取DS18B20真实温度"""
        try:
            with open(self._device_file, 'r') as f:
                lines = f.readlines()
            
            if lines[0].strip()[-3:] == 'YES':
                equals_pos = lines[1].find('t=')
                if equals_pos != -1:
                    temp_string = lines[1][equals_pos+2:]
                    temp_c = float(temp_string) / 1000.0
                    return temp_c
        except Exception:
            pass
        
        return 25.0
    
    def cleanup(self) -> None:
        """清理资源"""
        pass


class VideoCapture(BaseSensor):
    """视频采集（支持树莓派摄像头和USB摄像头）"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._cap = None
        self._use_simulated = config.get('simulated', True)
        self._frame_counter = 0
    
    def initialize(self) -> bool:
        """初始化摄像头"""
        if self._use_simulated:
            print("Using simulated video capture")
            return True
        
        try:
            import cv2
            
            resolution = self.config.get('resolution', (640, 480))
            fps = self.config.get('fps', 30)
            camera_index = self.config.get('camera_index', 0)
            
            self._cap = cv2.VideoCapture(camera_index)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
            self._cap.set(cv2.CAP_PROP_FPS, fps)
            
            if not self._cap.isOpened():
                raise RuntimeError("Failed to open camera")
            
            print(f"Camera initialized: {resolution[0]}x{resolution[1]} @ {fps}fps")
            return True
            
        except (ImportError, RuntimeError) as e:
            print(f"Camera initialization failed: {e}, using simulated mode")
            self._use_simulated = True
            return True
    
    def read(self) -> np.ndarray:
        """读取视频帧"""
        if self._use_simulated:
            return self._simulate_frame()
        
        if self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if ret:
                self._frame_counter += 1
                return frame
        
        return self._simulate_frame()
    
    def _simulate_frame(self) -> np.ndarray:
        """模拟视频帧"""
        resolution = self.config.get('resolution', (640, 480))
        height, width = resolution[1], resolution[0]
        
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        t = time.time()
        for i in range(3):
            frame[:, :, i] = int(128 + 127 * np.sin(2 * np.pi * t * (i + 1) * 0.1))
        
        noise = np.random.normal(0, 10, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        self._frame_counter += 1
        return frame
    
    def cleanup(self) -> None:
        """清理摄像头资源"""
        if self._cap:
            self._cap.release()
            self._cap = None


class DataCollector:
    """多模态数据采集器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化数据采集器
        
        Args:
            config: 配置字典，包含sensor和camera配置
        """
        self.config = config
        self._vibration_sensor: Optional[VibrationSensor] = None
        self._temperature_sensor: Optional[TemperatureSensor] = None
        self._video_capture: Optional[VideoCapture] = None
        self._running = False
        self._callbacks: Dict[str, Callable] = {}
        self._device_id = config.get('device_id', f"device_{int(time.time())}")
    
    def initialize(self) -> bool:
        """初始化所有传感器"""
        sensor_config = self.config.get('sensor', {})
        camera_config = self.config.get('camera', {})
        
        vibration_config = {
            'sample_rate': sensor_config.get('vibration_sample_rate', 1000),
            'i2c_bus': sensor_config.get('i2c_bus', 1),
            'simulated': sensor_config.get('simulated', True),
        }
        
        temperature_config = {
            'sample_rate': sensor_config.get('temperature_sample_rate', 1),
            'gpio_pin': sensor_config.get('gpio_pin', 4),
            'simulated': sensor_config.get('simulated', True),
            'simulated_base_temp': 25.0,
        }
        
        video_config = {
            'resolution': camera_config.get('resolution', (640, 480)),
            'fps': camera_config.get('fps', 30),
            'camera_index': 0,
            'simulated': camera_config.get('simulated', True),
        }
        
        self._vibration_sensor = VibrationSensor(vibration_config)
        self._temperature_sensor = TemperatureSensor(temperature_config)
        self._video_capture = VideoCapture(video_config)
        
        vib_success = self._vibration_sensor.initialize()
        temp_success = self._temperature_sensor.initialize()
        video_success = self._video_capture.initialize()
        
        return vib_success and temp_success and video_success
    
    def register_callback(self, modality: str, callback: Callable) -> None:
        """
        注册数据回调函数
        
        Args:
            modality: 数据类型 ('vibration', 'temperature', 'video', 'all')
            callback: 回调函数
        """
        self._callbacks[modality] = callback
    
    def read_vibration(self) -> np.ndarray:
        """读取振动数据"""
        if self._vibration_sensor:
            return self._vibration_sensor.read()
        return np.zeros(6)
    
    def read_temperature(self) -> float:
        """读取温度数据"""
        if self._temperature_sensor:
            return self._temperature_sensor.read()
        return 25.0
    
    def read_video_frame(self) -> np.ndarray:
        """读取视频帧"""
        if self._video_capture:
            return self._video_capture.read()
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def read_all(self) -> Tuple[SensorReading, VideoFrame]:
        """
        读取所有传感器数据
        
        Returns:
            包含振动、温度和视频帧的数据包
        """
        timestamp = time.time()
        
        vibration = self.read_vibration()
        temperature = self.read_temperature()
        frame = self.read_video_frame()
        
        sensor_reading = SensorReading(
            timestamp=timestamp,
            vibration=vibration,
            temperature=temperature,
            device_id=self._device_id
        )
        
        video_frame = VideoFrame(
            timestamp=timestamp,
            frame=frame,
            frame_id=int(time.time() * 1000) % 1000000,
            device_id=self._device_id
        )
        
        return sensor_reading, video_frame
    
    def start_async(self) -> None:
        """启动异步采集"""
        if self._vibration_sensor:
            def vib_callback(data):
                if 'vibration' in self._callbacks:
                    self._callbacks['vibration'](data)
            self._vibration_sensor.start(vib_callback)
        
        if self._temperature_sensor:
            def temp_callback(data):
                if 'temperature' in self._callbacks:
                    self._callbacks['temperature'](data)
            self._temperature_sensor.start(temp_callback)
        
        if self._video_capture:
            def video_callback(data):
                if 'video' in self._callbacks:
                    self._callbacks['video'](data)
            self._video_capture.start(video_callback)
        
        self._running = True
    
    def stop(self) -> None:
        """停止所有采集"""
        self._running = False
        
        if self._vibration_sensor:
            self._vibration_sensor.stop()
            self._vibration_sensor.cleanup()
        
        if self._temperature_sensor:
            self._temperature_sensor.stop()
            self._temperature_sensor.cleanup()
        
        if self._video_capture:
            self._video_capture.stop()
            self._video_capture.cleanup()
    
    def is_running(self) -> bool:
        """检查是否正在运行"""
        return self._running
