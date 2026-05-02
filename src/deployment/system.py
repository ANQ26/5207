"""
系统部署模块
============

树莓派部署与系统管理：
- 硬件检测
- 系统资源监控
- 服务配置
- 性能调优
"""

import time
import threading
import os
import sys
from typing import Optional, Dict, List, Tuple, Callable, Any
from dataclasses import dataclass, field
from collections import deque
import json


@dataclass
class RaspberryPiConfig:
    """树莓派配置"""
    
    model: str = "unknown"
    revision: str = "unknown"
    
    cpu_cores: int = 4
    cpu_freq_mhz: int = 1500
    
    memory_mb: int = 4096
    
    storage_gb: int = 32
    
    camera_enabled: bool = True
    i2c_enabled: bool = True
    spi_enabled: bool = True
    
    overclocked: bool = False
    
    network_interface: str = "wlan0"


@dataclass
class SystemStats:
    """系统资源统计"""
    
    timestamp: float = field(default_factory=time.time)
    
    cpu_usage_percent: float = 0.0
    cpu_temp_celsius: float = 0.0
    
    memory_usage_mb: float = 0.0
    memory_total_mb: float = 0.0
    memory_available_mb: float = 0.0
    
    disk_usage_gb: float = 0.0
    disk_total_gb: float = 0.0
    disk_available_gb: float = 0.0
    
    network_rx_bytes: int = 0
    network_tx_bytes: int = 0
    
    process_count: int = 0
    load_average: Tuple[float, float, float] = (0.0, 0.0, 0.0)


class SystemMonitor:
    """
    系统资源监控器
    
    监控：
    - CPU使用率和温度
    - 内存使用
    - 磁盘空间
    - 网络流量
    """
    
    def __init__(self, 
                 update_interval_ms: int = 1000,
                 history_size: int = 3600):
        """
        初始化系统监控器
        
        Args:
            update_interval_ms: 更新间隔（毫秒）
            history_size: 历史记录大小
        """
        self._update_interval_ms = update_interval_ms
        self._history_size = history_size
        
        self._stats_history: deque = deque(maxlen=history_size)
        
        self._running = False
        self._monitor_thread: Optional[threading.Thread] = None
        
        self._last_network_rx = 0
        self._last_network_tx = 0
        self._last_network_time = time.time()
    
    def _read_cpu_usage(self) -> float:
        """读取CPU使用率"""
        try:
            with open('/proc/stat', 'r') as f:
                first_line = f.readline()
            
            parts = first_line.split()
            if parts[0] != 'cpu':
                return 0.0
            
            user = int(parts[1])
            nice = int(parts[2])
            system = int(parts[3])
            idle = int(parts[4])
            iowait = int(parts[5])
            irq = int(parts[6])
            softirq = int(parts[7])
            
            total = user + nice + system + idle + iowait + irq + softirq
            idle_total = idle + iowait
            
            return (1.0 - idle_total / total) * 100.0 if total > 0 else 0.0
        except Exception:
            return 0.0
    
    def _read_cpu_temp(self) -> float:
        """读取CPU温度"""
        try:
            temp_files = [
                '/sys/class/thermal/thermal_zone0/temp',
                '/sys/class/thermal/thermal_zone1/temp',
                '/sys/devices/virtual/thermal/thermal_zone0/temp',
            ]
            
            for temp_file in temp_files:
                try:
                    with open(temp_file, 'r') as f:
                        temp_milli = int(f.read().strip())
                        return temp_milli / 1000.0
                except Exception:
                    continue
            
            return 45.0
        except Exception:
            return 45.0
    
    def _read_memory_info(self) -> Tuple[float, float, float]:
        """读取内存信息（MB）"""
        try:
            with open('/proc/meminfo', 'r') as f:
                lines = f.readlines()
            
            mem_info = {}
            for line in lines:
                parts = line.split(':')
                if len(parts) >= 2:
                    key = parts[0].strip()
                    value_part = parts[1].strip()
                    value_kb = int(value_part.split()[0])
                    mem_info[key] = value_kb / 1024.0
            
            total = mem_info.get('MemTotal', 0.0)
            available = mem_info.get('MemAvailable', 0.0)
            used = total - available
            
            return used, total, available
        except Exception:
            return 0.0, 0.0, 0.0
    
    def _read_disk_info(self) -> Tuple[float, float, float]:
        """读取磁盘信息（GB）"""
        try:
            statvfs = os.statvfs('/')
            
            total = statvfs.f_frsize * statvfs.f_blocks / (1024 ** 3)
            available = statvfs.f_frsize * statvfs.f_bfree / (1024 ** 3)
            used = total - available
            
            return used, total, available
        except Exception:
            return 0.0, 0.0, 0.0
    
    def _read_network_stats(self) -> Tuple[int, int]:
        """读取网络统计"""
        try:
            rx_total = 0
            tx_total = 0
            
            with open('/proc/net/dev', 'r') as f:
                lines = f.readlines()
            
            for line in lines[2:]:
                parts = line.split()
                if len(parts) >= 10:
                    interface = parts[0].rstrip(':')
                    if interface == 'lo':
                        continue
                    
                    rx = int(parts[1])
                    tx = int(parts[9])
                    rx_total += rx
                    tx_total += tx
            
            return rx_total, tx_total
        except Exception:
            return 0, 0
    
    def _read_load_average(self) -> Tuple[float, float, float]:
        """读取系统负载"""
        try:
            with open('/proc/loadavg', 'r') as f:
                parts = f.read().split()
            
            if len(parts) >= 3:
                return float(parts[0]), float(parts[1]), float(parts[2])
            
            return 0.0, 0.0, 0.0
        except Exception:
            return 0.0, 0.0, 0.0
    
    def get_stats(self) -> SystemStats:
        """
        获取当前系统状态
        
        Returns:
            SystemStats对象
        """
        mem_used, mem_total, mem_available = self._read_memory_info()
        disk_used, disk_total, disk_available = self._read_disk_info()
        
        rx_bytes, tx_bytes = self._read_network_stats()
        
        load_1, load_5, load_15 = self._read_load_average()
        
        return SystemStats(
            cpu_usage_percent=self._read_cpu_usage(),
            cpu_temp_celsius=self._read_cpu_temp(),
            memory_usage_mb=mem_used,
            memory_total_mb=mem_total,
            memory_available_mb=mem_available,
            disk_usage_gb=disk_used,
            disk_total_gb=disk_total,
            disk_available_gb=disk_available,
            network_rx_bytes=rx_bytes,
            network_tx_bytes=tx_bytes,
            load_average=(load_1, load_5, load_15)
        )
    
    def start_monitoring(self) -> None:
        """启动后台监控"""
        if self._running:
            return
        
        self._running = True
        self._last_network_rx, self._last_network_tx = self._read_network_stats()
        self._last_network_time = time.time()
        
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
    
    def stop_monitoring(self) -> None:
        """停止监控"""
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
            self._monitor_thread = None
    
    def _monitor_loop(self) -> None:
        """监控循环"""
        while self._running:
            stats = self.get_stats()
            self._stats_history.append(stats)
            
            time.sleep(self._update_interval_ms / 1000.0)
    
    def get_history_summary(self, window_seconds: int = 60) -> Dict[str, Any]:
        """
        获取历史摘要
        
        Args:
            window_seconds: 时间窗口（秒）
        
        Returns:
            统计摘要
        """
        if not self._stats_history:
            return {}
        
        now = time.time()
        recent_stats = [
            s for s in self._stats_history
            if now - s.timestamp <= window_seconds
        ]
        
        if not recent_stats:
            return {}
        
        cpu_usages = [s.cpu_usage_percent for s in recent_stats]
        cpu_temps = [s.cpu_temp_celsius for s in recent_stats]
        mem_usages = [s.memory_usage_mb for s in recent_stats]
        
        return {
            'window_seconds': window_seconds,
            'samples': len(recent_stats),
            'cpu': {
                'mean_usage': sum(cpu_usages) / len(cpu_usages),
                'max_usage': max(cpu_usages),
                'mean_temp': sum(cpu_temps) / len(cpu_temps),
                'max_temp': max(cpu_temps)
            },
            'memory': {
                'mean_usage_mb': sum(mem_usages) / len(mem_usages),
                'latest_available_mb': recent_stats[-1].memory_available_mb
            },
            'disk': {
                'available_gb': recent_stats[-1].disk_available_gb
            }
        }
    
    def is_throttled(self) -> bool:
        """检查是否过热节流"""
        stats = self.get_stats()
        
        return stats.cpu_temp_celsius > 80.0 or stats.cpu_usage_percent > 95.0


class ServiceManager:
    """
    服务管理器
    
    管理系统服务：
    - 启动/停止服务
    - 健康检查
    - 自动恢复
    """
    
    def __init__(self, 
                 service_name: str = "anomaly_detection",
                 health_check_interval: int = 30):
        """
        初始化服务管理器
        
        Args:
            service_name: 服务名称
            health_check_interval: 健康检查间隔（秒）
        """
        self._service_name = service_name
        self._health_check_interval = health_check_interval
        
        self._running = False
        self._health_thread: Optional[threading.Thread] = None
        
        self._start_time: Optional[float] = None
        self._last_health_check: Optional[float] = None
        self._health_status: List[Dict] = []
        
        self._on_crash_callbacks: List[Callable] = []
    
    def start(self) -> bool:
        """
        启动服务
        
        Returns:
            是否成功启动
        """
        if self._running:
            return True
        
        self._running = True
        self._start_time = time.time()
        
        self._health_thread = threading.Thread(target=self._health_loop, daemon=True)
        self._health_thread.start()
        
        return True
    
    def stop(self) -> None:
        """停止服务"""
        self._running = False
        if self._health_thread:
            self._health_thread.join(timeout=5.0)
            self._health_thread = None
    
    def _health_loop(self) -> None:
        """健康检查循环"""
        while self._running:
            self._last_health_check = time.time()
            
            health = self._check_health()
            self._health_status.append({
                'timestamp': time.time(),
                'healthy': health['healthy'],
                'details': health
            })
            
            if len(self._health_status) > 100:
                self._health_status = self._health_status[-100:]
            
            time.sleep(self._health_check_interval)
    
    def _check_health(self) -> Dict[str, Any]:
        """
        检查健康状态
        
        Returns:
            健康状态字典
        """
        try:
            monitor = SystemMonitor()
            stats = monitor.get_stats()
            
            issues = []
            
            if stats.cpu_usage_percent > 90.0:
                issues.append(f"High CPU usage: {stats.cpu_usage_percent:.1f}%")
            
            if stats.cpu_temp_celsius > 80.0:
                issues.append(f"High CPU temperature: {stats.cpu_temp_celsius:.1f}C")
            
            if stats.memory_available_mb < 100.0:
                issues.append(f"Low memory: {stats.memory_available_mb:.1f}MB available")
            
            if stats.disk_available_gb < 1.0:
                issues.append(f"Low disk space: {stats.disk_available_gb:.1f}GB available")
            
            healthy = len(issues) == 0
            
            return {
                'healthy': healthy,
                'issues': issues,
                'cpu_usage': stats.cpu_usage_percent,
                'cpu_temp': stats.cpu_temp_celsius,
                'memory_available_mb': stats.memory_available_mb,
                'disk_available_gb': stats.disk_available_gb
            }
        except Exception as e:
            return {
                'healthy': False,
                'issues': [f"Health check error: {str(e)}"],
                'error': str(e)
            }
    
    def get_status(self) -> Dict[str, Any]:
        """获取服务状态"""
        return {
            'service_name': self._service_name,
            'running': self._running,
            'uptime_seconds': time.time() - self._start_time if self._start_time else 0.0,
            'last_health_check': self._last_health_check,
            'health_checks_completed': len(self._health_status)
        }
    
    def get_latest_health(self) -> Optional[Dict]:
        """获取最新健康检查结果"""
        if self._health_status:
            return self._health_status[-1]
        return None
    
    def register_crash_callback(self, callback: Callable) -> None:
        """注册崩溃回调"""
        self._on_crash_callbacks.append(callback)


def detect_raspberry_pi() -> RaspberryPiConfig:
    """
    检测树莓派硬件
    
    Returns:
        RaspberryPiConfig对象
    """
    config = RaspberryPiConfig()
    
    try:
        with open('/proc/device-tree/model', 'r') as f:
            model = f.read().strip().replace('\x00', '')
            config.model = model
    except Exception:
        pass
    
    try:
        with open('/proc/cpuinfo', 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('Revision'):
                    parts = line.split(':')
                    if len(parts) >= 2:
                        config.revision = parts[1].strip()
                elif line.startswith('processor'):
                    config.cpu_cores += 1
    except Exception:
        pass
    
    try:
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                if line.startswith('MemTotal:'):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem_kb = int(parts[1])
                        config.memory_mb = mem_kb // 1024
                    break
    except Exception:
        pass
    
    return config


def get_system_info() -> Dict[str, Any]:
    """
    获取完整系统信息
    
    Returns:
        系统信息字典
    """
    pi_config = detect_raspberry_pi()
    monitor = SystemMonitor()
    stats = monitor.get_stats()
    
    return {
        'hardware': {
            'model': pi_config.model,
            'revision': pi_config.revision,
            'cpu_cores': pi_config.cpu_cores,
            'memory_mb': pi_config.memory_mb
        },
        'resource_usage': {
            'cpu_usage_percent': stats.cpu_usage_percent,
            'cpu_temp_celsius': stats.cpu_temp_celsius,
            'memory_used_mb': stats.memory_usage_mb,
            'memory_available_mb': stats.memory_available_mb,
            'disk_available_gb': stats.disk_available_gb
        },
        'timestamp': time.time()
    }
