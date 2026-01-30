import numpy as np
from scipy import signal
from dataclasses import dataclass

@dataclass
class NormStats:
    mean: np.ndarray
    std: np.ndarray

def get_envelope(data: np.ndarray, fs: float, cutoff: float = 6.0, order: int = 4) -> np.ndarray:
    """
    计算线性包络：
    1. 全波整流 (Abs)
    2. 低通滤波 (Butterworth Lowpass)
    """
    # 1. 整流
    rectified = np.abs(data)
    
    # 2. 滤波参数设计
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    # 使用 SOS (Second-Order Sections) 避免高阶滤波器的数值不稳定性
    sos = signal.butter(order, normal_cutoff, btype='low', analog=False, output='sos')
    
    # 双向滤波 (Zero-phase)
    envelope = signal.sosfiltfilt(sos, rectified, axis=0)
    
    # 强制非负
    envelope[envelope < 0] = 0
    return envelope.astype(np.float32)

def compute_stats(data_list: list) -> NormStats:
    """
    计算均值和标准差
    data_list: list of arrays (T, C)
    """
    if not data_list:
        return NormStats(np.array([0.]), np.array([1.]))
        
    full_data = np.concatenate(data_list, axis=0)
    mean = np.mean(full_data, axis=0)
    std = np.std(full_data, axis=0)
    std[std == 0] = 1.0 # 防止除零
    return NormStats(mean, std)