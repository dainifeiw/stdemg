import numpy as np
from scipy.signal import butter, filtfilt

def get_envelope(data: np.ndarray, fs: int = 1000, cut_off: int = 6, order: int = 4) -> np.ndarray:
    """
    计算 EMG 包络: 去均值(假设已做) -> 整流 -> 低通滤波 -> 非负处理
    
    Args:
        data: EMG data array (Samples, Channels)
        fs: Sampling frequency (Hz)
        cut_off: Low-pass cutoff frequency (Hz)
        order: Filter order
        
    Returns:
        Envelope data (Samples, Channels)
    """
    # 1. 整流 (Rectification)
    rectified = np.abs(data)
    
    # 2. 低通滤波 (Low-pass Filter)
    b, a = butter(order, cut_off, btype='low', fs=fs)
    # axis=0 表示沿时间轴滤波
    envelope = filtfilt(b, a, rectified, axis=0)
    
    # 3. 强制非负 (Non-negative constraint)
    envelope[envelope < 0] = 0
    
    return envelope