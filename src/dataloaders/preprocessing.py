import numpy as np
import os
import pickle
from dataclasses import dataclass
from typing import List
from src.preprocessing.filters import get_envelope

@dataclass
class NormStats:
    min_val: np.ndarray
    max_val: np.ndarray # 存储 max - min，即 range

class Normalizer:
    def __init__(self, stats: NormStats = None):
        self.stats = stats

    @staticmethod
    def compute_stats(data_list: List[np.ndarray], fs: int = 1000) -> NormStats:
        """
        计算一系列数组的全局 Min 和 Max。
        如果需要取包络，应在传入前或在此处统一处理。
        目前假设传入的数据已经是最终用于训练的形态（或在此函数内统一做包络）。
        为了保持一致性，我们在这里对原始数据做包络处理后再计算统计量。
        
        data_list: List of (T, C) raw EMG arrays
        """
        if not data_list:
            raise ValueError("Empty data list for stats computation.")

        # 1. 对所有数据先取包络
        processed_list = []
        for d in data_list:
            env = get_envelope(d, fs=fs)
            processed_list.append(env)

        # 2. 合并所有数据
        X = np.concatenate(processed_list, axis=0)
        
        # 3. 计算 MinMax (沿 axis=0)
        # 对于 EMG 包络，通常 min 接近 0，但为了严谨我们还是计算实际 min
        min_val = X.min(axis=0)
        max_val = X.max(axis=0)
        
        # 计算 range = max - min
        range_val = max_val - min_val
        
        # 防止除以零 (如果某通道全是常数，range为0)
        range_val[range_val == 0] = 1.0 
        
        return NormStats(min_val=min_val, max_val=range_val)

    def transform(self, x: np.ndarray, apply_envelope: bool = True, fs: int = 1000) -> np.ndarray:
        """
        对输入数据进行 MinMax 归一化: (x - min) / (max - min)
        apply_envelope: 是否在归一化前先计算包络（通常为 True）
        """
        if apply_envelope:
            x = get_envelope(x, fs=fs)
            
        if self.stats is None:
            return x
            
        # MinMax Normalization
        return (x - self.stats.min_val) / self.stats.max_val
    
    # --- 新增保存与加载方法 ---
    #save_dir: 保存目录
    #filename: 文件名，默认 norm_stats.pkl
    def save(self, save_dir: str, filename: str = "norm_stats.pkl"):
        """将统计量保存到指定目录"""
        if self.stats is None:
            print("Warning: No stats to save.")
            return

        
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, filename)
        # 2. 保存统计量，路径为 save_dir/filename
        with open(path, 'wb') as f:
            pickle.dump(self.stats, f)
        print(f"Normalization stats saved to: {path}") 

    @classmethod
    def load(cls, path: str):
        """从文件加载统计量并返回 Normalizer 实例"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Stats file not found: {path}")
            
        with open(path, 'rb') as f:
            stats = pickle.load(f)
        
        print(f"Normalization stats loaded from: {path}")
        return cls(stats) # 3. 返回 Normalizer 实例