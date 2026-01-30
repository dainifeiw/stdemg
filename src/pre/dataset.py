import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from typing import List, Tuple, Optional
from .preprocessing import Normalizer

class TimeSeriesWindowDataset(Dataset):
    """
    通用的时间序列滑动窗口数据集。
    支持：EMG 标准化, 角度归一化 (Z-score 或 /180), 自定义通道选择。
    """
    def __init__(
        self,
        emg_df: pd.DataFrame,
        gon_df: pd.DataFrame,
        window_len: int,
        step: int,
        label_offset: int,
        emg_channels: List[str] = None,
        gon_targets: List[str] = None,
        normalizer: Optional[Normalizer] = None,
        gon_normalizer: Optional[Normalizer] = None, # [新增] 关节角度归一化器
        gon_divide_180: bool = False,
    ):
        # 1. 确定列名
        if emg_channels is None:
            emg_channels = [c for c in emg_df.columns if c != "Header"]
        if gon_targets is None:
            gon_targets = [c for c in gon_df.columns if c != "Header"]
            
        self.win_len = window_len
        
        # 2. 预处理 EMG 数据 (转为 float32 numpy)
        #    [T, C]
        raw_emg = emg_df[emg_channels].to_numpy(dtype=np.float32)
        
        if normalizer:
            self.emg_data = normalizer.transform(raw_emg)
        else:
            self.emg_data = raw_emg

        # 3. 预处理 GON 数据
        #    [T, J]
        raw_gon = gon_df[gon_targets].to_numpy(dtype=np.float32)
        
        # [修改] 优先使用 Z-score 归一化
        if gon_normalizer:
            self.gon_data = gon_normalizer.transform(raw_gon)
        elif gon_divide_180:
            self.gon_data = raw_gon / 180.0
        else:
            self.gon_data = raw_gon

        # 4. 预先转换为 Tensor 以加速 __getitem__ (空间换时间，推荐)
        #    转置为 (Channels, Time) 以符合 Conv1d/STGNN 输入习惯
        self.emg_tensor = torch.from_numpy(self.emg_data.T).float() # (C, T_total)
        self.gon_tensor = torch.from_numpy(self.gon_data).float()   # (T_total, J)

        # 5. 构建索引列表 (start_idx, label_idx)
        self.indices = []
        T = self.emg_data.shape[0]
        # logic from your original code
        curr = 0
        while curr + window_len - 1 + label_offset < T:
            label_idx = curr + window_len - 1 + label_offset
            self.indices.append((curr, label_idx))
            curr += step

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        s, li = self.indices[idx]
        
        # 直接切片 Tensor，速度比每次从 numpy 转 tensor 快
        # x shape: (C, W) -> 需要增加 batch 维度变为 (1, C, W) 适配 STGNN
        x = self.emg_tensor[:, s : s + self.win_len]
        x = x.unsqueeze(0) # (1, C, W)
        
        y = self.gon_tensor[li] # (J,)
        
        return x, y 