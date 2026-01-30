import os
import torch
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class BaselineConfig:
    # =========================================================================
    # 1. 全局与设备设置
    # =========================================================================
    project_name: str = "EMG_Baseline_Project"
    seed: int = 2025
    device_name: str = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def device(self):
        return torch.device(self.device_name)

    # =========================================================================
    # 2. 数据加载配置 (Data Loading)
    # =========================================================================
    dataset_root: str = "./data"
    task_name: str = "levelground"          # levelground / treadmill
    
    # 时间序列窗口设置
    window_len: int = 200       # 对应 200ms (假设 fs=1000Hz)
    step: int = 100              # 滑动步长
    offset: int = 50            # 预测 50ms 后 (假设 fs=1000Hz)
    
    batch_size: int = 64
    num_workers: int = 4
    
    # 预处理相关
    use_nmf: bool = False      
    nmf_components: int = 5    

    # 数据划分策略
    split_by_subject: bool = False
    test_subjects: Optional[List[str]] = None
    
    # 目标列配置
    target_gon_cols: Optional[List[str]] = None

    # =========================================================================
    # 3. 训练超参数
    # =========================================================================
    epochs: int = 100
    lr: float = 0.001
    weight_decay: float = 1e-4
    grad_norm: float = 5.0
    warmup_ratio: float = 0.1
    use_amp: bool = True      
    patience: int = 10          # Early stopping patience

    output_dir: str = "./training/baseline_out"

    # =========================================================================
    # 4. 模型架构配置
    # =========================================================================
    model_name: str = "cnn"  # cnn, lstm, tcn, transformer, resnet18, cnn_lstm
    
    # 通用参数
    input_channels: int = 11   # 默认 11 通道 EMG
    output_dim: int = 1        # 将由数据管道自动覆盖 (根据 target_gon_cols 决定)
    
    # 各模型特定参数 (合并在一起，按需取用)
    hidden_size: int = 512      # LSTM/CNN-LSTM/Transformer
    num_layers: int = 3        # LSTM/CNN-LSTM/Transformer
    dropout: float = 0.3
    
    # CNN/TCN 特定
    kernel_size: int = 3
    
    # Transformer 特定
    d_model: int = 512
    nhead: int = 4
    dim_feedforward: int = 256

    # 断点续训 (默认为False)
    resume_from_checkpoint: bool = False

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
