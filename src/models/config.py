import os
import torch
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class STGNNConfig:
    # =========================================================================
    # 1. 全局与设备设置 (保持与 Baseline 一致)
    # =========================================================================
    project_name: str = "EMG_STGNN_Project"
    seed: int = 2025
    device_name: str = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def device(self):
        return torch.device(self.device_name)

    # =========================================================================
    # 2. 数据加载配置 (保持与 Baseline 一致)
    # =========================================================================
    dataset_root: str = "./data"
    task_name: str = "levelground"          # levelground / treadmill
    
    # 时间序列窗口设置
    window_len: int = 200       
    step: int = 100              
    offset: int = 50            
    
    batch_size: int = 64
    num_workers: int = 4
    
    # 预处理相关
    use_nmf: bool = False       # 数据加载层面的 NMF (Baseline原有逻辑)
    nmf_components: int = 5
    
    # [新增] Fusion NMF 配置
    use_fusion_nmf: bool = True # 是否使用 GlobalSynergyExtractor 进行多受试者融合
    fusion_nmf_save_dir: str = "./outputs/fusion_nmf"    

    # 数据划分策略
    split_by_subject: bool = False
    test_subjects: Optional[List[str]] = None
    
    # 目标列配置
    target_gon_cols: Optional[List[str]] = None

    # =========================================================================
    # 3. 训练超参数 (保持与 Baseline 一致)
    # =========================================================================
    epochs: int = 100
    lr: float = 0.001
    weight_decay: float = 1e-4
    grad_norm: float = 5.0
    warmup_ratio: float = 0.1
    use_amp: bool = True      
    patience: int = 10          
    output_dir: str = "./training/stgnn_out"

    # =========================================================================
    # 4. 模型架构配置
    # =========================================================================
    model_name: str = "stgnn_se"  # stgnn_gc, stgnn_mate, stgnn_se, stgnn1dconv
    
    # 通用参数
    input_channels: int = 11   
    output_dim: int = 1        
    
    # --- STGNN 特有参数 ---
    in_dim: int = 1             # 输入特征维度 (raw EMG = 1)
    
    # 各模型特定参数 (复用 Baseline 字段，增加特定字段)
    hidden_size: int = 64       # STGNN 内部通道数 (conv_channels/hidden_dim)
    num_layers: int = 5         # GCN 层数 / TCN 块数
    dropout: float = 0.5
    
    # 卷积通道配置 (通用)
    conv_channels: int = 32
    residual_channels: int = 32
    skip_channels: int = 64
    end_channels: int = 128
    
    # STGNN 图结构配置
    gcn_true: bool = False
    buildA_true: bool = False
    gcn_depth: int = 2
    propalpha: float = 0.05
    tanhalpha: float = 3
    
    # STGNN 先验图构建配置 (新增)
    use_nmf_priors: bool = True # 是否使用 NMF 构建先验图 (用于 Mate/SE/1DConv)
    nmf_samples: int = 2000     # 构建图时采样的样本数
    
    # STGNN-SE 特定
    tcn_per_gcn: int = 1

    # 断点续训 (默认为False)
    resume_from_checkpoint: bool = False

    # 保留 Baseline 中其他模型可能用到的参数以保持兼容性 (虽然 STGNN 可能不用)
    kernel_size: int = 3
    d_model: int = 512
    nhead: int = 4
    dim_feedforward: int = 256

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)

