import os
import torch
from dataclasses import dataclass, field, asdict
from typing import Tuple, Optional, Dict, Any, List

@dataclass
class Config:
    # =========================================================================
    # 1. 全局与设备设置 (General Settings)
    # =========================================================================
    project_name: str = "EMG_GNN_Project"
    seed: int = 2025
    device_name: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    @property
    def device(self):
        return torch.device(self.device_name)

    # =========================================================================
    # 2. 数据加载配置 (Data Loading)
    # 对应 src/dataloaders/factory.py 中的需求
    # =========================================================================
    dataset_root: str = "./data"  # 数据集根目录
    task_name: str = "levelground"          # 任务名称 (levelground / treadmill)
    
    # 时间序列窗口设置
    window_len: int = 200       # 输入序列长度 (必须与模型 seq_length 一致)
    step: int = 100              # 滑动窗口步长
    offset: int = 50            # 标签偏移量 (预测未来第几帧，0表示当前帧)
    
    batch_size: int = 32
    num_workers: int = 4
    
    # 预处理相关
    use_nmf: bool = True       # 是否使用 NMF 提取先验矩阵
    nmf_components: int = 5    # NMF 组件数 (对应 num_matrices)

    # 数据划分策略
    split_by_subject: bool = False
    test_subjects: Optional[List[str]] = None

    # =========================================================================
    # 3. 训练超参数 (Training Hyperparameters)
    # 对应 src/trainer.py 中的需求
    # =========================================================================
    epochs: int = 100
    lr: float = 0.001
    weight_decay: float = 1e-4
    grad_norm: float = 5.0
    warmup_ratio: float = 0.1
    use_amp: bool = True      # 是否使用混合精度训练
    patience: int = 10          # Early stopping patience
    target_gon_cols: Optional[List[str]] = None
    
    # 损失函数权重 (用于 stgnn_mate / DynamicSTGNN)
    lambda_triplet: float = 0.01  # 对比学习损失权重
    lambda_compact: float = 0.01  # 紧致性损失权重
    
    # 路径配置
    output_dir: str = "./checkpoints"
    
    def __post_init__(self):
        # 自动创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        # 强制 window_len 与 seq_length 同步 (如果模型需要 seq_length)
        self.seq_length = self.window_len

    # =========================================================================
    # 4. 模型架构配置 (Model Architecture)
    # 支持 stgnn_gc 和 stgnn_mate 的参数切换
    # =========================================================================
    model_name: str = "stgnn_mate"  # 可选: 'stgnn_gc', 'stgnn_mate'
    
    # --- 通用参数 (所有 STGNN 变体共享) ---
    num_nodes: int = 12             # 传感器/肌肉节点数
    in_dim: int = 1                 # 输入特征维度 (如 raw EMG 为 1)
    out_dim: int = 1                # 输出维度 (如关节角度)
    dropout: float = 0.3

    # 卷积通道参数
    conv_channels: int = 64
    residual_channels: int = 64
    skip_channels: int = 128
    end_channels: int = 256
    

    # 结构参数
    layers: int = 3
    gcn_depth: int = 2
    dilation_exponential: int = 2   # 膨胀卷积指数
    

    # 图生成参数
    gcn_true: bool = True
    buildA_true: bool = True        # 是否自适应生成图
    propalpha: float = 0.05
    tanhalpha: int = 3
    

    # --- 特定模型参数 (DynamicSTGNN / stgnn_mate) ---
    hidden_dim: int = 64            # Generator 中间层维度
    # mem_num 和 mem_dim 通常在模型内部定义，如果需要外部控制可添加
    
    
    # --- 特定模型参数 (stgnn_gc) ---
    subgraph_size: int = 11         # kNN 图大小
    node_dim: int = 40              # 节点嵌入维度

    def get_model_args(self) -> Dict[str, Any]:
        """
        根据 model_name 自动筛选并返回模型初始化所需的参数字典
        """
        # 基础共有参数
        common_args = {
            "gcn_true": self.gcn_true,
            "buildA_true": self.buildA_true,
            "gcn_depth": self.gcn_depth,
            "num_nodes": self.num_nodes,
            "device": self.device,
            "dropout": self.dropout,
            "seq_length": self.window_len,  # 注意这里使用 window_len
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "layers": self.layers,
            "conv_channels": self.conv_channels,
            "residual_channels": self.residual_channels,
            "skip_channels": self.skip_channels,
            "end_channels": self.end_channels,
            "dilation_exponential": self.dilation_exponential,
            "propalpha": self.propalpha,
            "tanhalpha": self.tanhalpha,
            "layer_norm_affline": True
        }

        if self.model_name == "stgnn_mate":
            # DynamicSTGNN 特有参数
            specific_args = {
                "hidden_dim": self.hidden_dim,
                # node_dim 和 subgraph_size 在 stgnn_mate 中也可能用到，视具体实现而定
                "node_dim": self.node_dim, 
                "subgraph_size": self.subgraph_size,
            }
            # 注意：stgnn_mate 需要 'predefined_matrices'，但这通常是 Tensor，
            # 无法在 Config 中硬编码，需要在 main.py 中加载数据后注入。
            
        elif self.model_name == "stgnn_gc":
            # STGNN_GC 特有参数
            specific_args = {
                "subgraph_size": self.subgraph_size,
                "node_dim": self.node_dim,
                # stgnn_gc 需要 'predefined_A' 和 'static_feat'，同样需要在 main 中注入
            }
            
        else:
            raise ValueError(f"Unknown model name: {self.model_name}")

        # 合并参数
        return {**common_args, **specific_args}

    def save(self, save_path: str):
        """保存配置到文件 (方便实验记录)"""
        with open(save_path, 'w') as f:
            for k, v in asdict(self).items():
                f.write(f"{k}: {v}\n")

# 使用示例 (调试用)
if __name__ == "__main__":
    cfg = Config()
    print(f"Current Device: {cfg.device}")
    print(f"Model Args for {cfg.model_name}:")
    # 注意：实际使用时需要 update 注入 predefined_matrices
    try:
        print(cfg.get_model_args())
    except Exception as e:
        print(e)
