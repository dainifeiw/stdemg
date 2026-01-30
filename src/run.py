import os
import torch
import torch.nn as nn
import numpy as np
import random
import argparse

from .config import Config
from .dataloaders.factory import build_data_pipeline
from .trainer import Trainer

# 引入模型
from .models.stgnn_mate import DynamicSTGNN
from .models.stgnn_gc import stgnn as STGNN_GC

def set_seed(seed):
    """固定随机种子以保证可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    # -------------------------------------------------------------------------
    # 1. 初始化配置
    # -------------------------------------------------------------------------
    # 你可以使用 argparse 从命令行覆盖 Config 中的默认值
    parser = argparse.ArgumentParser(description="Run EMG-GNN Training")
    
    # Model & Basic
    parser.add_argument("--model", type=str, default="stgnn_mate", help="Model name: stgnn_mate or stgnn_gc")
    
    # Data Params
    parser.add_argument("--dataset_root", type=str, default=None, help="Root directory of dataset")
    parser.add_argument("--dataset_type", type=str, choices=["levelground", "treadmill"], default=None, help="Task name")
    parser.add_argument("--window_len", type=int, default=None, help="Input window length")
    parser.add_argument("--step", type=int, default=None, help="Sliding window step")
    parser.add_argument("--offset", type=int, default=None, help="Label offset")
    parser.add_argument("--n_components", type=int, default=None, help="Number of NMF components")
    parser.add_argument("--target_gon_cols", type=str, default=None, help="Comma-separated GON target columns")

    # Training Params
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    
    # Optimization Params
    parser.add_argument("--weight_decay", type=float, default=None, help="Weight decay")
    parser.add_argument("--grad_norm", type=float, default=None, help="Gradient clipping norm")
    parser.add_argument("--warmup_ratio", type=float, default=None, help="Warmup ratio")
    parser.add_argument("--use_amp", action="store_true", help="Enable Automatic Mixed Precision (AMP)")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience")

    # Model Architecture Params
    parser.add_argument("--hidden_size", type=int, default=None, help="Hidden dimension size")
    parser.add_argument("--layers", type=int, default=None, help="Number of layers")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate")

    args = parser.parse_args()

    # 实例化 Config
    cfg = Config()
    
    # 命令行参数覆盖
    if args.model: cfg.model_name = args.model
    
    # Data
    if args.dataset_root: cfg.dataset_root = args.dataset_root
    if args.dataset_type: 
        if args.dataset_type == "treadmill":
            cfg.task_name = "ramp"
        else:
            cfg.task_name = args.dataset_type
    if args.window_len: cfg.window_len = args.window_len
    if args.step: cfg.step = args.step
    if args.offset: cfg.offset = args.offset
    if args.n_components: cfg.nmf_components = args.n_components
    if args.target_gon_cols:
        cfg.target_gon_cols = [c.strip() for c in args.target_gon_cols.split(",") if c.strip()]
    
    # Training
    if args.batch_size: cfg.batch_size = args.batch_size
    if args.epochs: cfg.epochs = args.epochs
    if args.lr: cfg.lr = args.lr
    
    # Optimization
    if args.weight_decay: cfg.weight_decay = args.weight_decay
    if args.grad_norm: cfg.grad_norm = args.grad_norm
    if args.warmup_ratio: cfg.warmup_ratio = args.warmup_ratio
    if args.use_amp: cfg.use_amp = True
    if args.patience: cfg.patience = args.patience
    
    # Architecture
    if args.hidden_size: cfg.hidden_dim = args.hidden_size
    if args.layers: cfg.layers = args.layers
    if args.dropout: cfg.dropout = args.dropout
    
    print(f"Project: {cfg.project_name}")
    print(f"Model: {cfg.model_name} | Device: {cfg.device}")
    
    set_seed(cfg.seed)

    # -------------------------------------------------------------------------
    # 2. 构建数据管道
    # -------------------------------------------------------------------------
    # build_data_pipeline 负责划分数据、计算/加载归一化参数、返回 Dataset
    print("\n[Step 1] Building Data Pipeline...")
    train_ds, val_ds, test_ds, num_channels, priors = build_data_pipeline(cfg, cfg.device)
    
    # 封装 DataLoader
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, 
        num_workers=cfg.num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, 
        num_workers=cfg.num_workers, pin_memory=True
    )
    
    # -------------------------------------------------------------------------
    # 3. 初始化模型
    # -------------------------------------------------------------------------
    print(f"\n[Step 2] Initializing Model: {cfg.model_name}...")
    
    # 获取基础参数字典
    model_args = cfg.get_model_args()
    
    # 根据数据实际情况校准参数
    # 例如：确保 num_nodes 与数据中的通道数一致 (如果有差异)
    if num_channels != cfg.num_nodes:
        print(f"Warning: Config num_nodes ({cfg.num_nodes}) != Data channels ({num_channels}). Adjusting...")
        cfg.num_nodes = num_channels
        model_args['num_nodes'] = num_channels

    model = None

    if cfg.model_name == "stgnn_mate":
        # -----------------------------------------------------
        # stgnn_mate 特殊处理: 需要 predefined_matrices
        # -----------------------------------------------------
        print("  -> Configuring predefined matrices...")
        
        if priors is None:
            print("  -> Warning: No NMF priors available (use_nmf=False?). Using random init.")
            # 默认生成随机矩阵作为占位符，形状 (K, N, N)
            num_matrices = cfg.nmf_components
            predefined_matrices = torch.randn(num_matrices, cfg.num_nodes, cfg.num_nodes).to(cfg.device) * 0.1
        else:
            # priors 是从 NMF 得到的 W 矩阵，形状 (Channels, Components) -> (N, K)
            print(f"  -> Using loaded NMF priors W with shape {priors.shape}")
            
            # DynamicSTGNN 需要的 predefined_matrices 是图结构 (Adjacency Matrices)
            # 我们需要利用 W (协同矩阵) 来构建节点间的关系图
            
            # 方法 A: 协同共现图 (Synergy Co-occurrence Graph)
            # 如果两个肌肉在同一个协同中权重都很高，说明它们功能相关。
            # Adj = W @ W.T -> (N, K) @ (K, N) -> (N, N)
            # 这会得到一个全局的相似度图
            
            # 方法 B: 针对每个协同构建一个图 (Per-Synergy Graph)
            # 假设每个协同代表一种运动模式，我们可以把每个协同视为一个独立的图通道
            # 这里的逻辑取决于 stgnn_mate 内部如何使用 predefined_matrices
            # 通常 stgnn 期望输入 (K, N, N)，即 K 种不同的图结构
            
            # 我们可以简单地利用 W 的每一列（每个协同向量 w_k）构建一个秩-1 矩阵
            # A_k = w_k * w_k.T -> (N, 1) * (1, N) -> (N, N)
            # 这样我们就有 K 个图，每个图代表该协同下的肌肉连接强度
            
            K = priors.shape[1] # components
            N = priors.shape[0] # nodes
            
            matrices_list = []
            for k in range(K):
                w_k = priors[:, k].view(N, 1) # (N, 1)
                A_k = torch.mm(w_k, w_k.t())  # (N, N)
                # 可选：归一化或阈值化
                matrices_list.append(A_k)
                
            predefined_matrices = torch.stack(matrices_list, dim=0) # (K, N, N)
            print(f"  -> Constructed graph matrices from NMF: {predefined_matrices.shape}")

        # 注入参数
        model_args['predefined_matrices'] = predefined_matrices
        
        model = DynamicSTGNN(**model_args)

    elif cfg.model_name == "stgnn_gc":
        # -----------------------------------------------------
        # stgnn_gc 特殊处理
        # -----------------------------------------------------
        # 注入 None 或静态图
        model_args['predefined_A'] = None
        model_args['static_feat'] = None
        
        model = STGNN_GC(**model_args)
    
    else:
        raise ValueError(f"Unknown model: {cfg.model_name}")

    # -------------------------------------------------------------------------
    # 4. 训练
    # -------------------------------------------------------------------------
    print("\n[Step 3] Starting Trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg
    )
    
    trainer.run()

if __name__ == "__main__":
    main()
