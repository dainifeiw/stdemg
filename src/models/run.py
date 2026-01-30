import os
import argparse
import torch
import sys
import numpy as np
from sklearn.decomposition import NMF

# Ensure project root is in path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.config import STGNNConfig
from src.models.trainer import STGNNTrainer
from src.dataloaders.factory import build_data_pipeline

# Import STGNN Models
from src.models.stgnn_gc import stgnn as STGNN_GC
from src.models.stgnn_mate import DynamicSTGNN as STGNN_Mate
from src.models.stgnn_se import DynamicSTGNN_Ultimate as STGNN_SE
from src.models.stgnn1dconv import DynamicSTGNN as STGNN_1DConv
from src.models.graph import build_synergy_priors

def compute_nmf_priors(dataset, num_components, num_samples, device):
    """
    从数据集中采样并计算 NMF 先验图
    """
    print(f"Computing NMF Priors (components={num_components})...")
    data_list = []
    
    # 随机采样
    if len(dataset) > num_samples:
        indices = np.random.choice(len(dataset), size=num_samples, replace=False)
    else:
        indices = np.arange(len(dataset))
    
    print(f"Sampling {len(indices)} items for NMF...")
    for idx in indices:
        x, _ = dataset[idx]
        # x shape: (1, Channels, Time) or (Channels, Time)
        if isinstance(x, torch.Tensor):
            x = x.numpy()
        if x.ndim == 3:
            x = x[0] # Take first dim -> (Channels, Time)
            
        data_list.append(x.T) # (Time, Channels)
        
    X = np.concatenate(data_list, axis=0) # (Total_Time, Channels)
    X = np.abs(X) # Ensure non-negative
    
    print(f"Fitting NMF on shape {X.shape}...")
    # 使用 sklearn NMF
    nmf = NMF(n_components=num_components, init='random', random_state=42, max_iter=500)
    nmf.fit(X)
    
    # H shape: (Components, Channels) -> (Synergies, Nodes)
    H = nmf.components_ 
    
    # 我们需要的 Synergy Matrix W_syn 是 (Nodes, Synergies)
    W_syn = H.T 
    
    # 构建图 Tensor: (Synergies, Nodes, Nodes)
    priors = build_synergy_priors(W_syn, device)
    return priors

def get_model(config: STGNNConfig, priors=None):
    name = config.model_name.lower()
    
    # 通用参数，传递给所有 STGNN 模型
    common_args = {
        'num_nodes': config.input_channels,
        'seq_length': config.window_len,
        'in_dim': config.in_dim,
        'out_dim': config.output_dim,
        'dropout': config.dropout,
        'layers': config.num_layers,
        'gcn_true': config.gcn_true,
        'buildA_true': config.buildA_true,
        'gcn_depth': config.gcn_depth,
        'propalpha': config.propalpha,
        'tanhalpha': config.tanhalpha,
        'device': config.device,
        # 新增通道配置
        'conv_channels': config.conv_channels,
        'residual_channels': config.residual_channels,
        'skip_channels': config.skip_channels,
        'end_channels': config.end_channels
    }

    if name == "stgnn_gc":
        return STGNN_GC(
            predefined_A=None, # GC 通常使用自适应图或相关性图
            static_feat=None,
            **common_args
        )
    elif name == "stgnn_mate":
        if priors is None:
            raise ValueError(f"{name} requires NMF priors (predefined_matrices).")
        return STGNN_Mate(
            predefined_matrices=priors,
            hidden_dim=config.hidden_size,
            **common_args
        )
    elif name == "stgnn_se":
        if priors is None:
            raise ValueError(f"{name} requires NMF priors (predefined_matrices).")
        return STGNN_SE(
            predefined_matrices=priors,
            tcn_per_gcn=config.tcn_per_gcn, # SE 特有参数
            hidden_dim=config.hidden_size,
            **common_args
        )
    elif name == "stgnn1dconv":
        if priors is None:
            raise ValueError(f"{name} requires NMF priors (predefined_matrices).")
        return STGNN_1DConv(
            predefined_matrices=priors,
            hidden_dim=config.hidden_size,
            **common_args
        )
    else:
        raise ValueError(f"Unknown model name: {name}")

def main():
    parser = argparse.ArgumentParser(description="Run STGNN Models")
    
    # Model Selection
    parser.add_argument("--model", type=str, default="stgnn_se", 
                        choices=["stgnn_gc", "stgnn_mate", "stgnn_se", "stgnn1dconv"],
                        help="Model to train")
    
    # Data Params
    parser.add_argument("--dataset_root", type=str, default="./data")
    parser.add_argument("--dataset_type", type=str, default="levelground", choices=["levelground", "treadmill"])

    # knee_sagittal,hip_sagittal,ankle_sagittal,hip_frontal,ankle_frontal
    parser.add_argument("--target_gon_cols", type=str, default=None, help="Comma-separated target columns")
    
    # Hyperparameters (Matching baseline/run.py)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window_len", type=int, default=200)
    parser.add_argument("--step", type=int, default=100)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    
    # Model Specific (Optional overrides)
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.3)
    
    # Advanced Channel Config
    parser.add_argument("--conv_channels", type=int, default=128)
    parser.add_argument("--residual_channels", type=int, default=128)
    parser.add_argument("--skip_channels", type=int, default=256)
    parser.add_argument("--end_channels", type=int, default=512)
    
    # [新增] 留一受试者交叉验证配置
    parser.add_argument("--split_by_subject", action="store_true", help="Enable Leave-Subjects-Out Split")
    parser.add_argument("--test_subjects", type=str, default=None, help="Comma-separated list of test subject IDs (e.g. 'AB156,AB185')")

    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    
    args = parser.parse_args()
    
    # 1. Initialize Config
    cfg = STGNNConfig()
    cfg.model_name = args.model
    cfg.resume_from_checkpoint = args.resume
    cfg.dataset_root = args.dataset_root
    cfg.task_name = args.dataset_type
    
    cfg.split_by_subject = args.split_by_subject # 注入配置
    if args.test_subjects:
        cfg.test_subjects = [s.strip() for s in args.test_subjects.split(",") if s.strip()] # 注入测试受试者列表
    
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.lr = args.lr
    cfg.window_len = args.window_len
    cfg.step = args.step
    cfg.patience = args.patience
    cfg.warmup_ratio = args.warmup_ratio
    
    cfg.hidden_size = args.hidden_size
    cfg.num_layers = args.layers
    cfg.dropout = args.dropout
    
    cfg.conv_channels = args.conv_channels
    cfg.residual_channels = args.residual_channels
    cfg.skip_channels = args.skip_channels
    cfg.end_channels = args.end_channels
    
    if args.target_gon_cols:
        cfg.target_gon_cols = [c.strip() for c in args.target_gon_cols.split(",") if c.strip()]
        
    print(f"Running STGNN Model: {cfg.model_name}")
    print(f"Device: {cfg.device}")
    
    # 2. Build Data Pipeline (Matching baseline/run.py)
    print("Building Data Pipeline...")
    # build_data_pipeline returns: train_ds, val_ds, test_ds, num_channels, priors/stats
    # [修改] 接收 factory 返回的 priors (可能是 Fusion NMF 计算出的 W)
    train_ds, val_ds, test_ds, num_channels, precomputed_W = build_data_pipeline(cfg, cfg.device)
    
    # Update Config with data properties
    cfg.input_channels = num_channels
    
    # Determine Output Dim based on target columns
    if cfg.target_gon_cols:
        cfg.output_dim = len(cfg.target_gon_cols)
    else:
        # Check the first item of train_ds
        _, y_sample = train_ds[0]
        cfg.output_dim = y_sample.shape[0]
        
    print(f"Data Loaded. Channels (Nodes): {cfg.input_channels}, Output Dim: {cfg.output_dim}")
    
    # 3. Compute NMF Priors (STGNN Specific Step)
    # [修改逻辑] 
    # 如果 build_data_pipeline 已经返回了 W (precomputed_W)，则直接利用它构建 Graph Priors
    # 否则，如果是 stgnn 系列模型且启用了 use_nmf_priors，则回退到旧的采样计算方式
    
    priors = None
    if precomputed_W is not None:
        print("Using precomputed NMF weights (from Fusion NMF or Standard NMF) to build priors...")
        # W shape: (Nodes, Synergies) or (Channels, Components)
        # build_synergy_priors 需要 numpy array
        if isinstance(precomputed_W, torch.Tensor):
            W_numpy = precomputed_W.cpu().numpy()
        else:
            W_numpy = precomputed_W
            
        priors = build_synergy_priors(W_numpy, cfg.device)
        print(f"Priors built from precomputed W. Shape: {priors.shape}")
        
    elif cfg.use_nmf_priors and cfg.model_name in ["stgnn_mate", "stgnn_se", "stgnn1dconv"]:
        print("No precomputed W found. Fallback to sampling-based NMF computation...")
        priors = compute_nmf_priors(train_ds, cfg.nmf_components, cfg.nmf_samples, cfg.device)
    
    # Create DataLoaders
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, 
        num_workers=cfg.num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, 
        num_workers=cfg.num_workers, pin_memory=True
    )
    
    # 4. Initialize Model
    model = get_model(cfg, priors)
    print(f"Model Initialized: {model.__class__.__name__}")
    
    # 5. Start Training
    trainer = STGNNTrainer(model, train_loader, val_loader, cfg)
    trainer.run()

if __name__ == "__main__":
    main()