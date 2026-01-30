import os
import argparse
import torch
import sys

# Ensure project root is in path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.baseline.config import BaselineConfig
from src.baseline.trainer import BaselineTrainer
from src.dataloaders.factory import build_data_pipeline

# Import Models
from src.baseline.cnn import CNNRegressor
from src.baseline.lstm import LSTMRegressor
from src.baseline.tcn import TCNRegressor
from src.baseline.transformer import TransformerRegressor
from src.baseline.resnet18 import ResNet18Regressor
from src.baseline.cnn_lstm import CNNLSTM
from src.baseline.gnn import DynamicGCNRegressor
from src.baseline.waveformer import WaveFormer

def get_model(config: BaselineConfig):
    name = config.model_name.lower()
    
    if name == "cnn":
        return CNNRegressor(
            input_channels=config.input_channels,
            output_dim=config.output_dim,
            hidden_channels=[128, 256, 512], # 可以做成可配置
            kernel_size=config.kernel_size,
            dropout=config.dropout
        )
    elif name == "lstm":
        return LSTMRegressor(
            input_size=config.input_channels,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            output_dim=config.output_dim,
            dropout=config.dropout
        )
    elif name == "tcn":
        return TCNRegressor(
            input_channels=config.input_channels,
            output_dim=config.output_dim,
            num_channels=[32, 64, 128, 256, 512], # 可以做成可配置
            kernel_size=config.kernel_size,
            dropout=config.dropout
        )
    elif name == "transformer":
        return TransformerRegressor(
            input_dim=config.input_channels,
            output_dim=config.output_dim,
            d_model=config.d_model,
            nhead=config.nhead,
            num_layers=config.num_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout
        )
    elif name == "resnet18":
        return ResNet18Regressor(
            input_channels=config.input_channels,
            output_dim=config.output_dim
        )
    elif name == "cnn_lstm":
        return CNNLSTM(
            input_len=config.window_len,
            input_channels=config.input_channels,
            output_size=config.output_dim,      
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout
        )
    elif name == "gnn":
        return DynamicGCNRegressor(
            num_nodes=config.input_channels,
            seq_length=config.window_len,
            output_dim=config.output_dim,
            method='correlation',
            hidden_dim=config.hidden_size * 2, # GNN usually needs larger hidden dim
            num_layers=config.num_layers + 1,
            dropout=config.dropout
        )
    elif name == "waveformer":
        # WaveFormer expects 4D input [B, 1, C, T]
        # We need to ensure patch_size matches input dimensions
        # patch_size=(C, T_patch) -> we set T_patch to be a divisor of window_len
        patch_time = 50 if config.window_len % 50 == 0 else config.window_len // 4
        return WaveFormer(
            input_channels=1,
            output_dim=config.output_dim,
            embed_dim=config.d_model * 2,
            depth=config.num_layers + 2,
            num_heads=config.nhead,
            patch_size=(config.input_channels, patch_time)
        )
    else:
        raise ValueError(f"Unknown model name: {name}")

def main():
    parser = argparse.ArgumentParser(description="Run Baseline Models")
    
    # Model Selection
    parser.add_argument("--model", type=str, default="cnn", 
                        choices=["cnn", "lstm", "tcn", "transformer", "resnet18", "cnn_lstm", "gnn", "waveformer"],
                        help="Model to train")
    
    # Data Params
    parser.add_argument("--dataset_root", type=str, default="./data")
    parser.add_argument("--dataset_type", type=str, default="levelground", choices=["levelground", "treadmill"])
    # 可选择的目标列有： ankle_sagittal,knee_sagittal,hip_sagittal,hip_frontal,ankle_frontal
    parser.add_argument("--target_gon_cols", type=str, default=None, help="Comma-separated target columns")
    
    # Hyperparameters
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window_len", type=int, default=200)
    parser.add_argument("--step", type=int, default=100)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    
    # Model Specific (Optional overrides)
    parser.add_argument("--hidden_size", type=int, default=512)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    
    # [新增] 留一受试者交叉验证配置
    parser.add_argument("--split_by_subject", action="store_true", help="Enable Leave-Subjects-Out Split")
    parser.add_argument("--test_subjects", type=str, default=None, help="Comma-separated list of test subject IDs (e.g. 'AB156,AB185')")

    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    
    args = parser.parse_args()
    
    # 1. Initialize Config
    cfg = BaselineConfig()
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
    cfg.hidden_size = args.hidden_size
    cfg.num_layers = args.layers
    cfg.dropout = args.dropout
    
    if args.target_gon_cols:
        cfg.target_gon_cols = [c.strip() for c in args.target_gon_cols.split(",") if c.strip()]
        
    print(f"Running Baseline: {cfg.model_name}")
    print(f"Device: {cfg.device}")
    
    # 2. Build Data Pipeline
    print("Building Data Pipeline...")
    # build_data_pipeline returns: train_ds, val_ds, test_ds, num_channels, priors/stats
    train_ds, val_ds, test_ds, num_channels, _ = build_data_pipeline(cfg, cfg.device)
    
    # Update Config with data properties
    cfg.input_channels = num_channels
    
    # Determine Output Dim based on target columns
    if cfg.target_gon_cols:
        cfg.output_dim = len(cfg.target_gon_cols)
    else:
        # Default behavior: assume 1 dim (knee_sagittal) or check dataset
        # Since we can't easily peek into dataset here without loading item, 
        # we rely on logic: if no target_gon_cols, factory defaults to 1 (knee) or N (all).
        # We can check the first item of train_ds
        _, y_sample = train_ds[0]
        cfg.output_dim = y_sample.shape[0]
        
    print(f"Data Loaded. Channels: {cfg.input_channels}, Output Dim: {cfg.output_dim}")
    
    # Create DataLoaders
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, 
        num_workers=cfg.num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, 
        num_workers=cfg.num_workers, pin_memory=True
    )
    
    # 3. Initialize Model
    model = get_model(cfg)
    print(f"Model Initialized: {model.__class__.__name__}")
    
    # 4. Start Training
    trainer = BaselineTrainer(model, train_loader, val_loader, cfg)
    trainer.run()

if __name__ == "__main__":
    main()
