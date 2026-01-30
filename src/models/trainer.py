import os
import torch
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
from sklearn.metrics import r2_score
from torch.utils.tensorboard import SummaryWriter
from .config import STGNNConfig # 导入新的 Config

class WarmupCosineSchedule(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, optimizer, warmup_steps, t_total, cycles=.5, last_epoch=-1):
        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, t_total - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(cycles) * 2.0 * progress)))
        super(WarmupCosineSchedule, self).__init__(optimizer, lr_lambda, last_epoch=last_epoch)

class STGNNTrainer:
    def __init__(self, model, train_loader, val_loader, config: STGNNConfig):
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = config.device
        
        self.criterion = nn.SmoothL1Loss(beta=0.5)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        
        total_steps = len(train_loader) * config.epochs
        warmup_steps = int(total_steps * config.warmup_ratio)
        self.scheduler = WarmupCosineSchedule(self.optimizer, warmup_steps=warmup_steps, t_total=total_steps)
        
        self.scaler = torch.amp.GradScaler('cuda', enabled=config.use_amp)
        self.writer = SummaryWriter(log_dir=os.path.join(config.output_dir, "logs"))
        
        self.best_val_loss = float("inf")
        self.patience_counter = 0  # Counter for early stopping
        
        # 定义不同模型的输入维度需求
        # channel_first: (B, C, W) -> 适用于 CNN, ResNet, TCN, CNN-LSTM, GNN (Baseline 定义)
        # time_first:    (B, W, C) -> 适用于 LSTM, Transformer
        # image_style:   (B, 1, C, W) -> 适用于 WaveFormer 和 STGNN 系列 (保留 In_Dim 维度)
        
        self.channel_first_models = ['cnn', 'resnet18', 'tcn', 'cnn_lstm', 'gnn']
        self.time_first_models = ['lstm', 'transformer']
        
        # [修改点] 将 STGNN 模型加入 image_style_models
        # STGNN 需要 (B, In, N, T)，DataLoader 输出 (B, 1, C, W)，正好匹配 In=1
        self.image_style_models = ['waveformer', 'stgnn_gc', 'stgnn_mate', 'stgnn_se', 'stgnn1dconv']

    def _prepare_input(self, x):
        # x shape from dataloader: (B, 1, C, W)
        
        # Special case for WaveFormer and STGNN which expects 4D input
        if self.config.model_name in self.image_style_models:
            # Keep as (B, 1, C, W)
            return x
        
        # 1. Remove the singleton dimension -> (B, C, W)
        if x.dim() == 4 and x.size(1) == 1:
            x = x.squeeze(1)
            
        # 2. Adjust based on model type
        if self.config.model_name in self.time_first_models:
            # (B, C, W) -> (B, W, C)
            x = x.permute(0, 2, 1)
        elif self.config.model_name in self.channel_first_models:
            # Already (B, C, W), do nothing
            pass
        else:
            # Default to (B, C, W) or handle unknown models
            pass
            
        return x

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        all_preds = []
        all_targets = []
        
        for i, (x, y) in enumerate(self.train_loader):
            x = x.to(self.device)
            y = y.to(self.device)
            
            x = self._prepare_input(x)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast('cuda', enabled=self.config.use_amp):
                pred = self.model(x)
                
                # [关键] Special handling for GNN/STGNN which returns tuple (output, adj, ...)
                if isinstance(pred, tuple):
                    pred = pred[0]
                    
                # Ensure pred matches y shape
                pred = pred.view_as(y)
                loss = self.criterion(pred, y)
            
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            
            total_loss += loss.item() * x.size(0)
            
            all_preds.append(pred.detach().cpu().numpy())
            all_targets.append(y.detach().cpu().numpy())
            
        avg_loss = total_loss / len(self.train_loader.dataset)
        
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        
        # Ensure 2D shape for r2_score (Samples, Targets)
        if all_preds.ndim == 1:
            all_preds = all_preds.reshape(-1, 1)
        if all_targets.ndim == 1:
            all_targets = all_targets.reshape(-1, 1)
            
        r2 = r2_score(all_targets, all_preds)
        
        return avg_loss, r2

    def validate(self):
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for x, y in self.val_loader:
                x = x.to(self.device)
                y = y.to(self.device)
                
                x = self._prepare_input(x)
                
                with torch.amp.autocast('cuda', enabled=self.config.use_amp):
                    pred = self.model(x)
                    
                    if isinstance(pred, tuple):
                        pred = pred[0]
                        
                    pred = pred.view_as(y)
                    loss = self.criterion(pred, y)
                
                total_loss += loss.item() * x.size(0)
                all_preds.append(pred.cpu().numpy())
                all_targets.append(y.cpu().numpy())
                
        avg_loss = total_loss / len(self.val_loader.dataset) if len(self.val_loader.dataset) > 0 else 0
        
        if len(all_preds) > 0:
            all_preds = np.concatenate(all_preds, axis=0)
            all_targets = np.concatenate(all_targets, axis=0)
            
            # Ensure 2D shape for r2_score (Samples, Targets)
            if all_preds.ndim == 1:
                all_preds = all_preds.reshape(-1, 1)
            if all_targets.ndim == 1:
                all_targets = all_targets.reshape(-1, 1)
                
            r2 = r2_score(all_targets, all_preds)
        else:
            r2 = 0.0
            
        return avg_loss, r2

    def load_checkpoint(self, checkpoint_path):
        """加载断点"""
        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            self.best_val_loss = checkpoint['best_val_loss']
            start_epoch = checkpoint['epoch'] + 1
            print(f"Resuming from epoch {start_epoch}")
            return start_epoch
        else:
            print(f"Checkpoint not found at {checkpoint_path}, starting from scratch.")
            return 0

    def run(self):
        print(f"Starting training for {self.config.epochs} epochs...")
        
        start_epoch = 0
        checkpoint_path = os.path.join(self.config.output_dir, "last_checkpoint.pth")
        
        # 尝试加载断点 (如果配置启用)
        if hasattr(self.config, 'resume_from_checkpoint') and self.config.resume_from_checkpoint:
            start_epoch = self.load_checkpoint(checkpoint_path)
        
        for epoch in range(start_epoch, self.config.epochs):
            train_loss, train_r2 = self.train_epoch(epoch)
            val_loss, val_r2 = self.validate()
            
            print(f"Epoch {epoch+1}/{self.config.epochs} | "
                  f"Train Loss: {train_loss:.4f} R2: {train_r2:.4f} | "
                  f"Val Loss: {val_loss:.4f} R2: {val_r2:.4f}")
            
            # Save Best Model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                save_path = os.path.join(self.config.output_dir, "best_model.pth")
                torch.save(self.model.state_dict(), save_path)
                print(f"  --> Best model saved to {save_path}")
            else:
                self.patience_counter += 1
                print(f"  --> Patience {self.patience_counter}/{self.config.patience}")
            
            # Save Checkpoint (Every Epoch)
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'scaler_state_dict': self.scaler.state_dict(),
                'best_val_loss': self.best_val_loss
            }
            torch.save(checkpoint, checkpoint_path)
                
            if self.patience_counter >= self.config.patience:
                print("Early stopping triggered.")
                break
                
        self.writer.close()
