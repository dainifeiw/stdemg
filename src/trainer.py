import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
from tqdm import tqdm
from .config import Config

class WarmupCosineSchedule(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, optimizer, warmup_steps, t_total, cycles=.5, last_epoch=-1):
        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, t_total - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(cycles) * 2.0 * progress)))
        super(WarmupCosineSchedule, self).__init__(optimizer, lr_lambda, last_epoch=last_epoch)

class Trainer:
    def __init__(
        self, 
        model: nn.Module, 
        train_loader: torch.utils.data.DataLoader, 
        val_loader: torch.utils.data.DataLoader, 
        config: Config
    ):
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = config.device
        
        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=config.lr, 
            weight_decay=config.weight_decay
        )
        
        # 学习率调度器
        if hasattr(config, 'warmup_ratio') and config.warmup_ratio > 0:
            total_steps = len(train_loader) * config.epochs
            warmup_steps = int(total_steps * config.warmup_ratio)
            print(f"Using WarmupCosineSchedule: total_steps={total_steps}, warmup_steps={warmup_steps}")
            self.scheduler = WarmupCosineSchedule(self.optimizer, warmup_steps=warmup_steps, t_total=total_steps)
        else:
            print("Using ReduceLROnPlateau Scheduler")
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
            )
        
        # AMP Scaler
        # 兼容旧版本 torch.cuda.amp 和新版本 torch.amp
        if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
            self.scaler = torch.amp.GradScaler('cuda', enabled=config.use_amp)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=config.use_amp)

        # -----------------------------------------------------------
        # 损失函数组件
        # -----------------------------------------------------------
        # 1. 主任务回归损失
        self.criterion_mse = nn.MSELoss()
        
        # 2. 辅助损失 (用于 Metric Learning)
        # Triplet: 拉近 query 与 pos，推远 query 与 neg
        self.criterion_triplet = nn.TripletMarginLoss(margin=1.0, p=2)
        
        # Compact: 让 query 紧密围绕 pos (作为原型)
        self.criterion_compact = nn.MSELoss()
        
        # 记录最佳模型
        self.best_val_loss = float('inf')
        self.patience_counter = 0  # Counter for early stopping
        os.makedirs(config.output_dir, exist_ok=True)

    def calculate_loss(self, outputs, targets):
        """
        计算复合损失：MSE + Triplet + Compact
        根据 outputs 的结构动态决定计算哪些损失
        """
        # 初始化辅助损失为 0
        loss_triplet = torch.tensor(0.0, device=self.device)
        loss_compact = torch.tensor(0.0, device=self.device)
        
        pred = None
        
        # -------------------------------------------------------
        # 1. 解析模型输出
        # -------------------------------------------------------
        if isinstance(outputs, tuple):
            if len(outputs) == 4:
                # 训练模式: (pred, query, pos, neg)
                pred, query, pos, neg = outputs
                
                # 计算辅助损失
                # 注意: pos 和 neg 通常 detach，避免梯度传回 Memory Bank (视具体策略而定，通常 Triplet 只需要优化 Query)
                loss_triplet = self.criterion_triplet(query, pos.detach(), neg.detach())
                loss_compact = self.criterion_compact(query, pos.detach())
                
            elif len(outputs) == 3:
                # 验证模式: (pred, adj, att_context)
                pred, _, _ = outputs
                # 验证时无法计算 Triplet/Compact (因为没有 pos/neg 采样)
            else:
                # 其他情况 fallback
                pred = outputs[0]
        else:
            # 纯 Tensor 输出
            pred = outputs

        # -------------------------------------------------------
        # 2. 计算主任务损失
        # -------------------------------------------------------
        # 确保维度匹配 (B, 1) vs (B, 1) 或 (B,)
        if pred.shape != targets.shape:
            targets = targets.view_as(pred)
            
        loss_main = self.criterion_mse(pred, targets)
        
        # -------------------------------------------------------
        # 3. 总损失加权求和
        # -------------------------------------------------------
        # 从 config 获取权重，如果没有则默认为 0.0 (即不启用)
        lambda_t = getattr(self.config, 'lambda_triplet', 0.01)
        lambda_c = getattr(self.config, 'lambda_compact', 0.01)
        
        total_loss = loss_main + lambda_t * loss_triplet + lambda_c * loss_compact
        
        return total_loss, loss_main.item(), loss_triplet.item()

    def train_epoch(self, epoch_idx):
        self.model.train()
        running_loss = 0.0
        mse_accum = 0.0
        triplet_accum = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch_idx+1}/{self.config.epochs} [Train]", leave=False)
        
        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(self.device) # (B, C, N, T)
            batch_y = batch_y.to(self.device) # (B, 1)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            # Forward & Loss (with AMP)
            if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
                autocast_ctx = torch.amp.autocast('cuda', enabled=self.config.use_amp)
            else:
                autocast_ctx = torch.cuda.amp.autocast(enabled=self.config.use_amp)
                
            with autocast_ctx:
                outputs = self.model(batch_x)
                loss, mse_val, triplet_val = self.calculate_loss(outputs, batch_y)
            
            # Check for NaN loss
            if not torch.isfinite(loss):
                # print(f"Warning: Loss is {loss.item()} at step {epoch_idx}, skipping batch.")
                # 可以选择不更新，避免污染 scaler
                self.optimizer.zero_grad()
                pbar.set_postfix({'Loss': 'NaN', 'MSE': 'NaN', 'Trip': 'NaN'})
                continue

            # Backward (with Scaler)
            self.scaler.scale(loss).backward()
            
            # Unscale before clipping
            self.scaler.unscale_(self.optimizer)
            
            # 梯度裁剪 (可选，建议加上以稳定 GNN 训练)
            grad_norm = getattr(self.config, 'grad_norm', 5.0)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_norm)
            
            # Step (with Scaler)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # 如果是 Warmup 调度器，每一步都更新
            if isinstance(self.scheduler, WarmupCosineSchedule):
                self.scheduler.step()
            
            running_loss += loss.item()
            mse_accum += mse_val
            triplet_accum += triplet_val
            
            pbar.set_postfix({
                'Loss': f"{loss.item():.4f}", 
                'MSE': f"{mse_val:.4f}",
                'Trip': f"{triplet_val:.4f}"
            })
            
        avg_loss = running_loss / len(self.train_loader)
        avg_mse = mse_accum / len(self.train_loader)
        return avg_loss, avg_mse

    def validate(self):
        self.model.eval()
        running_loss = 0.0
        mse_accum = 0.0
        
        with torch.no_grad():
            for batch_x, batch_y in self.val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_x)
                
                # 验证时主要关注 MSE，Total Loss 仅作参考
                loss, mse_val, _ = self.calculate_loss(outputs, batch_y)
                
                running_loss += loss.item()
                mse_accum += mse_val
                
        avg_loss = running_loss / len(self.val_loader)
        avg_mse = mse_accum / len(self.val_loader)
        return avg_loss, avg_mse

    def run(self):
        print("Starting training...")
        for epoch in range(self.config.epochs):
            train_loss, train_mse = self.train_epoch(epoch)
            val_loss, val_mse = self.validate()
            
            # Scheduler 根据 Val Loss 调整学习率 (仅 ReduceLROnPlateau 需要)
            if not isinstance(self.scheduler, WarmupCosineSchedule):
                self.scheduler.step(val_loss)
            
            print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} (MSE: {train_mse:.4f}) | Val Loss: {val_loss:.4f} (MSE: {val_mse:.4f})")
            
            # 保存最佳模型 (依据 Validation Loss)
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0  # Reset counter
                save_path = os.path.join(self.config.output_dir, "best_model.pth")
                torch.save(self.model.state_dict(), save_path)
                print(f"  --> Best model saved to {save_path}")
            else:
                self.patience_counter += 1
                print(f"  --> Patience {self.patience_counter}/{self.config.patience}")
                if self.patience_counter >= self.config.patience:
                    print("Early stopping triggered.")
                    break
        
        print("Training complete.")