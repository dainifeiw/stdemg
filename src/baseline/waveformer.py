import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from functools import partial
import pywt
from timm.models.vision_transformer import Block, Mlp

# ==========================================
# 1. 核心组件：可学习的小波卷积 (WTConv2d)
# ==========================================
def create_learnable_wavelet_filter(wave, in_size, out_size, init_scale=1.0):
    w = pywt.Wavelet(wave)
    # 分解滤波器
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=torch.float32)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=torch.float32)
    dec_filters = torch.stack([
        dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
        dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
        dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
        dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1),
    ], dim=0)[:, None].repeat(in_size, 1, 1, 1)
    
    # 重构滤波器
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=torch.float32).flip(dims=[0])
    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=torch.float32).flip(dims=[0])
    rec_filters = torch.stack([
        rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
        rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
        rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
        rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1),
    ], dim=0)[:, None].repeat(out_size, 1, 1, 1)

    return nn.Parameter(dec_filters * init_scale), nn.Parameter(rec_filters * init_scale)

class WTConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, wt_levels=1, wt_type='db1'):
        super().__init__()
        self.in_channels = in_channels
        self.wt_levels = wt_levels
        
        dec_f, rec_f = create_learnable_wavelet_filter(wt_type, in_channels, in_channels)
        self.wt_filter, self.iwt_filter = dec_f, rec_f

        self.base_conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding='same', groups=in_channels)
        self.wavelet_convs = nn.ModuleList([
            nn.Conv2d(in_channels*4, in_channels*4, kernel_size, padding='same', groups=in_channels*4)
            for _ in range(wt_levels)
        ])

    def forward(self, x):
        # 简化版前向：执行一层小波分解与重构
        curr_x = x
        # 1. 小波分解 (DWT)
        pad = (self.wt_filter.shape[-1] // 2, self.wt_filter.shape[-2] // 2)
        dec_out = F.conv2d(curr_x, self.wt_filter, stride=2, groups=self.in_channels, padding=pad)
        
        # 2. 卷积处理
        dec_out = self.wavelet_convs[0](dec_out)
        
        # 3. 小波重构 (IDWT)
        recon = F.conv_transpose2d(dec_out, self.iwt_filter, stride=2, groups=self.in_channels, padding=pad)
        
        # 保持分辨率一致
        recon = recon[:, :, :x.size(2), :x.size(3)]
        return self.base_conv(x) + recon

# ==========================================
# 2. 核心组件：旋转位置编码 (RoPE)
# ==========================================
class RotaryEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, seq_len):
        B, H, N, D = x.shape
        pos = torch.arange(seq_len, device=x.device).float()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, D, 2, device=x.device).float() / D))
        freqs = pos[:, None] * inv_freq[None, :]
        cos, sin = torch.cos(freqs).view(N, 1, 1, D//2), torch.sin(freqs).view(N, 1, 1, D//2)
        
        x_reshape = x.permute(2, 0, 1, 3).reshape(N, B, H, D // 2, 2)
        x_even, x_odd = x_reshape[..., 0], x_reshape[..., 1]
        
        x_out = torch.stack([x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=-1)
        return x_out.reshape(N, B, H, D).permute(1, 2, 0, 3)

class RoPEAttention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.rope = RotaryEmbedding(self.head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = self.rope(q, N)
        k = self.rope(k, N)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)

# ==========================================
# 3. WaveFormer 主模型
# ==========================================
class WaveFormer(nn.Module):
    def __init__(self, input_channels=1, output_dim=1, embed_dim=256, depth=6, num_heads=8, patch_size=(1, 50)):
        super().__init__()
        self.patch_size = patch_size
        
        # Patch Embedding
        self.patch_embed = nn.Conv2d(input_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        
        # 前置小波卷积特征提取 (核心创新点)
        self.wavelet_conv = WTConv2d(embed_dim, embed_dim)
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Transformer Blocks 改为 RoPE Attention
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, qkv_bias=True) for _ in range(depth)
        ])
        for blk in self.blocks:
            blk.attn = RoPEAttention(embed_dim, num_heads)

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, output_dim)

    def forward(self, x):
        # 输入 x: [B, C, H, W] -> sEMG 通常是 [B, 1, 通道数, 长度]
        x = self.patch_embed(x)      # [B, embed_dim, H', W']
        x = self.wavelet_conv(x)     # 小波卷积处理
        
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2) # [B, N, embed_dim]
        
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        for blk in self.blocks:
            x = blk(x)
            
        x = self.norm(x)
        return self.head(x[:, 0]) # 取 CLS token 进行回归

# ==========================================
# 示例用法
# ==========================================
if __name__ == "__main__":
    # 模拟 sEMG 数据: Batch=32, Channel=1, EMG通道=8, 时间长度=1000
    dummy_emg = torch.randn(32, 1, 8, 1000)
    
    # 初始化模型: patch_size=(8, 50) 表示每次处理 8 个通道的 50 个采样点
    model = WaveFormer(input_channels=1, output_dim=1, embed_dim=128, depth=4, patch_size=(8, 50))
    
    output = model(dummy_emg)
    print(f"输入形状: {dummy_emg.shape}")
    print(f"输出形状: {output.shape}") # [32, 1]
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")