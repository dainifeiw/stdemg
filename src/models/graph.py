import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

def build_synergy_priors(
    W: np.ndarray, 
    device: torch.device, 
    save_dir: Optional[str] = None
) -> torch.Tensor:
    """
    将 NMF 分解得到的协同矩阵 W (Channels, Synergies) 转换为 GNN 的邻接矩阵组。
    
    Args:
        W: NMF 协同矩阵，形状为 (Num_Nodes, Num_Synergies)
        device: Torch 设备 (cpu/cuda)
        save_dir: 如果提供路径，将保存可视化的热力图用于 Debug
        
    Returns:
        priors_tensor: 形状为 (Num_Synergies, Num_Nodes, Num_Nodes) 的 Tensor
    """
    num_nodes, num_synergies = W.shape
    prior_matrices = []
    
    print(f"Constructing {num_synergies} prior graphs from Synergy W {W.shape}...")
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for k in range(num_synergies):
        # 1. 取出第 k 个协同向量 (表示该协同模式下各肌肉的权重)
        w_k = torch.tensor(W[:, k], dtype=torch.float32, device=device)
        
        # 2. 计算外积得到原始邻接矩阵 (Raw Adjacency)
        # A_ij = w_i * w_j
        # 物理含义：如果两块肌肉 w_i 和 w_j 在该协同中权重都很大，则它们在该图中的连接边 (i, j) 也很强
        raw_adj = torch.outer(w_k, w_k)
        
        # 3. 归一化 (Min-Max Normalization to [0, 1])
        # 归一化有助于 GNN 训练稳定
        norm_adj = raw_adj.clone()
        max_val = norm_adj.max()
        if max_val > 0:
            norm_adj = norm_adj / max_val
            
        prior_matrices.append(norm_adj)
        
        # 4. 可视化 (Debug)
        if save_dir:
            _plot_prior(norm_adj.cpu().numpy(), k, save_dir)
        
    # 堆叠所有协同图 -> (Synergies, Nodes, Nodes)
    priors_tensor = torch.stack(prior_matrices, dim=0)
    
    print(f"Prior matrices constructed. Shape: {priors_tensor.shape}")
    return priors_tensor


def _plot_prior(adj: np.ndarray, k: int, save_dir: str):
    """辅助函数：绘制并保存邻接矩阵热力图"""
    plt.figure(figsize=(6, 5))
    # 使用RdBu_r色图，0为蓝色(弱连接)，1为红色(强连接)
    plt.imshow(adj, cmap='RdBu_r', aspect='auto', vmin=0, vmax=1)
    plt.colorbar(label='Connection Strength')
    plt.title(f"Synergy {k+1} Prior Graph")
    plt.xlabel("Muscle Channel Index")
    plt.ylabel("Muscle Channel Index")
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f"prior_graph_syn_{k+1}.png")
    plt.savefig(save_path, dpi=100)
    plt.close()