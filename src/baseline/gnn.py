import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. 动态图生成器 (保持不变)
# ==========================================
class DynamicGraphConstructor(nn.Module):
    """
    非参数化图生成器：不需要训练参数，直接根据输入数据动态生成图结构。
    """
    def __init__(self, method='correlation', k=3, threshold=0.5):
        super(DynamicGraphConstructor, self).__init__()
        self.method = method
        self.k = k
        self.threshold = threshold

    def forward(self, x):
        """
        输入 x: [Batch, Nodes, Time]
        输出 adj: [Batch, Nodes, Nodes]
        """
        B, N, T = x.shape
        
        if self.method == 'correlation':
            # 1. 归一化
            mean = x.mean(dim=2, keepdim=True)
            std = x.std(dim=2, keepdim=True) + 1e-8
            x_norm = (x - mean) / std
            
            # 2. 计算相关矩阵
            corr_matrix = torch.bmm(x_norm, x_norm.transpose(1, 2)) / T
            
            # 3. 阈值处理
            adj = torch.where(torch.abs(corr_matrix) > self.threshold, corr_matrix, torch.zeros_like(corr_matrix))
            
            # 4. 归一化 (Softmax)
            adj = F.softmax(adj, dim=2)
            
        elif self.method == 'knn':
            # 1. 计算距离
            dist_matrix = torch.cdist(x, x, p=2)
            
            # 2. 选取 Top-K
            values, indices = torch.topk(dist_matrix, k=self.k, dim=2, largest=False)
            
            # 3. 构建邻接矩阵
            adj = torch.zeros(B, N, N, device=x.device)
            src = torch.ones_like(indices, dtype=torch.float)
            adj.scatter_(2, indices, src)
            
            # 4. 归一化
            adj = F.softmax(adj, dim=2)
            
        else:
            raise ValueError("Method must be 'correlation' or 'knn'")
            
        return adj

# ==========================================
# 2. 基础 GCN 层 (保持不变)
# ==========================================
class GraphConvLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adj):
        # x: [B, N, in_F]
        # adj: [B, N, N]
        x = self.linear(x)
        return torch.bmm(adj, x) # [B, N, out_F]

# ==========================================
# 3. [修改] 更复杂的动态 GCN 回归器
# ==========================================
class DynamicGCNRegressor(nn.Module):
    def __init__(self, num_nodes, seq_length, output_dim, method='correlation', 
                 hidden_dim=128, num_layers=3, dropout=0.3):
        """
        参数:
            hidden_dim: 隐藏层特征维度 (增加宽度)
            num_layers: GCN 层的数量 (增加深度)
            dropout: Dropout 比率 (防止过拟合)
        """
        super(DynamicGCNRegressor, self).__init__()
        
        # 1. 图生成模块
        self.graph_gen = DynamicGraphConstructor(method=method, threshold=0.6, k=3)
        
        # 2. 输入投影层: Time -> Hidden Dim
        self.input_proj = nn.Linear(seq_length, hidden_dim)
        
        # 3. 堆叠多层 GCN
        self.gcn_layers = nn.ModuleList()
        for _ in range(num_layers):
            # 这里保持输入输出维度一致，方便做残差连接
            self.gcn_layers.append(GraphConvLayer(hidden_dim, hidden_dim))
        
        # 4. 激活函数与正则化
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim) # 可选：层归一化有助于深层网络稳定
        
        # 5. 回归层
        # 将所有节点的特征展平后进行回归
        self.regressor = nn.Sequential(
            nn.Linear(num_nodes * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        # x: [Batch, Nodes, Time]
        
        # --- 步骤 1: 动态构图 ---
        adj = self.graph_gen(x) 
        
        # --- 步骤 2: 特征投影 ---
        # [B, N, T] -> [B, N, H]
        x_feat = self.input_proj(x)
        
        # --- 步骤 3: 深层 GCN 迭代 ---
        for gcn in self.gcn_layers:
            residual = x_feat # 保存残差
            
            # GCN 卷积
            out = gcn(x_feat, adj)
            
            # 激活 + Dropout
            out = self.activation(out)
            out = self.dropout(out)
            
            # 残差连接 (ResNet 结构)
            # 防止深层网络退化，保留原始信息
            x_feat = out + residual 
            
            # (可选) LayerNorm
            x_feat = self.layer_norm(x_feat)
        
        # --- 步骤 4: 回归输出 ---
        # 展平: [B, N, H] -> [B, N*H]
        flat_feat = x_feat.view(x_feat.size(0), -1)
        output = self.regressor(flat_feat)
        
        return output, adj

# ==========================================
# 测试代码
# ==========================================
if __name__ == "__main__":
    batch_size = 32
    num_nodes = 11  
    seq_len = 200
    output_dim = 1
    
    # 模拟数据
    dummy_input = torch.randn(batch_size, num_nodes, seq_len)
    
    # 初始化复杂模型
    # hidden_dim 从 64 增加到 128
    # num_layers 从 1 增加到 3
    model = DynamicGCNRegressor(
        num_nodes=num_nodes, 
        seq_length=seq_len, 
        output_dim=output_dim, 
        method='correlation',
        hidden_dim=256, 
        num_layers=3,
        dropout=0.2
    )

    # 前向传播
    out, adj = model(dummy_input)
    
    print("-" * 30)
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {out.shape}")      # 应该是 [32, 1]
    print(f"邻接矩阵形状: {adj.shape}")   # 应该是 [32, 11, 11]
    
    # 计算并打印参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数量: {total_params:,}")
    print("-" * 30)
    
    # 验证模型结构
    print(model)