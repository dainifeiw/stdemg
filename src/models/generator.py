from __future__ import division
import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import *




class graph_constructor(nn.Module):
    '''
        Graph Constructor is the Multivariate Time Series Correlation Layer
        (MTCL) in the paper.
    '''
    def __init__(self, nnodes, k, dim, device, alpha=3, static_feat=None):
        super(graph_constructor, self).__init__()
        self.nnodes = nnodes
        if static_feat is not None:
            xd = static_feat.shape[1]
            self.lin1 = nn.Linear(xd, dim)
            self.lin2 = nn.Linear(xd, dim)
        else:
            self.emb1 = nn.Embedding(nnodes, dim)
            self.emb2 = nn.Embedding(nnodes, dim)
            self.lin1 = nn.Linear(dim,dim)
            self.lin2 = nn.Linear(dim,dim)

        self.device = device
        self.k = k
        self.dim = dim
        self.alpha = alpha
        self.static_feat = static_feat

    def forward(self, idx):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb2(idx)
        else:
            nodevec1 = self.static_feat[idx,:]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha*self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha*self.lin2(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1,0))-torch.mm(nodevec2, nodevec1.transpose(1,0))
        adj = F.relu(torch.tanh(self.alpha*a))
        mask = torch.zeros_like(adj)
        s1,t1 = (adj + torch.rand_like(adj)*0.01).topk(self.k,1) #rand for numerical stability
        mask.scatter_(1,t1,s1.fill_(1))
        adj = adj*mask
        return adj

    def fullA(self, idx):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb2(idx)
        else:
            nodevec1 = self.static_feat[idx,:]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha*self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha*self.lin2(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1,0))-torch.mm(nodevec2, nodevec1.transpose(1,0))
        adj = F.relu(torch.tanh(self.alpha*a))
        return adj

################## ADDITIONAL GRAPH LEARNING LAYER TO BE POTENTIALLY APPLIED ##################

class graph_global(nn.Module):
    def __init__(self, nnodes, k, dim, device, alpha=3, static_feat=None):
        super(graph_global, self).__init__()
        self.nnodes = nnodes
        self.A = nn.Parameter(torch.randn(nnodes, nnodes).to(device), requires_grad=True).to(device)

    def forward(self, idx):
        return F.relu(self.A)


class graph_undirected(nn.Module):
    def __init__(self, nnodes, k, dim, device, alpha=3, static_feat=None):
        super(graph_undirected, self).__init__()
        self.nnodes = nnodes
        if static_feat is not None:
            xd = static_feat.shape[1]
            self.lin1 = nn.Linear(xd, dim)
        else:
            self.emb1 = nn.Embedding(nnodes, dim)
            self.lin1 = nn.Linear(dim,dim)

        self.device = device
        self.k = k
        self.dim = dim
        self.alpha = alpha
        self.static_feat = static_feat

    def forward(self, idx):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb1(idx)
        else:
            nodevec1 = self.static_feat[idx,:]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha*self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha*self.lin1(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1,0))
        adj = F.relu(torch.tanh(self.alpha*a))
        mask = torch.zeros_like(adj)
        s1,t1 = adj.topk(self.k,1)
        mask.scatter_(1,t1,s1.fill_(1))
        adj = adj*mask
        return adj



class graph_directed(nn.Module):
    def __init__(self, nnodes, k, dim, device, alpha=3, static_feat=None):
        super(graph_directed, self).__init__()
        self.nnodes = nnodes
        if static_feat is not None:
            xd = static_feat.shape[1]
            self.lin1 = nn.Linear(xd, dim)
            self.lin2 = nn.Linear(xd, dim)
        else:
            self.emb1 = nn.Embedding(nnodes, dim)
            self.emb2 = nn.Embedding(nnodes, dim)
            self.lin1 = nn.Linear(dim,dim)
            self.lin2 = nn.Linear(dim,dim)

        self.device = device
        self.k = k
        self.dim = dim
        self.alpha = alpha
        self.static_feat = static_feat

    def forward(self, idx):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb2(idx)
        else:
            nodevec1 = self.static_feat[idx,:]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha*self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha*self.lin2(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1,0))
        adj = F.relu(torch.tanh(self.alpha*a))
        mask = torch.zeros_like(adj)
        s1,t1 = adj.topk(self.k,1)
        mask.scatter_(1,t1,s1.fill_(1))
        adj = adj*mask
        return adj

class graph_base_prior(nn.Module):
    def __init__(self, nnodes, top_k, in_channels, device, prior, alpha=3):
        super(graph_base_prior, self).__init__()
        self.nnodes = nnodes
        self.prior = prior
        self.top_k = top_k
        self.alpha = alpha
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1)
        )


#使用softmax归一化动态分配权重
class DynamicAdjacencyGenerator1D(nn.Module):
    def __init__(self, predefined_matrices, num_nodes=11, time_steps=200, hidden_dim=256, dropout=0.0):
        """
        [修改说明]
        1. 增加了 dropout 参数
        2. MLP 引入 BatchNorm1d 和 LeakyReLU 防止信号消失
        3. 强制初始化最后一层 Bias 为 0
        """
        super(DynamicAdjacencyGenerator1D, self).__init__()
        
        # 1. 注册先验矩阵
        self.register_buffer('predefined_matrices', predefined_matrices)
        self.num_matrices = predefined_matrices.shape[0]
        
        # 2. 特征提取网络 (1D Convolution)
        self.conv_layers = nn.Sequential(
            # Layer 1
            nn.Conv1d(in_channels=num_nodes, out_channels=32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2), # [修改] 使用 LeakyReLU
            
            # Layer 2
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2), # [修改] 使用 LeakyReLU

            # Layer 3
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2), # [修改] 使用 LeakyReLU
        )
        
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 3. 权重生成头 (MLP)
        self.mlp = nn.Sequential(
            nn.Linear(128, hidden_dim),
            nn.LeakyReLU(0.2),        # [修改] 使用 LeakyReLU
            nn.BatchNorm1d(hidden_dim), # [修改] 增加 BN 层，确保进入最后一层的信号有方差
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_matrices)
        )
        
        self._init_weights()

    def _init_weights(self):
        # [核心修改] 强制将最后一层的 Bias 初始化为 0
        # 这迫使模型必须通过权重 W 和输入 x 来拟合数据，而不是直接学一个静态 Bias
        nn.init.zeros_(self.mlp[-1].bias)
        # 权重使用 Xavier 初始化
        nn.init.xavier_uniform_(self.mlp[-1].weight)

    def forward(self, x):
        """
        输入: x: (Batch, Channel, Node, Time)
        """
        # --- 步骤 1: 维度调整 ---
        if x.dim() == 4:
            # 取第一个特征维度: (Batch, 20, 50)
            x_in = x[:, 0, :, :]
        else:
            x_in = x
            
        # --- 步骤 2: 特征提取 ---
        h = self.conv_layers(x_in) # (Batch, 128, T')
        h = self.global_pool(h)    # (Batch, 128, 1)
        h = h.view(h.size(0), -1)  # (Batch, 128)
        
        # --- 步骤 3: 生成权重 ---
        raw_scores = self.mlp(h)
        weights = F.softmax(raw_scores, dim=1) 
        
        # --- 步骤 4: 动态图合成 ---
        dynamic_adj = torch.einsum('bn,nij->bij', weights, self.predefined_matrices)
        
        return dynamic_adj, weights

#使用sigmoid进行分配权重
class DynamicAdjacencyGenerator1DSigmoid(nn.Module):
    def __init__(self, predefined_matrices, num_nodes=11, time_steps=200, hidden_dim=256, dropout=0.0):
        """
        [修改说明]
        1. 增加了 dropout 参数
        2. MLP 引入 BatchNorm1d 和 LeakyReLU 防止信号消失
        3. 强制初始化最后一层 Bias 为 0
        """
        super(DynamicAdjacencyGenerator1D, self).__init__()
        
        # 1. 注册先验矩阵
        self.register_buffer('predefined_matrices', predefined_matrices)
        self.num_matrices = predefined_matrices.shape[0]
        
        # 2. 特征提取网络 (1D Convolution)
        self.conv_layers = nn.Sequential(
            # Layer 1
            nn.Conv1d(in_channels=num_nodes, out_channels=32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2), # [修改] 使用 LeakyReLU
            
            # Layer 2
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2), # [修改] 使用 LeakyReLU

            # Layer 3
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2), # [修改] 使用 LeakyReLU
        )
        
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 3. 权重生成头 (MLP)
        self.mlp = nn.Sequential(
            nn.Linear(128, hidden_dim),
            nn.LeakyReLU(0.2),        # [修改] 使用 LeakyReLU
            nn.BatchNorm1d(hidden_dim), # [修改] 增加 BN 层，确保进入最后一层的信号有方差
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_matrices)
        )
        
        self._init_weights()

    def _init_weights(self):
        # [核心修改] 强制将最后一层的 Bias 初始化为 0
        # 这迫使模型必须通过权重 W 和输入 x 来拟合数据，而不是直接学一个静态 Bias
        nn.init.zeros_(self.mlp[-1].bias)
        # 权重使用 Xavier 初始化
        nn.init.xavier_uniform_(self.mlp[-1].weight)

    def forward(self, x):
        """
        输入: x: (Batch, Channel, Node, Time)
        """
        # --- 步骤 1: 维度调整 ---
        if x.dim() == 4:
            # 取第一个特征维度: (Batch, 20, 50)
            x_in = x[:, 0, :, :]
        else:
            x_in = x
            
        # --- 步骤 2: 特征提取 ---
        h = self.conv_layers(x_in) # (Batch, 128, T')
        h = self.global_pool(h)    # (Batch, 128, 1)
        h = h.view(h.size(0), -1)  # (Batch, 128)
        
        # --- 步骤 3: 生成权重 ---
        raw_scores = self.mlp(h)
        weights = F.sigmoid(raw_scores, dim=1) 
        
        # --- 步骤 4: 动态图合成 ---
        dynamic_adj = torch.einsum('bn,nij->bij', weights, self.predefined_matrices)
        
        return dynamic_adj, weights


# 元节点记忆库

class Inception1D(nn.Module):
    """
    1D Inception 模块: 用于捕捉多时间尺度的肌肉协同特征
    包含 4 个并行分支: 1x1, 3x3, 5x5 卷积 和 MaxPool
    """
    def __init__(self, in_channels, out_channels):
        super(Inception1D, self).__init__()
        # 确保输出通道数能被 4 整除
        assert out_channels % 4 == 0, "out_channels 必须是 4 的倍数"
        branch_channels = out_channels // 4
        
        # --- 分支 1: 1x1 Conv (捕捉瞬时特征) ---
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=1),
            nn.BatchNorm1d(branch_channels),
            nn.LeakyReLU(0.2)
        )
        
        # --- 分支 2: 1x1 -> 3x3 Conv (捕捉短时局部依赖) ---
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=1),
            nn.BatchNorm1d(branch_channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(branch_channels, branch_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(branch_channels),
            nn.LeakyReLU(0.2)
        )
        
        # --- 分支 3: 1x1 -> 5x5 Conv (捕捉中长时模式) ---
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=1),
            nn.BatchNorm1d(branch_channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(branch_channels, branch_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(branch_channels),
            nn.LeakyReLU(0.2)
        )
        
        # --- 分支 4: MaxPool -> 1x1 Conv (保留显著结构) ---
        self.branch4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_channels, kernel_size=1),
            nn.BatchNorm1d(branch_channels),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x):
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        out4 = self.branch4(x)
        return torch.cat([out1, out2, out3, out4], dim=1)

class MetaMemoryBank(nn.Module):
    """
    元记忆模块: 存储通用的运动/协同模式原型
    返回: 增强特征, 注意力分布(解释性), 以及 Triplet Loss 所需的 Pos/Neg 样本
    """
    def __init__(self, input_dim, mem_num, mem_dim):
        super(MetaMemoryBank, self).__init__()
        self.mem_num = mem_num
        self.mem_dim = mem_dim
        
        # Memory Bank: 存储 M 个原型模式
        self.memory = nn.Parameter(torch.randn(mem_num, mem_dim))
        # Query Projector: 将输入特征映射到记忆空间
        self.Wq = nn.Linear(input_dim, mem_dim)
        
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_normal_(self.memory)
        nn.init.xavier_normal_(self.Wq.weight)
        nn.init.zeros_(self.Wq.bias)

    def forward(self, h):
        # 1. 生成查询向量
        query = self.Wq(h) # (B, mem_dim)
        
        # 2. 计算注意力分数 (Matching)
        scores = torch.matmul(query, self.memory.t()) 
        att_score = F.softmax(scores, dim=1)  # (B, M) -> 这是用于可视化的核心
        
        # 3. 记忆读取 (Read)
        value = torch.matmul(att_score, self.memory) # (B, mem_dim)
        
        # 4. 获取正负样本 (用于 Triplet Loss)
        # 找到匹配度最高的两个原型的索引
        _, ind = torch.topk(att_score, k=2, dim=-1)
        pos = self.memory[ind[:, 0]] # Top-1 (Most similar)
        neg = self.memory[ind[:, 1]] # Top-2 (Second most similar)
        
        return value, att_score, query, pos, neg

class InterpretableInceptionGenerator(nn.Module):
    """
    主模型: Inception Encoder -> Meta Memory -> Dynamic Graph & NMF Weights
    """
    def __init__(self, predefined_matrices, num_nodes=11, mem_num=20, mem_dim=64, hidden_dim=256, dropout=0.0):
        super(InterpretableInceptionGenerator, self).__init__()
        
        # 注册先验 NMF 矩阵
        self.register_buffer('predefined_matrices', predefined_matrices)
        self.num_matrices = predefined_matrices.shape[0]
        
        # --- Part 1: Inception Encoder (多尺度时序特征) ---
        self.inception_encoder = nn.Sequential(
            Inception1D(in_channels=num_nodes, out_channels=32),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1), # T -> T/2
            
            Inception1D(in_channels=32, out_channels=64),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1), # T/2 -> T/4
            
            Inception1D(in_channels=64, out_channels=128)
            # T/4 -> Global Pool
        )
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # --- Part 2: Meta Memory (状态解释与增强) ---
        self.meta_memory = MetaMemoryBank(input_dim=128, mem_num=mem_num, mem_dim=mem_dim)
        
        # --- Part 3: NMF 权重生成器 ---
        self.weight_generator = nn.Sequential(
            nn.Linear(mem_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_matrices)
        )
        
        self._init_last_layer()

    def _init_last_layer(self):
        # 强制最后一层 Bias 为 0
        nn.init.zeros_(self.weight_generator[-1].bias)
        nn.init.xavier_uniform_(self.weight_generator[-1].weight)

    def forward(self, x):
        """
        输入: (Batch, Channel, Node, Time) 或 (Batch, Node, Time)
        返回: 
           - dynamic_adj: 最终动态图
           - nmf_weights: 矩阵组合权重
           - att_context: 状态概率分布 (解释性)
           - query, pos, neg: 辅助损失项
        """
        if x.dim() == 4:
            x_in = x[:, 0, :, :]
        else:
            x_in = x
            
        # 1. 提取多尺度特征
        feat = self.inception_encoder(x_in) 
        feat = self.global_pool(feat).squeeze(-1) # (B, 128)
        
        # 2. 记忆查询
        memory_feat, att_context, query, pos, neg = self.meta_memory(feat)
        
        # 3. 生成权重
        raw_scores = self.weight_generator(memory_feat)
        nmf_weights = torch.sigmoid(raw_scores)
        
        # 4. 构建动态图
        dynamic_adj = torch.einsum('bn,nij->bij', nmf_weights, self.predefined_matrices)
        
        return dynamic_adj, nmf_weights, att_context, query, pos, neg

# ==========================================
# 训练与使用示例
# ==========================================
if __name__ == "__main__":
    # 配置
    BATCH_SIZE = 16
    NODES = 11
    TIME_STEPS = 200
    NUM_MATRICES = 5
    MEM_NUM = 10 # 假设有 10 种典型的肌肉发力模式
    
    # 模拟数据
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    predefined_matrices = torch.rand(NUM_MATRICES, NODES, NODES).to(device)
    x = torch.randn(BATCH_SIZE, NODES, TIME_STEPS).to(device)
    
    # 初始化模型
    model = InterpretableInceptionGenerator(
        predefined_matrices=predefined_matrices,
        num_nodes=NODES,
        mem_num=MEM_NUM
    ).to(device)
    
    # --- 前向传播 ---
    adj, weights, att, query, pos, neg = model(x)
    
    print(f"动态图形状: {adj.shape}")        # (16, 11, 11)
    print(f"模式解释向量: {att.shape}")      # (16, 10)
    
    # --- 损失计算 (核心部分) ---
    # 1. 业务损失 (你的主任务，比如重构误差)
    # loss_main = criterion(output, target) 
    loss_main = 0.0 # 占位
    
    # 2. 辅助损失 (增强可解释性)
    # Triplet Loss: 拉近 Query 和 Pos，推远 Query 和 Neg (Margin=1.0)
    loss_triplet = nn.TripletMarginLoss(margin=1.0)(query, pos.detach(), neg.detach())
    
    # Compact Loss: 确保 Query 足够靠近它的原型
    loss_compact = nn.MSELoss()(query, pos.detach())
    
    # 总损失
    total_loss = loss_main + 0.01 * loss_triplet + 0.01 * loss_compact
    
    print(f"Triplet Loss: {loss_triplet.item():.4f}")
    
    # --- 可解释性分析示例 ---
    # 取第一个样本，查看它当前属于哪种模式
    sample_idx = 0
    top_mode = torch.argmax(att[sample_idx]).item()
    confidence = att[sample_idx][top_mode].item()
    print(f"\n[解释] 样本 {sample_idx} 当前最符合 '模式 {top_mode}' (置信度: {confidence:.2%})")

    
