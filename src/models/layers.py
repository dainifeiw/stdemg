from __future__ import division
import torch
import torch.nn as nn
from torch.nn import init
import numbers
import torch.nn.functional as F


class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        # 原始 einsum 逻辑: 'ncwl,vw->ncvl'
        # x shape: (N, C, W, L)  (Batch, Channels, Nodes_in, Length)
        # A shape: (V, W)        (Nodes_out, Nodes_in)
        # 目标输出: (N, C, V, L)
        
        N, C, W, L = x.size()
        V = A.size(0)

        # 1. 维度置换 (Permute)
        # 将我们要进行矩阵乘法的维度 W 移到最后，
        # 变成 (N, C, L, W)，这样前三个维度可以被视为 "Batch"
        x = x.permute(0, 1, 3, 2).contiguous()
        
        # 2. 变形 (Reshape/View)
        # 将 x 展平为 (N*C*L, W) 的 2D 矩阵
        x = x.view(-1, W)
        
        # 3. 矩阵乘法 (MatMul)
        # 计算 x @ A.T
        # Shape: (N*C*L, W) @ (W, V) -> (N*C*L, V)
        # 这一步是 CUDA 加速的核心，对应 cuBLAS 的 GEMM 操作
        x = torch.matmul(x, A.t())
        
        # 4. 还原维度 (Reshape back)
        # 变回 (N, C, L, V)
        x = x.view(N, C, L, V)
        
        # 5. 维度还原 (Permute back)
        # 变回 (N, C, V, L) 以符合输出要求
        x = x.permute(0, 1, 3, 2)
        
        return x

class dy_nconv(nn.Module):
    def __init__(self):
        super(dy_nconv,self).__init__()

    def forward(self,x, A):
        x = torch.einsum('ncvl,nvwl->ncwl',(x,A))
        return x.contiguous()

class linear(nn.Module):
    def __init__(self,c_in,c_out,bias=True):
        super(linear,self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0,0), stride=(1,1), bias=bias)

    def forward(self,x):
        return self.mlp(x)


class prop(nn.Module):
    def __init__(self,c_in,c_out,gdep,dropout,alpha):
        super(prop, self).__init__()
        self.nconv = nconv()
        self.mlp = linear(c_in,c_out)
        self.gdep = gdep
        self.dropout = dropout
        self.alpha = alpha

    def forward(self,x,adj):
        adj = adj + torch.eye(adj.size(0)).to(x.device)
        d = adj.sum(1)
        h = x
        dv = d
        a = adj / dv.view(-1, 1)
        for i in range(self.gdep):
            h = self.alpha*x + (1-self.alpha)*self.nconv(h,a)
        ho = self.mlp(h)
        return ho


class mixprop(nn.Module):
    def __init__(self,c_in,c_out,gdep,dropout,alpha):
        super(mixprop, self).__init__()
        self.nconv = nconv()
        self.mlp = linear((gdep+1) * c_in, c_out)
        self.gdep = gdep
        self.dropout = dropout
        self.alpha = alpha

    def forward(self,x,adj):
        # adj normalization
        adj = adj + torch.eye(adj.size(0)).to(x.device)
        d = adj.sum(1)
        h = x
        out = [h]
        a = adj / d.view(-1, 1)
        # graph propagation
        for i in range(self.gdep):
            h = self.alpha * x + (1 - self.alpha) * self.nconv(h,a)  # alpha=0.05
            out.append(h)
        ho = torch.cat(out, dim=1)
        ho = self.mlp(ho)
        return ho


class dy_mixprop(nn.Module):
    def __init__(self,c_in,c_out,gdep,dropout,alpha):
        super(dy_mixprop, self).__init__()
        self.nconv = dy_nconv()
        self.mlp1 = linear((gdep+1)*c_in,c_out)
        self.mlp2 = linear((gdep+1)*c_in,c_out)

        self.gdep = gdep
        self.dropout = dropout
        self.alpha = alpha
        self.lin1 = linear(c_in,c_in)
        self.lin2 = linear(c_in,c_in)


    def forward(self,x):
        #adj = adj + torch.eye(adj.size(0)).to(x.device)
        #d = adj.sum(1)
        x1 = torch.tanh(self.lin1(x))
        x2 = torch.tanh(self.lin2(x))
        adj = self.nconv(x1.transpose(2,1),x2)
        adj0 = torch.softmax(adj, dim=2)
        adj1 = torch.softmax(adj.transpose(2,1), dim=2)

        h = x
        out = [h]
        for i in range(self.gdep):
            h = self.alpha*x + (1-self.alpha)*self.nconv(h,adj0)
            out.append(h)
        ho = torch.cat(out,dim=1)
        ho1 = self.mlp1(ho)


        h = x
        out = [h]
        for i in range(self.gdep):
            h = self.alpha * x + (1 - self.alpha) * self.nconv(h, adj1)
            out.append(h)
        ho = torch.cat(out, dim=1)
        ho2 = self.mlp2(ho)

        return ho1+ho2



class dilated_1D(nn.Module):
    def __init__(self, cin, cout, dilation_factor=2):
        super(dilated_1D, self).__init__()
        self.tconv = nn.ModuleList()
        self.kernel_set = [2,3,6,7]
        self.tconv = nn.Conv2d(cin,cout,(1,7),dilation=(1,dilation_factor))

    def forward(self,input):
        x = self.tconv(input)
        return x

class dilated_inception(nn.Module):
    def __init__(self, cin, cout, dilation_factor=2, kernel_set=None):
        super(dilated_inception, self).__init__()
        self.tconv = nn.ModuleList()
        # [修改] 如果未传入 kernel_set，则使用默认值；否则使用传入的列表
        if kernel_set is None:
            self.kernel_set = [2, 3, 6, 7]
        else:
            self.kernel_set = kernel_set
            
        # 这里的 cout 是总输出通道数，需要分摊到每个卷积核分支上
        cout = int(cout / len(self.kernel_set))
        
        for kern in self.kernel_set:
            self.tconv.append(nn.Conv2d(cin, cout, (1, kern), dilation=(1, dilation_factor)))

    def forward(self, input):
        x = []
        for i in range(len(self.kernel_set)):
            x.append(self.tconv[i](input))
        
        # 裁剪时间维度，使其与最短的路径（最大的卷积核）对齐
        # 注意：这里假设最后一个卷积核是最大的，用于对齐
        for i in range(len(self.kernel_set)):
            x[i] = x[i][..., -x[-1].size(3):]
        
        x = torch.cat(x, dim=1)
        return x

import torch
import torch.nn as nn

class DSConv2d(nn.Module):
    """
    深度可分离卷积 (Depthwise Separable Convolution)
    将标准卷积分解为: 深度卷积 (Depthwise) + 逐点卷积 (Pointwise)
    """
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super(DSConv2d, self).__init__()
        # 1. 深度卷积: groups=in_channels, 每个通道独立进行卷积, 不改变通道数
        # 注意: padding 需要根据 dilation 和 kernel_size 计算以保持因果性或尺寸，
        # 但在 inception 结构中通常由外部截断处理，这里设为 0 即可
        self.depth_conv = nn.Conv2d(
            in_channels, in_channels, kernel_size, 
            dilation=dilation, groups=in_channels, bias=False
        )
        # 2. 逐点卷积: 1x1 卷积, 用于融合通道信息并改变通道数
        self.point_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.depth_conv(x)
        x = self.point_conv(x)
        return x



class dilated_inception_ds(nn.Module):
    """
    基于深度可分离卷积的 Dilated Inception 模块
    """
    def __init__(self, cin, cout, dilation_factor=2):
        super(dilated_inception_ds, self).__init__()
        self.tconv = nn.ModuleList()
        self.kernel_set = [2, 3, 6, 7]
        cout = int(cout / len(self.kernel_set)) # 分割输出通道
        
        for kern in self.kernel_set:
            # 使用 DSConv2d 替换标准的 nn.Conv2d
            self.tconv.append(DSConv2d(cin, cout, (1, kern), dilation=(1, dilation_factor)))

    def forward(self, input):
        x = []
        for i in range(len(self.kernel_set)):
            x.append(self.tconv[i](input))
        
        # 裁剪对齐 (Causal Padding 逻辑)
        for i in range(len(self.kernel_set)):
            x[i] = x[i][..., -x[-1].size(3):]
            
        x = torch.cat(x, dim=1)
        return x



class SELayer(nn.Module):
    """
    Squeeze-and-Excitation Block
    自动重新校准特征通道的权重
    """
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1) # 压缩空间和时间维度 (N, T) -> (1, 1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c) # Squeeze
        y = self.fc(y).view(b, c, 1, 1) # Excitation
        return x * y.expand_as(x)       # Scale





class LayerNorm(nn.Module):
    __constants__ = ['normalized_shape', 'weight', 'bias', 'eps', 'elementwise_affine']
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super(LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.Tensor(*normalized_shape))
            self.bias = nn.Parameter(torch.Tensor(*normalized_shape))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
        self.reset_parameters()


    def reset_parameters(self):
        if self.elementwise_affine:
            init.ones_(self.weight)
            init.zeros_(self.bias)

    def forward(self, input, idx):
        if self.elementwise_affine:
            return F.layer_norm(input, tuple(input.shape[1:]), self.weight[:,idx,:], self.bias[:,idx,:], self.eps)
        else:
            return F.layer_norm(input, tuple(input.shape[1:]), self.weight, self.bias, self.eps)

    def extra_repr(self):
        return '{normalized_shape}, eps={eps}, ' \
            'elementwise_affine={elementwise_affine}'.format(**self.__dict__)



# --- 请将以下代码添加到 layer.py 的末尾 ---

"""
class BatchGraphNConv(nn.Module):

    #支持 Batch 维度图卷积的新类。
    #输入 Adjacency Matrix 形状为 (Batch, Num_Nodes, Num_Nodes)
    
    def __init__(self):
        super(BatchGraphNConv, self).__init__()

    def forward(self, x, A):
        # x shape: (Batch, Channels, Nodes, Length) -> 'ncwl'
        # A shape: (Batch, Nodes, Nodes) -> 'nvw' (其中 v, w 对应节点维度)
        # Output: (Batch, Channels, Nodes, Length) -> 'ncvl'
        x = torch.einsum('ncwl,nvw->ncvl', (x, A))
        return x.contiguous()
"""
class BatchGraphNConv(nn.Module):
    """
    [优化版] 使用 Reshape + MatMul 替代 einsum 以节省显存并提升速度
    """
    def __init__(self):
        super(BatchGraphNConv, self).__init__()

    def forward(self, x, A):
        # 输入形状:
        # x: (Batch, Channels, Nodes, Length) -> [B, C, N, L]
        # A: (Batch, Nodes, Nodes) -> [B, N, N]
        
        B, C, N, L = x.shape
        
        # 1. 维度置换 (Permute): 将 Nodes 放到最后，以便进行矩阵乘法
        # (B, C, N, L) -> (B, C, L, N)
        x = x.permute(0, 1, 3, 2)
        
        # 2. 维度合并 (Reshape): 合并 Channel 和 Length 维度
        # (B, C, L, N) -> (B, C*L, N)
        x = x.reshape(B, C * L, N)
        
        # 3. 批量矩阵乘法 (Batch MatMul)
        # x: (B, K, N), A: (B, N, N) -> result: (B, K, N)
        # 注意：这里需要 A 的转置，因为 einsum 是 'ncwl,nvw->ncvl' (w是对齐维度)
        # 我们需要 x(w) * A(w, v) -> x @ A^T
        x = torch.matmul(x, A.transpose(1, 2))
        
        # 4. 恢复维度 (Reshape & Permute back)
        # (B, C*L, N) -> (B, C, L, N)
        x = x.reshape(B, C, L, N)
        
        # (B, C, L, N) -> (B, C, N, L)
        x = x.permute(0, 1, 3, 2)
        
        return x.contiguous()

class BatchGraphMixProp(nn.Module):
    """
    [优化版] 剔除了内部归一化逻辑，由外部传入已归一化的矩阵。
    只负责 mixprop 传播：H = alpha * X + (1-alpha) * A_norm * H
    """
    def __init__(self, c_in, c_out, gdep, dropout, alpha):
        super(BatchGraphMixProp, self).__init__()
        self.nconv = BatchGraphNConv()
        self.mlp = linear((gdep + 1) * c_in, c_out)
        self.gdep = gdep
        self.dropout = dropout
        self.alpha = alpha

    def forward(self, x, norm_adj):
        """
        参数:
        x: 输入特征 (Batch, C, N, L)
        norm_adj: 已经归一化好的邻接矩阵 (Batch, N, N) -> D^-1(A+I)
        """
        h = x
        out = [h]
        for i in range(self.gdep):
            # 直接使用传入的 norm_adj 进行卷积，不再重复计算 degree 和 eye
            h = self.alpha * x + (1 - self.alpha) * self.nconv(h, norm_adj)
            out.append(h)
            
        ho = torch.cat(out, dim=1)
        ho = self.mlp(ho)
        return ho



class BatchDoubleGraphMixProp(nn.Module):
    """
    [增强版] 支持 Batch 维度的混合多跳传播 + 双向归一化
    """
    def __init__(self, c_in, c_out, gdep, dropout, alpha):
        super(BatchDoubleGraphMixProp, self).__init__()
        self.nconv = BatchGraphNConv()
        self.gdep = gdep
        self.dropout = dropout
        self.alpha = alpha
        
        # [修改] 使用两个独立的 MLP 分别处理正向和反向特征
        self.mlp1 = linear((gdep + 1) * c_in, c_out)
        self.mlp2 = linear((gdep + 1) * c_in, c_out)

    def _normalize_adj(self, adj):
        """
        辅助函数：计算归一化的随机游走矩阵 D^-1 * (A+I)
        """
        batch_size, num_nodes, _ = adj.shape
        
        # 1. 添加自环
        eye = torch.eye(num_nodes).to(adj.device).unsqueeze(0).expand(batch_size, -1, -1)
        adj = adj + eye
        
        # 2. 归一化 (Degree Normalization)
        d = adj.sum(2)
        d[d == 0] = 1e-5 # 数值稳定性
        norm_adj = adj / d.unsqueeze(2)
        
        return norm_adj

    def forward(self, x, adj):
        """
        x: (Batch, C, N, L)
        adj: (Batch, N, N)
        """
        
        # --- 阶段 1: 准备双向图结构 ---
        
        # 正向图归一化 (Out-degree normalization)
        adj_fwd = self._normalize_adj(adj)
        
        # 反向图归一化 (In-degree normalization)
        # 逻辑：传入转置的矩阵 A^T，捕捉逆向依赖 (谁影响了我)
        adj_bwd = self._normalize_adj(adj.transpose(1, 2))
        
        # --- 阶段 2: 正向混合传播 (Forward MixProp) ---
        h = x
        out_fwd = [h]
        for i in range(self.gdep):
            # MixProp 公式: H = alpha * X_in + (1 - alpha) * A * H
            h = self.alpha * x + (1 - self.alpha) * self.nconv(h, adj_fwd)
            out_fwd.append(h)
            
        ho_fwd = torch.cat(out_fwd, dim=1) # Concat multi-scale features
        ho1 = self.mlp1(ho_fwd)            # Process forward features
        
        # --- 阶段 3: 反向混合传播 (Backward MixProp) ---
        h = x
        out_bwd = [h]
        for i in range(self.gdep):
            # 使用反向图进行传播
            h = self.alpha * x + (1 - self.alpha) * self.nconv(h, adj_bwd)
            out_bwd.append(h)
            
        ho_bwd = torch.cat(out_bwd, dim=1)
        ho2 = self.mlp2(ho_bwd)            # Process backward features
        
        # --- 阶段 4: 结果融合 ---
        return ho1 + ho2
