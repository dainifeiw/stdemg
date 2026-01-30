import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import *
from .generator import *

class DynamicSTGNN(nn.Module):
    """
    支持动态图结构 + 可解释性元记忆的 STGNN 修复版
    """
    def __init__(self, gcn_true, buildA_true, gcn_depth, num_nodes, device, 
                 predefined_matrices, dropout=0.5, subgraph_size=20, node_dim=40, dilation_exponential=1, 
                 conv_channels=32, residual_channels=32, skip_channels=64, end_channels=128, 
                 seq_length=12, in_dim=2, out_dim=12, layers=3, propalpha=0.05, tanhalpha=3, 
                 layer_norm_affline=True, hidden_dim=64):
        
        super(DynamicSTGNN, self).__init__()
        self.gcn_true = gcn_true
        self.buildA_true = buildA_true
        self.num_nodes = num_nodes
        self.dropout = dropout
        self.seq_length = seq_length
        self.layers = layers
        self.idx = torch.arange(self.num_nodes).to(device)
        
        # Ensure subgraph_size does not exceed num_nodes
        if subgraph_size > num_nodes:
            subgraph_size = num_nodes

        # 1. 初始化动态图生成器
        if buildA_true:
            # 使用来自 generator/layer 的生成器
            self.gc = InterpretableInceptionGenerator(
                predefined_matrices=predefined_matrices,
                num_nodes=num_nodes,
                mem_num=20,     # 确保与 mtcl 中定义的一致
                mem_dim=64,    
                hidden_dim=hidden_dim,
                dropout=dropout
            )
            # 初始化 Bias 为 0
            if hasattr(self.gc, 'weight_generator') and isinstance(self.gc.weight_generator[-1], nn.Linear):
                nn.init.zeros_(self.gc.weight_generator[-1].bias)
        else:
            self.gc = None

        # 初始化卷积层列表
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.gconv1 = nn.ModuleList()
        self.gconv2 = nn.ModuleList()
        self.norm = nn.ModuleList()
        
        self.start_conv = nn.Conv2d(in_channels=in_dim, out_channels=residual_channels, kernel_size=(1, 1))

        # 计算感受野
        kernel_size = 7
        if dilation_exponential > 1:
            self.receptive_field = int(1+(kernel_size-1)*(dilation_exponential**layers-1)/(dilation_exponential-1))
        else:
            self.receptive_field = layers*(kernel_size-1) + 1

        for i in range(1):
            if dilation_exponential > 1:
                rf_size_i = int(1 + i*(kernel_size-1)*(dilation_exponential**layers-1)/(dilation_exponential-1))
            else:
                rf_size_i = i*layers*(kernel_size-1)+1
            new_dilation = 1
            
            for j in range(1, layers+1):
                if dilation_exponential > 1:
                    rf_size_j = int(rf_size_i + (kernel_size-1)*(dilation_exponential**j-1)/(dilation_exponential-1))
                else:
                    rf_size_j = rf_size_i+j*(kernel_size-1)

                self.filter_convs.append(dilated_inception(residual_channels, conv_channels, dilation_factor=new_dilation))
                self.gate_convs.append(dilated_inception(residual_channels, conv_channels, dilation_factor=new_dilation))
                self.residual_convs.append(nn.Conv2d(in_channels=conv_channels, out_channels=residual_channels, kernel_size=(1, 1)))
                
                if self.seq_length > self.receptive_field:
                    self.skip_convs.append(nn.Conv2d(in_channels=conv_channels, out_channels=skip_channels, kernel_size=(1, self.seq_length-rf_size_j+1)))
                else:
                    self.skip_convs.append(nn.Conv2d(in_channels=conv_channels, out_channels=skip_channels, kernel_size=(1, self.receptive_field-rf_size_j+1)))

                if self.gcn_true:
                    self.gconv1.append(BatchGraphMixProp(conv_channels, residual_channels, gcn_depth, dropout, propalpha))
                    self.gconv2.append(BatchGraphMixProp(conv_channels, residual_channels, gcn_depth, dropout, propalpha))

                if self.seq_length > self.receptive_field:
                    self.norm.append(LayerNorm((residual_channels, num_nodes, self.seq_length - rf_size_j + 1), elementwise_affine=layer_norm_affline))
                else:
                    self.norm.append(LayerNorm((residual_channels, num_nodes, self.receptive_field - rf_size_j + 1), elementwise_affine=layer_norm_affline))

                new_dilation *= dilation_exponential

        # 输出层
        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels, out_channels=end_channels, kernel_size=(1,1), bias=True)
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.adaptive_max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.output_head = nn.Sequential(
            nn.Linear(end_channels * 2, end_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(end_channels, out_dim) # [修复] 使用 out_dim
        )

        if self.seq_length > self.receptive_field:
            self.skip0 = nn.Conv2d(in_channels=in_dim, out_channels=skip_channels, kernel_size=(1, self.seq_length), bias=True)
            self.skipE = nn.Conv2d(in_channels=residual_channels, out_channels=skip_channels, kernel_size=(1, self.seq_length-self.receptive_field+1), bias=True)
        else:
            self.skip0 = nn.Conv2d(in_channels=in_dim, out_channels=skip_channels, kernel_size=(1, self.receptive_field), bias=True)
            self.skipE = nn.Conv2d(in_channels=residual_channels, out_channels=skip_channels, kernel_size=(1, 1), bias=True)

    def _normalize_adj(self, adj):
            """
            辅助函数：针对 (Batch, N, N) 的动态图进行归一化
            公式: D^{-1} * (A + I)
            """
            batch_size, num_nodes, _ = adj.shape
            device = adj.device
            
            # 1. 添加自环 (In-place 操作节省显存，但要注意不要改变原 adj 用于其他用途)
            # 这里为了安全使用 clone，或者确保 adj 后续不再使用原始值
            adj = adj + torch.eye(num_nodes, device=device).unsqueeze(0)
            
            # 2. 计算度矩阵 (Row Sum)
            d = adj.sum(2) # (Batch, N)
            
            # 3. 避免除以 0
            d_inv = 1.0 / (d + 1e-5)
            
            # 4. 广播乘法: (Batch, N, N) * (Batch, N, 1)
            # 对应 D^{-1} * A
            norm_adj = adj * d_inv.unsqueeze(2)
            
            return norm_adj

    def forward(self, input, idx=None):
        seq_len = input.size(3)
        assert seq_len == self.seq_length, 'input sequence length error'

        if self.seq_length < self.receptive_field:
            input = nn.functional.pad(input,(self.receptive_field-self.seq_length,0,0,0))

        # ---------------------------------------------------------
        # 1. 动态图生成与预处理 (Pre-computation)
        # ---------------------------------------------------------
        if self.gcn_true:
            if self.buildA_true:
                # 生成原始权重图 (Batch, N, N)
                adp, weights, att_context, query, pos, neg = self.gc(input)
                
                # [优化点] 在循环外预先计算归一化矩阵
                # 1. 正向图归一化 (用于 gconv1)
                norm_adp = self._normalize_adj(adp)
                
                # 2. 反向图归一化 (用于 gconv2)
                # 注意：必须先转置再归一化，因为 D_out(A^T) != (D_out(A))^T
                norm_adp_T = self._normalize_adj(adp.transpose(1, 2))
                
            else:
                # 处理使用预定义静态图的情况 (如果有)
                # 这里假设 DynamicSTGNN 总是 buildA_true=True，否则需要类似处理
                raise ValueError("DynamicSTGNN requires buildA_true=True")

        # ---------------------------------------------------------
        # 2. 网络前向传播
        # ---------------------------------------------------------
        x = self.start_conv(input)
        skip = self.skip0(F.dropout(input, self.dropout, training=self.training))
        
        for i in range(self.layers):
            residual = x
            # TCN 部分
            filter = self.filter_convs[i](x)
            filter = torch.tanh(filter)
            gate = self.gate_convs[i](x)
            gate = torch.sigmoid(gate)
            x = filter * gate
            x = F.dropout(x, self.dropout, training=self.training)
            s = x
            s = self.skip_convs[i](s)
            skip = s + skip
            
            # GCN 部分
            if self.gcn_true:
                # [优化点] 直接传入预计算好的归一化矩阵
                # gconv1 使用正向归一化图，gconv2 使用反向归一化图
                x = self.gconv1[i](x, norm_adp) + self.gconv2[i](x, norm_adp_T)
            else:
                x = self.residual_convs[i](x)

            x = x + residual[:, :, :, -x.size(3):]
            if idx is None:
                x = self.norm[i](x, self.idx)
            else:
                x = self.norm[i](x, idx)

        skip = self.skipE(x) + skip
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x_avg = self.adaptive_avg_pool(x)
        x_max = self.adaptive_max_pool(x)
        x_avg = x_avg.view(x_avg.size(0), -1)
        x_max = x_max.view(x_max.size(0), -1)
        x_cat = torch.cat([x_avg, x_max], dim=1)
        output = self.output_head(x_cat)

        # [核心修正] 根据训练/测试模式返回不同的值
        if self.training:
            # 训练时返回 Output 和 Loss 组件
            return output, query, pos, neg
        else:
            # 测试时返回 Output 和 解释性组件 (adj, attention)
            return output, adp, att_context

# =============================================================
# 实例化测试代码 (直接运行此文件)
# =============================================================
if __name__ == "__main__":
    print("-" * 30)
    print("开始测试 DynamicSTGNN 实例化与前向传播...")
    print("-" * 30)
    
    # 1. 模拟环境设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"运行设备: {device}")
    
    # 假设参数
    num_nodes = 20
    seq_length = 50
    in_dim = 2
    batch_size = 4
    num_matrices = 5
    
    # 模拟先验矩阵
    predefined_matrices = torch.randn(num_matrices, num_nodes, num_nodes).to(device)
    
    try:
        # 2. 实例化模型
        model = DynamicSTGNN(
            gcn_true=True, 
            buildA_true=True, 
            gcn_depth=2, 
            num_nodes=num_nodes, 
            device=device, 
            predefined_matrices=predefined_matrices,
            seq_length=seq_length,
            in_dim=in_dim,
            dropout=0.3,
            layers=3
        ).to(device)
        print("✅ 模型实例化成功")
        
        # 3. 构造虚拟数据 (Batch, In, Node, Time)
        x = torch.randn(batch_size, in_dim, num_nodes, seq_length).to(device)
        
        # 4. 测试训练模式 (应返回 4 个值)
        model.train()
        output, query, pos, neg = model(x)
        print(f"✅ 训练模式通过 | 输出形状: {output.shape} (预期 B, 1)")
        
        # 简单计算一下 Loss 确保形状对齐
        triplet_loss = nn.TripletMarginLoss()(query, pos, neg)
        print(f"   辅助 Loss 计算正常: {triplet_loss.item():.4f}")

        # 5. 测试评估模式 (应返回 3 个值)
        model.eval()
        with torch.no_grad():
            output_eval, adj, att = model(x)
        print(f"✅ 评估模式通过 | 动态图形状: {adj.shape} (预期 B, N, N)")
        print(f"               | 解释性向量形状: {att.shape} (预期 B, Mem_Num)")

        print("-" * 30)
        print("🎉 测试完成，网络可以正常跑通！")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
