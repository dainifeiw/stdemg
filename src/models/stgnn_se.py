import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import *
from .generator import *

class DynamicSTGNN_Ultimate(nn.Module):
    def __init__(self, gcn_true, buildA_true, gcn_depth, num_nodes, device, 
                 predefined_matrices, 
                 tcn_per_gcn=2, # [优化点1] 多层 TCN 堆叠
                 dropout=0.5, subgraph_size=20, node_dim=40, dilation_exponential=1, 
                 conv_channels=32, residual_channels=32, skip_channels=64, end_channels=128, 
                 seq_length=200, in_dim=1, out_dim=12, layers=3, propalpha=0.05, tanhalpha=3, 
                 layer_norm_affline=True, hidden_dim=64):
        
        super(DynamicSTGNN_Ultimate, self).__init__()
        self.gcn_true = gcn_true
        self.buildA_true = buildA_true
        self.num_nodes = num_nodes
        self.dropout = dropout
        self.seq_length = seq_length
        self.layers = layers
        self.tcn_per_gcn = tcn_per_gcn
        self.total_tcn_layers = layers * tcn_per_gcn
        
        self.idx = torch.arange(self.num_nodes).to(device)
        
        # Ensure subgraph_size does not exceed num_nodes
        if subgraph_size > num_nodes:
            subgraph_size = num_nodes
        
        # 1. 动态图生成器 (不变)
        if buildA_true:
            self.gc = DynamicAdjacencyGenerator1D(predefined_matrices, num_nodes, seq_length, hidden_dim, dropout)
            if hasattr(self.gc, 'mlp') and isinstance(self.gc.mlp[-1], nn.Linear):
                nn.init.zeros_(self.gc.mlp[-1].bias)
        else:
            self.gc = None

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.se_layers = nn.ModuleList() # [优化点3] SE 模块列表
        
        self.gconv1 = nn.ModuleList()
        self.gconv2 = nn.ModuleList()
        self.norm = nn.ModuleList()
        
        self.start_conv = nn.Conv2d(in_channels=in_dim, out_channels=residual_channels, kernel_size=(1, 1))

        # 感受野计算 (基于 total_tcn_layers)
        kernel_size = 7 
        if dilation_exponential > 1:
            self.receptive_field = int(1+(kernel_size-1)*(dilation_exponential**self.total_tcn_layers-1)/(dilation_exponential-1))
        else:
            self.receptive_field = self.total_tcn_layers*(kernel_size-1) + 1
            
        print(f"Structure: {layers} GCN Blocks x {tcn_per_gcn} TCNs. Total RF: {self.receptive_field}")

        # --- 构建网络 ---
        current_dilation = 1
        for i in range(self.total_tcn_layers):
            # [优化点2] 使用 dilated_inception_ds (深度可分离)
            self.filter_convs.append(dilated_inception_ds(residual_channels, conv_channels, dilation_factor=current_dilation))
            self.gate_convs.append(dilated_inception_ds(residual_channels, conv_channels, dilation_factor=current_dilation))
            
            # [优化点3] 添加 SE 模块 (处理 conv_channels 维度的特征)
            self.se_layers.append(SELayer(conv_channels, reduction=4)) # EMG通道少，reduction设小点

            self.residual_convs.append(nn.Conv2d(in_channels=conv_channels, out_channels=residual_channels, kernel_size=(1, 1)))
            self.skip_convs.append(nn.Conv2d(in_channels=conv_channels, out_channels=skip_channels, kernel_size=(1, 1)))

            current_dilation *= dilation_exponential

        for i in range(layers):
            if self.gcn_true:
                self.gconv1.append(BatchGraphMixProp(conv_channels, residual_channels, gcn_depth, dropout, propalpha))
                self.gconv2.append(BatchGraphMixProp(conv_channels, residual_channels, gcn_depth, dropout, propalpha))
            # 注意: 如果 seq_len 变化，LayerNorm 的 shape 定义可能会报错，建议这里用 InstanceNorm2d 替代
            # self.norm.append(nn.LayerNorm(...)) 
            # 针对 EMG 的优化：使用 InstanceNorm 归一化幅度
            self.norm.append(nn.InstanceNorm2d(residual_channels, affine=True))

        # 输出层 (不变)
        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels, out_channels=end_channels, kernel_size=(1,1), bias=True)
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        # [补充] 缺失的 adaptive_max_pool
        self.adaptive_max_pool = nn.AdaptiveMaxPool2d((1, 1)) 
        
        self.output_head = nn.Sequential(
            nn.Linear(end_channels * 2, end_channels), # [修复] 因为要cat(avg, max)，输入是 end_channels * 2
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(end_channels, out_dim) # 根据你的任务修改 output dim
        )
        self.skip0 = nn.Conv2d(in_channels=in_dim, out_channels=skip_channels, kernel_size=(1, 1), bias=True)
        self.skipE = nn.Conv2d(in_channels=residual_channels, out_channels=skip_channels, kernel_size=(1, 1), bias=True)

    def forward(self, input, idx=None):
        if self.seq_length < self.receptive_field:
            input = nn.functional.pad(input,(self.receptive_field-self.seq_length,0,0,0))
            
        if self.gcn_true and self.buildA_true:
            adp, weights = self.gc(input)
        
        x = self.start_conv(input)
        skip = self.skip0(F.dropout(input, self.dropout, training=self.training))
        skip = skip[..., -x.size(3):] # 对齐

        tcn_counter = 0 
        
        for i in range(self.layers): # GCN 循环
            for j in range(self.tcn_per_gcn): # TCN 循环
                residual = x
                
                # 1. TCN (DSConv)
                filter = self.filter_convs[tcn_counter](x)
                filter = torch.tanh(filter)
                gate = self.gate_convs[tcn_counter](x)
                gate = torch.sigmoid(gate)
                x = filter * gate
                
                # 2. SE Block (核心插入点)
                # 在门控后、Dropout前，对特征进行重加权
                x = self.se_layers[tcn_counter](x)
                
                x = F.dropout(x, self.dropout, training=self.training)
                
                s = x
                s = self.skip_convs[tcn_counter](s)
                skip = s[..., -skip.size(3):] + skip[..., -s.size(3):]
                
                x = self.residual_convs[tcn_counter](x)
                x = x + residual[:, :, :, -x.size(3):]
                
                tcn_counter += 1

            if self.gcn_true:
                adp_T = adp.transpose(1, 2)
                x = self.gconv1[i](x, adp) + self.gconv2[i](x, adp_T)
            
            # Instance Norm 不需要 idx
            x = self.norm[i](x)

        skip = self.skipE(x)[..., -skip.size(3):] + skip[..., -x.size(3):]
        x = F.relu(skip)
        
        x = F.relu(self.end_conv_1(x))
        x_avg = self.adaptive_avg_pool(x)
        # [补充] 计算 Max Pool 并拼接
        x_max = self.adaptive_max_pool(x)
        
        x_avg = x_avg.view(x.size(0), -1)
        x_max = x_max.view(x.size(0), -1)
        x = torch.cat([x_avg, x_max], dim=1) # (Batch, end_channels*2)
        
        x = self.output_head(x)
        
        if self.training:
            return x
        else:
            return (x, adp) if (self.gcn_true and self.buildA_true) else x
        
