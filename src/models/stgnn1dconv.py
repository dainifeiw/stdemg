from .layers import *
from .generator import *
import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicSTGNN(nn.Module):
    """
    支持动态图结构的 STGNN 修复版。
    """
    def __init__(self, gcn_true, buildA_true, gcn_depth, num_nodes, device, 
                 predefined_matrices, # 必须参数
                 dropout=0.5, subgraph_size=20, node_dim=40, dilation_exponential=1, 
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
            self.gc = DynamicAdjacencyGenerator1D(
                predefined_matrices=predefined_matrices,
                num_nodes=num_nodes,
                time_steps=seq_length,
                hidden_dim=hidden_dim,
                dropout=dropout # [修改] 传入 dropout 参数
            )
            
            # [双重保险] 再次强制初始化 Bias 为 0
            if hasattr(self.gc, 'mlp') and isinstance(self.gc.mlp[-1], nn.Linear):
                nn.init.zeros_(self.gc.mlp[-1].bias)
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

        # 构建层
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

                # 使用 BatchGraphMixProp (支持 Batch 维度)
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

    def forward(self, input, idx=None):
        seq_len = input.size(3)
        assert seq_len == self.seq_length, 'input sequence length not equal to preset sequence length'

        if self.seq_length < self.receptive_field:
            input = nn.functional.pad(input,(self.receptive_field-self.seq_length,0,0,0))

        # 3. 动态图生成
        if self.gcn_true:
            if self.buildA_true:
                # 传入 input，生成 (Batch, N, N)
                adp, weights = self.gc(input)
            else:
                raise ValueError("DynamicSTGNN requires buildA_true=True")

        x = self.start_conv(input)
        skip = self.skip0(F.dropout(input, self.dropout, training=self.training))
        
        for i in range(self.layers):
            residual = x
            filter = self.filter_convs[i](x)
            filter = torch.tanh(filter)
            gate = self.gate_convs[i](x)
            gate = torch.sigmoid(gate)
            x = filter * gate
            x = F.dropout(x, self.dropout, training=self.training)
            s = x
            s = self.skip_convs[i](s)
            skip = s + skip
            
            # 4. 动态图卷积
            if self.gcn_true:
                # adp shape: (Batch, N, N)
                adp_T = adp.transpose(1, 2)
                x = self.gconv1[i](x, adp) + self.gconv2[i](x, adp_T)
            else:
                x = self.residual_convs[i](x)

            x = x + residual[:, :, :, -x.size(3):]
            if idx is None:
                x = self.norm[i](x, self.idx)
            else:
                x = self.norm[i](x, idx)

        skip = self.skipE(x) + skip
        x = F.relu(skip)
        
        # 输出层
        x = F.relu(self.end_conv_1(x))
        x_avg = self.adaptive_avg_pool(x)
        x_max = self.adaptive_max_pool(x)
        x_avg = x_avg.view(x_avg.size(0), -1)
        x_max = x_max.view(x_max.size(0), -1)
        x_cat = torch.cat([x_avg, x_max], dim=1)
        x = self.output_head(x_cat)

        if self.training:
            return x
        else:
            return x, adp
