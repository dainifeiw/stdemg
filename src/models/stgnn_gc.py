from .layers import *
from .generator import graph_constructor
import torch
import torch.nn as nn
import torch.nn.functional as F

class stgnn(nn.Module):
    def __init__(self, gcn_true, buildA_true, gcn_depth, num_nodes, device, predefined_A=None, static_feat=None, dropout=0.5, subgraph_size=20, node_dim=40, dilation_exponential=1, conv_channels=32, residual_channels=32, skip_channels=64, end_channels=128, seq_length=12, in_dim=2, out_dim=12, layers=3, propalpha=0.05, tanhalpha=3, layer_norm_affline=True):
        super(stgnn, self).__init__()
        self.gcn_true = gcn_true
        self.buildA_true = buildA_true
        self.num_nodes = num_nodes
        self.dropout = dropout
        self.predefined_A = predefined_A
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.gconv1 = nn.ModuleList()
        self.gconv2 = nn.ModuleList()
        self.norm = nn.ModuleList()
        self.start_conv = nn.Conv2d(in_channels=in_dim,
                                    out_channels=residual_channels,
                                    kernel_size=(1, 1))
        
        # Ensure subgraph_size does not exceed num_nodes
        if subgraph_size > num_nodes:
            subgraph_size = num_nodes

        self.gc = graph_constructor(num_nodes, subgraph_size, node_dim, device, alpha=tanhalpha, static_feat=static_feat)

        self.seq_length = seq_length
        kernel_size = 7
        if dilation_exponential>1:
            self.receptive_field = int(1+(kernel_size-1)*(dilation_exponential**layers-1)/(dilation_exponential-1))
        else:
            self.receptive_field = layers*(kernel_size-1) + 1

        for i in range(1):
            if dilation_exponential>1:
                rf_size_i = int(1 + i*(kernel_size-1)*(dilation_exponential**layers-1)/(dilation_exponential-1))
            else:
                rf_size_i = i*layers*(kernel_size-1)+1
            new_dilation = 1
            for j in range(1,layers+1):
                if dilation_exponential > 1:
                    rf_size_j = int(rf_size_i + (kernel_size-1)*(dilation_exponential**j-1)/(dilation_exponential-1))
                else:
                    rf_size_j = rf_size_i+j*(kernel_size-1)

                self.filter_convs.append(dilated_inception(residual_channels, conv_channels, dilation_factor=new_dilation))
                self.gate_convs.append(dilated_inception(residual_channels, conv_channels, dilation_factor=new_dilation))
                self.residual_convs.append(nn.Conv2d(in_channels=conv_channels,
                                                    out_channels=residual_channels,
                                                 kernel_size=(1, 1)))
                if self.seq_length>self.receptive_field:
                    self.skip_convs.append(nn.Conv2d(in_channels=conv_channels,
                                                    out_channels=skip_channels,
                                                    kernel_size=(1, self.seq_length-rf_size_j+1)))
                else:
                    self.skip_convs.append(nn.Conv2d(in_channels=conv_channels,
                                                    out_channels=skip_channels,
                                                    kernel_size=(1, self.receptive_field-rf_size_j+1)))

                if self.gcn_true:
                    self.gconv1.append(mixprop(conv_channels, residual_channels, gcn_depth, dropout, propalpha))
                    self.gconv2.append(mixprop(conv_channels, residual_channels, gcn_depth, dropout, propalpha))

                if self.seq_length>self.receptive_field:
                    self.norm.append(LayerNorm((residual_channels, num_nodes, self.seq_length - rf_size_j + 1),elementwise_affine=layer_norm_affline))
                else:
                    self.norm.append(LayerNorm((residual_channels, num_nodes, self.receptive_field - rf_size_j + 1),elementwise_affine=layer_norm_affline))

                new_dilation *= dilation_exponential

        self.layers = layers
        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                             out_channels=end_channels,
                                             kernel_size=(1,1),
                                             bias=True)
        
        # --- 修改开始: 替换原有的 end_conv_2 为新的输出头 ---
        
        # 移除原有的 end_conv_2 (原本用于输出 (b, out_dim, n, 1))
        # self.end_conv_2 = nn.Conv2d(...) 
        
        # 添加自适应池化层，将任意大小的 (N, L) 压缩为 (1, 1)
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.adaptive_max_pool = nn.AdaptiveMaxPool2d((1, 1))
        
        # 添加 MLP 头，接收 Avg 和 Max 的拼接向量 (维度翻倍)
        self.output_head = nn.Sequential(
            nn.Linear(end_channels * 2, end_channels), # 融合层
            nn.ReLU(),
            nn.Dropout(p=dropout), # 可选，增加鲁棒性
            nn.Linear(end_channels, out_dim) # 输出层，最终得到 (b, out_dim)
        )
        # --- 修改结束 ---

        if self.seq_length > self.receptive_field:
            self.skip0 = nn.Conv2d(in_channels=in_dim, out_channels=skip_channels, kernel_size=(1, self.seq_length), bias=True)
            self.skipE = nn.Conv2d(in_channels=residual_channels, out_channels=skip_channels, kernel_size=(1, self.seq_length-self.receptive_field+1), bias=True)

        else:
            self.skip0 = nn.Conv2d(in_channels=in_dim, out_channels=skip_channels, kernel_size=(1, self.receptive_field), bias=True)
            self.skipE = nn.Conv2d(in_channels=residual_channels, out_channels=skip_channels, kernel_size=(1, 1), bias=True)


        self.idx = torch.arange(self.num_nodes).to(device)


    def forward(self, input, idx=None):
        seq_len = input.size(3)
        assert seq_len==self.seq_length, 'input sequence length not equal to preset sequence length'

        if self.seq_length<self.receptive_field:
            input = nn.functional.pad(input,(self.receptive_field-self.seq_length,0,0,0))

        if self.gcn_true:
            if self.buildA_true:
                if idx is None:
                    adp = self.gc(self.idx)
                else:
                    adp = self.gc(idx)
            else:
                adp = self.predefined_A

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
            if self.gcn_true:
                x = self.gconv1[i](x, adp) + self.gconv2[i](x, adp.transpose(1,0))
            else:
                x = self.residual_convs[i](x)

            x = x + residual[:, :, :, -x.size(3):]
            if idx is None:
                x = self.norm[i](x,self.idx)
            else:
                x = self.norm[i](x,idx)

        skip = self.skipE(x) + skip
        x = F.relu(skip)
        
        # --- 修改开始: 前向传播中的新输出逻辑 ---
        
        # 1. 映射到高维特征空间
        x = F.relu(self.end_conv_1(x)) # Output shape: (Batch, end_channels, Nodes, Seq_len)
        
        # 2. 全局池化 (Global Pooling)
        # 同时利用平均池化和最大池化来捕获不同层面的特征
        x_avg = self.adaptive_avg_pool(x) # (Batch, end_channels, 1, 1)
        x_max = self.adaptive_max_pool(x) # (Batch, end_channels, 1, 1)
        
        # 3. 展平并拼接
        x_avg = x_avg.view(x_avg.size(0), -1) # (Batch, end_channels)
        x_max = x_max.view(x_max.size(0), -1) # (Batch, end_channels)
        x_cat = torch.cat([x_avg, x_max], dim=1) # (Batch, end_channels * 2)
        
        # 4. 通过 MLP 得到最终输出 (Batch, 1)
        x = self.output_head(x_cat)
        
        # --- 修改结束 ---

        if self.training:
            return x
        else:
            return x, adp


def main():
    # -------------------------------------------------------------------------
    # 1. 环境与参数设置
    # -------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在使用设备: {device}")

    # 定义超参数 (模拟 run.py 中的典型配置)
    batch_size = 32
    num_nodes = 20       # 传感器节点数量
    seq_length = 12      # 时间序列长度
    in_dim = 2           # 输入特征维度
    
    # STGNN 模型参数
    model_config = {
        'gcn_true': True,
        'buildA_true': True,
        'gcn_depth': 2,
        'num_nodes': num_nodes,
        'device': device,
        'predefined_A': None,
        'static_feat': None,
        'dropout': 0.3,
        'subgraph_size': 5,
        'node_dim': 40,
        'dilation_exponential': 1,
        # [修改说明] 这里可以直接调整卷积通道数 (模型宽度)
        'conv_channels': 32,      # 卷积层输出通道
        'residual_channels': 32,  # 残差连接通道
        'skip_channels': 64,      # 跳跃连接通道 (通常为 conv 的 2 倍)
        'end_channels': 128,      # 输出层前的隐藏层通道 (通常为 conv 的 4 倍)
        'seq_length': seq_length,
        'in_dim': in_dim,
        'out_dim': 1,        # 占位符，虽然我们在修改版中强制输出了 (b,1)，但构造函数参数仍需保留
        'layers': 3,
        'propalpha': 0.05,
        'tanhalpha': 3,
        'layer_norm_affline': True
    }

    # -------------------------------------------------------------------------
    # 2. 实例化模型
    # -------------------------------------------------------------------------
    print("正在初始化 STGNN 模型...")
    try:
        model = stgnn(**model_config)
        model.to(device)
        print("✅ 模型初始化成功。")
    except Exception as e:
        print(f"❌ 模型初始化失败: {e}")
        return

    # 打印模型参数量（可选）
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数量: {total_params}")

    # -------------------------------------------------------------------------
    # 3. 生成虚拟输入数据
    # -------------------------------------------------------------------------
    # 输入格式通常为: (Batch, In_Dim, Num_Nodes, Seq_Len)
    dummy_input = torch.randn(batch_size, in_dim, num_nodes, seq_length).to(device)
    print(f"生成的虚拟输入形状: {dummy_input.shape}")

    # -------------------------------------------------------------------------
    # 4. 执行前向传播测试
    # -------------------------------------------------------------------------
    print("开始前向传播测试 (Forward Pass)...")
    
    # 测试 Evaluation 模式 (返回 output, adp)
    model.eval()
    with torch.no_grad():
        try:
            output_eval, adp = model(dummy_input)
            print(f"Eval模式输出形状: {output_eval.shape}")
        except Exception as e:
            print(f"❌ Eval模式运行出错: {e}")
            return

    # 测试 Training 模式 (只返回 output)
    model.train()
    try:
        output_train = model(dummy_input)
        print(f"Train模式输出形状: {output_train.shape}")
    except Exception as e:
        print(f"❌ Train模式运行出错: {e}")
        return

    # -------------------------------------------------------------------------
    # 5. 验证结果
    # -------------------------------------------------------------------------
    expected_shape = (batch_size, 1)
    
    if output_eval.shape == expected_shape and output_train.shape == expected_shape:
        print("\n" + "="*40)
        print("✅ 测试通过！")
        print(f"输出形状符合预期: {expected_shape}")
        print("="*40)
    else:
        print("\n" + "="*40)
        print("❌ 测试失败！")
        print(f"期望形状: {expected_shape}")
        print(f"实际形状: {output_eval.shape}")
        print("="*40)

if __name__ == "__main__":
    main()
