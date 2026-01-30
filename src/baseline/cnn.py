import torch
import torch.nn as nn

class CNNRegressor(nn.Module):
    """
    用于 sEMG 回归任务的标准 1D CNN 模型。
    特点：使用 Conv1d 提取特征，MaxPool 降采样，最后使用 Global Pooling 适应不同长度输入。
    """
    def __init__(self, input_channels, output_dim, hidden_channels=[128, 256, 512], kernel_size=3, dropout=0.3):
        super(CNNRegressor, self).__init__()
        
        layers = []
        in_c = input_channels
        
        # 1. 构建卷积特征提取块
        for out_c in hidden_channels:
            layers.append(nn.Sequential(
                # 卷积层
                nn.Conv1d(in_c, out_c, kernel_size=kernel_size, padding=kernel_size//2),
                # 批归一化 (加速收敛，对 sEMG 这种幅度变化大的信号很有用)
                nn.BatchNorm1d(out_c),
                # 激活函数
                nn.ReLU(),
                # 最大池化 (降低时间维度，提取显著特征)
                nn.MaxPool1d(kernel_size=2, stride=2),
                # Dropout
                nn.Dropout(dropout)
            ))
            in_c = out_c
            
        self.feature_extractor = nn.Sequential(*layers)
        
        # 2. 全局池化层 (Global Average Pooling)
        # 将时间维度压缩为 1，无论输入多长，输出都是 [Batch, Last_Hidden_Channel, 1]
        # 这避免了需要手动计算 Linear 层输入大小的麻烦
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        
        # 3. 回归头 (MLP)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_channels[-1], 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        # x input shape: [Batch, Input_Channels, Seq_Len]
        # 注意：如果是 [Batch, Seq_Len, Input_Channels]，需要先 permute
        
        # 提取特征
        features = self.feature_extractor(x)  # Out: [Batch, 256, Reduced_Len]
        
        # 全局池化
        pooled = self.adaptive_pool(features) # Out: [Batch, 256, 1]
        
        # 展平
        pooled = pooled.view(pooled.size(0), -1) # Out: [Batch, 256]
        
        # 回归预测
        output = self.regressor(pooled)      # Out: [Batch, Output_Dim]
        
        return output

# ==========================================
# 示例用法
# ==========================================
if __name__ == "__main__":
    # 假设参数
    batch_size = 32
    input_channels = 11    # 8 块肌肉
    seq_length = 200      # 200ms 数据
    output_dim = 1        # 预测关节角度
    
    # 定义模型：3层卷积，通道数逐渐增加
    model = CNNRegressor(
        input_channels=input_channels, 
        output_dim=output_dim,
        hidden_channels=[64, 128, 256], # 逐渐增加通道数是 CNN 的经典设计
        kernel_size=3,
        dropout=0.2
    )
    
    # 输入数据 (注意维度顺序)
    # CNN 需要 [Batch, Channels, Time]
    dummy_input = torch.randn(batch_size, input_channels, seq_length)
    
    # 前向传播
    output = model(dummy_input)
    
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    
    # 打印参数量
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")