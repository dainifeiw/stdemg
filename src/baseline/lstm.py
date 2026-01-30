import torch
import torch.nn as nn

class LSTMRegressor(nn.Module):
    """
    用于 sEMG 回归任务的标准 LSTM 模型。
    结构: LSTM Layers -> Fully Connected Layer
    """
    def __init__(self, input_size, hidden_size, num_layers, output_dim, dropout=0.2):
        """
        参数:
            input_size (int): 输入特征维度 (即 sEMG 通道数)
            hidden_size (int): LSTM 隐藏层单元数
            num_layers (int): LSTM 堆叠层数
            output_dim (int): 输出维度 (例如关节角度数量)
            dropout (float): Dropout 概率 (仅当 num_layers > 1 时有效)
        """
        super(LSTMRegressor, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # 定义 LSTM 层
        # batch_first=True: 输入格式为 (batch, seq, feature)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 回归头 (全连接层)
        self.fc = nn.Linear(hidden_size, output_dim)
        
    def forward(self, x):
        # x shape: [Batch, Seq_Len, Input_Size]
        
        # LSTM 输出:
        # out: 包含所有时间步的隐藏状态 [Batch, Seq_Len, Hidden_Size]
        # (h_n, c_n): 最后一个时间步的隐藏状态和细胞状态
        out, (h_n, c_n) = self.lstm(x)
        
        # 取最后一个时间步的输出用于回归 (Many-to-One 策略)
        # out[:, -1, :] 形状为 [Batch, Hidden_Size]
        last_time_step_feature = out[:, -1, :]
        
        # 通过全连接层得到预测结果
        prediction = self.fc(last_time_step_feature) # Shape: [Batch, Output_Dim]
        
        return prediction

# ==========================================
# 示例用法
# ==========================================
if __name__ == "__main__":
    # 假设参数
    batch_size = 32
    input_channels = 11    # 8 块肌肉 (Input Size)
    seq_length = 200      # 时间窗口长度
    output_dim = 1        # 预测 1 个关节角度
    
    # LSTM 超参数
    hidden_size = 512     # 隐藏层大小，通常比输入大
    num_layers = 2        # 堆叠 2 层 LSTM
    dropout = 0.2
    
    # 实例化模型
    model = LSTMRegressor(input_channels, hidden_size, num_layers, output_dim, dropout)
    
    # 创建虚构输入数据
    # 注意：LSTM (batch_first=True) 要求的输入是 [Batch, Seq_Len, Features]
    # 这与 TCN/CNN 的 [Batch, Channels, Seq_Len] 不同！
    dummy_input = torch.randn(batch_size, seq_length, input_channels)
    
    # 前向传播
    output = model(dummy_input)
    
    print(f"输入形状: {dummy_input.shape}") # [32, 200, 8]
    print(f"输出形状: {output.shape}")      # [32, 1]
    # 打印参数量
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")