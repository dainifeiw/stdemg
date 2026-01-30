import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNLSTM(nn.Module):
    def __init__(self, input_len, input_channels, output_size, hidden_size, num_layers, dropout=0.3):
        super(CNNLSTM, self).__init__()
        
        # --- CNN 层 (特征提取) ---
        # 输入形状: (Batch, Input_Channels, Length)
        self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm1d(256)
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=512, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm1d(512)
        
        self.dropout = nn.Dropout(dropout)
        
        # --- LSTM 层 (时序建模) ---
        # CNN输出 (Batch, 512, Length)。Permute后变成 (Batch, Length, 512)
        self.lstm = nn.LSTM(input_size=512, 
                            hidden_size=hidden_size,
                            num_layers=num_layers, 
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        
        # --- 自动计算 Flatten 大小 ---
        # 这一步是为了确定 LSTM 输出展平后的维度，连接到全连接层
        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channels, input_len)
            dummy_out = self._forward_features(dummy_input)
            flatten_size = dummy_out.shape[1] 
        
        self.fc1 = nn.Linear(flatten_size, output_size)

    def _forward_features(self, x):
        x = F.selu(self.conv1(x))
        x = self.dropout(x)
        x = self.conv2(x)
        x = F.selu(self.bn1(x))
        x = self.conv3(x)
        x = F.selu(self.bn2(x))
        
        # 维度转换: (Batch, Channels, Length) -> (Batch, Length, Channels)
        # Channels (512) 变为 LSTM 的特征输入
        x = x.permute(0, 2, 1)
        
        x, _ = self.lstm(x)
        
        # 展平: (Batch, Seq_Len * Hidden)
        x = x.contiguous().view(x.shape[0], -1)
        return x

    def forward(self, x):
        # x shape: (Batch, Input_Channels, Length)
        x = self._forward_features(x)
        x = self.fc1(x)
        return x

# ==========================================
# 示例用法
# ==========================================
if __name__ == "__main__":
    # 假设参数
    batch_size = 32
    input_channels = 11    # 11 块肌肉/通道
    seq_length = 200      # 200ms 数据
    output_dim = 1        # 预测关节角度
    
    # 模型超参数
    hidden_size = 512
    num_layers = 3
    dropout = 0.3
    
    # 实例化模型
    model = CNNLSTM(
        input_len=seq_length,
        input_channels=input_channels, 
        output_size=output_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout
    )
    
    # 输入数据 (注意维度顺序)
    # CNN-LSTM 在此实现中需要 [Batch, Channels, Time]
    dummy_input = torch.randn(batch_size, input_channels, seq_length)
    
    # 前向传播
    output = model(dummy_input)
    
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    
    # 打印参数量
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
