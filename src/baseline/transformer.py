import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    标准的正弦位置编码。
    用于给 Transformer 提供序列的时间顺序信息。
    """
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 注册为 buffer (不是可训练参数，但在 state_dict 中)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [Batch, Seq_Len, d_model]
        # 添加位置编码并应用 Dropout
        x = x + self.pe[:x.size(1), :]
        return self.dropout(x)

class TransformerRegressor(nn.Module):
    """
    用于 sEMG 回归的 Transformer Encoder 模型。
    """
    def __init__(self, input_dim, output_dim, d_model=512, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.1):
        """
        参数:
            input_dim: 输入特征维度 (sEMG 通道数)
            output_dim: 输出维度 (关节角度)
            d_model: Transformer 内部特征维度 (通常比 input_dim 大)
            nhead: 多头注意力的头数 (必须能被 d_model 整除)
            num_layers: EncoderLayer 的层数
            dim_feedforward: FFN 中间层的维度
        """
        super(TransformerRegressor, self).__init__()
        
        # 1. 线性映射层：将原始输入维度映射到 d_model
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # 2. 位置编码
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        # 3. Transformer Encoder
        # batch_first=True 使得输入输出格式为 [Batch, Seq, Feature]
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        # 4. 回归头
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, output_dim)
        )

    def forward(self, x):
        # x input: [Batch, Seq_Len, Input_Dim] (与 LSTM 一致)
        
        # 投影到 d_model 维度
        x = self.input_projection(x)  # [Batch, Seq, d_model]
        
        # 加上位置编码
        x = self.pos_encoder(x)
        
        # 通过 Transformer Encoder
        # output: [Batch, Seq, d_model]
        output = self.transformer_encoder(x)
        
        # 聚合策略 (Pooling)
        # 策略 A: 取最后一个时间步 (类似 LSTM) -> 适合实时性要求高
        # representation = output[:, -1, :] 
        
        # 策略 B: 全局平均池化 (Mean Pooling) -> 对抗噪声更鲁棒，sEMG 常用
        representation = output.mean(dim=1) # [Batch, d_model]
        
        # 回归预测
        prediction = self.decoder(representation) # [Batch, Output_Dim]
        
        return prediction

# ==========================================
# 示例用法
# ==========================================
if __name__ == "__main__":
    # 参数配置
    batch_size = 32
    input_channels = 11    # 8 块肌肉
    seq_length = 200      # 窗口长度
    output_dim = 1        # 关节角度
    
    # Transformer 超参数
    d_model = 512          # 内部维度，建议设为 64 或 128
    nhead = 4             # 头数，64/4=16，必须整除
    num_layers = 3        # 层数
    
    model = TransformerRegressor(input_channels, output_dim, d_model, nhead, num_layers)
    
    # 创建输入数据
    # 注意：Transformer (batch_first=True) 接受 [Batch, Time, Feature]
    # 这一点与 LSTM 一样，但与 TCN/CNN 不同
    dummy_input = torch.randn(batch_size, seq_length, input_channels)
    
    output = model(dummy_input)
    
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    
    # 打印参数量
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")