import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

class Chomp1d(nn.Module):
    """
    用于裁剪卷积输出右侧多余的 padding，保证因果性（Causal Convolution）。
    这样 t时刻的输出只取决于 t时刻及之前的输入。
    """
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        # 裁剪掉最后 chomp_size 个时间步
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    """
    TCN 的基本残差块。
    包含两个 dilated convolution 层，每个卷积后接 Chomp, ReLU, Dropout。
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        
        # 第一个卷积层
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        # 第二个卷积层
        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # 顺序连接
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        # 残差连接时的下采样（如果输入输出通道数不一致）
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TemporalConvNet(nn.Module):
    """
    TCN 主干网络，由多个 TemporalBlock 堆叠而成。
    """
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i  # 膨胀系数随层数指数增加：1, 2, 4, 8...
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            # 计算 padding 以保持输入输出长度一致（在 Chomp 之前）
            # padding = (kernel_size - 1) * dilation
            padding = (kernel_size - 1) * dilation_size
            
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=padding, dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class TCNRegressor(nn.Module):
    """
    用于 sEMG 回归任务的完整 TCN 模型。
    输入形状: (Batch, Input_Channels, Seq_Len)
    输出形状: (Batch, Output_Dim) -> 预测窗口最后一个时间点的值
    """
    def __init__(self, input_channels, output_dim, num_channels, kernel_size, dropout):
        super(TCNRegressor, self).__init__()
        
        # TCN 特征提取器
        self.tcn = TemporalConvNet(input_channels, num_channels, kernel_size=kernel_size, dropout=dropout)
        
        # 回归头：将 TCN 最后一个时间步的特征映射到输出维度
        self.linear = nn.Linear(num_channels[-1], output_dim)

    def forward(self, x):
        # x: [Batch, Input_Channels, Seq_Len]
        
        # 通过 TCN 提取特征
        y = self.tcn(x)  # 输出形状: [Batch, Channel_List[-1], Seq_Len]
        
        # 取最后一个时间步的特征进行预测 (Many-to-One)
        # 如果你需要 Sequence-to-Sequence (预测每个时间步)，请注释掉下面这行并修改 linear 层的维度处理
        y = y[:, :, -1]  # 输出形状: [Batch, Channel_List[-1]]
        
        # 全连接层回归
        output = self.linear(y) # 输出形状: [Batch, Output_Dim]
        
        return output

# ==========================================
# 示例用法
# ==========================================
if __name__ == "__main__":
    # 假设参数
    batch_size = 32
    input_channels = 11    # 比如 8 块肌肉
    seq_length = 200      # 时间窗口长度
    output_dim = 1        # 预测 1 个关节角度
    
    # TCN 超参数配置
    # num_channels 定义了网络的深度和每层的宽度
    # 这里定义了 5 层，通道数分别为 32, 32, 64, 64
    channel_sizes = [32, 64, 128, 256, 512] 
    kernel_size = 7       # 卷积核大小
    dropout = 0.2
    
    # 实例化模型
    model = TCNRegressor(input_channels, output_dim, channel_sizes, kernel_size, dropout)
    
    # 打印模型结构（可选）
    # print(model)
    
    # 创建虚构输入数据 (Batch, Channels, Time)
    dummy_input = torch.randn(batch_size, input_channels, seq_length)
    
    # 前向传播
    output = model(dummy_input)
    
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}") # 预期: [32, 1]

     # 打印参数量
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")