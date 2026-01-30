import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock1d(nn.Module):
    """
    ResNet 的基础残差块 (1D 版)
    结构: Conv1d -> BN -> ReLU -> Conv1d -> BN -> Sum -> ReLU
    """
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock1d, self).__init__()
        
        # 第一层卷积
        self.conv1 = nn.Conv1d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        
        # 第二层卷积
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)

        # 快捷连接 (Shortcut/Skip Connection)
        # 如果输入输出维度不一致，或者步长不为1，需要对输入进行变换以匹配维度
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        # 残差相加
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet18Regressor(nn.Module):
    """
    用于 sEMG 回归的 ResNet-18 (1D)
    """
    def __init__(self, input_channels, output_dim):
        super(ResNet18Regressor, self).__init__()
        self.in_planes = 64

        # --- 初始层 (Input Stem) ---
        # 原始 ResNet: 7x7 conv, stride 2, padding 3
        # 针对信号可能不需要这么大的 kernel，但为了保持原汁原味这里保留较大感受野
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # --- 残差层 (4 Stages) ---
        # Layer 1: 64 channels
        self.layer1 = self._make_layer(BasicBlock1d, 64, 2, stride=1)
        # Layer 2: 128 channels, 下采样
        self.layer2 = self._make_layer(BasicBlock1d, 128, 2, stride=2)
        # Layer 3: 256 channels, 下采样
        self.layer3 = self._make_layer(BasicBlock1d, 256, 2, stride=2)
        # Layer 4: 512 channels, 下采样
        self.layer4 = self._make_layer(BasicBlock1d, 512, 2, stride=2)

        # --- 回归头 (Regression Head) ---
        # 自适应平均池化：无论输入多长，都变成 [Batch, 512, 1]
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * BasicBlock1d.expansion, output_dim)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        # x input: [Batch, Channels, Seq_Len]
        
        # Initial Conv
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)

        # Layers
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        # Pooling & Linear
        out = self.avgpool(out)
        out = torch.flatten(out, 1) # [Batch, 512]
        out = self.fc(out)          # [Batch, Output_Dim]
        
        return out

# ==========================================
# 示例用法
# ==========================================
if __name__ == "__main__":
    # 参数配置
    batch_size = 32
    input_channels = 11    # 8 块肌肉
    seq_length = 200      # 200ms 时间窗口
    output_dim = 1        # 关节角度
    
    # 实例化模型
    model = ResNet18Regressor(input_channels, output_dim)
    
    # 打印参数量
    # 标准 ResNet18 约 11M 参数
    print(f"ResNet18 参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建虚构输入 [Batch, Channels, Time]
    # ResNet1d 属于 CNN 类，因此需要 [Batch, Channels, Time] 格式
    dummy_input = torch.randn(batch_size, input_channels, seq_length)
    
    # 前向传播
    output = model(dummy_input)
    
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")