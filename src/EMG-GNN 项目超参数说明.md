# EMG-GNN 项目超参数说明
本项目包含两类主要模型：

- STGNN 系列（ stgnn_mate , stgnn_gc ），入口： src/run.py
- CNN‑LSTM 基线模型，入口： src/baseline/cnn_lstm.py
两者都使用统一的数据目录结构和相同的滑动窗口数据构造方式，只是模型结构不同。本 README 主要说明这些脚本中的 超参数含义、默认值以及常用设置建议 。

## 一、数据与目录结构
### 1.1 数据目录
默认数据根目录为：

```
./data
```
典型结构（以 ramp 任务为例）：

```
data/
  AB06/
    ramp/
      emg/
        ramp_1_l_01_01_data.csv
        ...
      gon/
        ramp_1_l_01_01_data.csv
        ...
      ik/
      imu/
  AB07/
    ramp/
      ...
  ...
```
- emg/ ：肌电信号（EMG）
- gon/ ：关节角度（Goniometer），作为回归任务的标签
- 每个 *_data.csv 文件通过 Header 列进行时间对齐
### 1.2 任务名称与 dataset_type
项目内部有两个层面的“任务名称”：

- 外部参数 dataset_type ：
  
  - levelground
  - treadmill （在内部映射为 ramp ）
- Config 中的 task_name ：
  
  - levelground
  - ramp
  映射关系：

- 当命令行 --dataset_type levelground 时： Config.task_name = "levelground"
- 当命令行 --dataset_type treadmill 时： Config.task_name = "ramp" ，对应路径： <br/> data/ABxx/ramp/emg|gon/...
## 二、Config 全局配置（src/config.py）
核心配置类： src/config.py 中的 Config dataclass。主要分为三类：

### 2.1 数据加载相关
```
dataset_root: str = "./data"
task_name: str = "levelground"  # 
或 "ramp"

window_len: int = 200           # 输
入窗口长度（时间步）
step: int = 100                 # 窗
口滑动步长（时间步）
offset: int = 50                # 标
签偏移（时间步）
batch_size: int = 32
num_workers: int = 4
use_nmf: bool = False
nmf_components: int = 5
split_by_subject: bool = False
test_subjects: Optional[List[str]] 
= None
```
含义说明：

- window_len ：每个样本使用的 EMG 时间窗口长度，单位为帧/采样点。
- step ：滑动窗口在时间上的移动步长（越大 → 样本数越少）。
- offset ：标签偏移，实际标签时间点为 <br/> label_idx = start + window_len - 1 + offset <br/> 若采样频率为 fs ，则预测时间提前/滞后约为 offset / fs 秒。
- nmf_components ：NMF 分解的成分数，主要用于 STGNN 的图先验构建，对 CNN‑LSTM 影响较小。
### 2.2 训练与优化相关
```
epochs: int = 100
lr: float = 0.001
weight_decay: float = 1e-4
grad_norm: float = 5.0
warmup_ratio: float = 0.1
use_amp: bool = True
```
- epochs ：训练轮数。
- lr ：初始学习率。
- weight_decay ：L2 正则项系数。
- grad_norm ：梯度裁剪上限，防止梯度爆炸。
- warmup_ratio ：学习率 warmup 占总 step 的比例（0–1）。
- use_amp ：是否开启混合精度训练（AMP）。
### 2.3 模型结构相关（STGNN）
```
model_name: str = "stgnn_mate"  # 
或 "stgnn_gc"

num_nodes: int = 12
in_dim: int = 1
out_dim: int = 1
dropout: float = 0.3

conv_channels: int = 16
residual_channels: int = 16
skip_channels: int = 32
end_channels: int = 64

layers: int = 3
gcn_depth: int = 2
dilation_exponential: int = 1

gcn_true: bool = True
buildA_true: bool = True
propalpha: float = 0.05
tanhalpha: int = 3

hidden_dim: int = 64      # 
DynamicSTGNN generator MLP 隐层
subgraph_size: int = 20
node_dim: int = 40
lambda_triplet: float = 0.01
lambda_compact: float = 0.01

output_dir: str = "./checkpoints"
```
- model_name ：选择 STGNN 变体：
  - stgnn_mate ：带可解释性元记忆与动态图。
  - stgnn_gc ：图卷积变体。
- num_nodes ：EMG 通道/节点数，会在数据加载后自动对齐。
- out_dim ：输出维度（目前默认 1，即单关节回归）。
- 各通道/结构参数控制 STGNN 的宽度和深度，一般保持默认即可。
## 三、STGNN 训练脚本超参数（src/run.py）
入口脚本： src/run.py <br/> 推荐运行方式（从项目根目录）：

```
python -m src.run --model 
stgnn_mate --dataset_type treadmill
```
### 3.1 命令行参数列表
run.py 中的 argparse 定义：

```
# Model & Basic
--model          str   默认 
"stgnn_mate"

# Data Params
--dataset_root   str   默认 None → 
使用 Config.dataset_root
--dataset_type   str   
{"levelground","treadmill"}, 默认 
None
--window_len     int   默认 None → 
使用 Config.window_len
--step           int   默认 None → 
使用 Config.step
--offset         int   默认 None → 
使用 Config.offset
--n_components   int   默认 None → 
使用 Config.nmf_components

# Training Params
--batch_size     int   默认 None → 
使用 Config.batch_size
--epochs         int   默认 None → 
使用 Config.epochs
--lr             float 默认 None → 
使用 Config.lr

# Optimization Params
--weight_decay   float 默认 None → 
使用 Config.weight_decay
--grad_norm      float 默认 None → 
使用 Config.grad_norm
--warmup_ratio   float 默认 None → 
使用 Config.warmup_ratio
--use_amp               flag，出现则
将 Config.use_amp 设为 True

# Model Architecture Params
--hidden_size    int   默认 None → 
使用 Config.hidden_dim
--layers         int   默认 None → 
使用 Config.layers
--dropout        float 默认 None → 
使用 Config.dropout
```
覆盖规则：

- 如果某个参数 在命令行给出 ，则覆盖同名的 Config 字段；
- 如果命令行参数为 None / 未提供，则保留 Config 中的默认值。
### 3.2 常用超参数调节建议
- 任务与数据：
  
  - --dataset_root ./data ：通常保持默认。
  - --dataset_type treadmill ：使用 data/ABxx/ramp 数据（推荐用于当前 ramp 数据）。
  - --window_len ：
    - 200–300：捕获一个步态周期左右的信息。
    - 越大 → 时间上下文越长，但显存和计算量增加。
  - --step ：
    - 50–100：常用，平衡样本数和样本相关性。
  - --offset ：
    - 正值：预测未来关节角度（提前估计）。
    - 建议根据采样率计算，例如 offset = 50 、 fs ≈ 100 Hz → 约 0.5s 预测前瞻。
- 训练与优化：
  
  - --batch_size ：32–128，根据显存调整。
  - --epochs ：50–150，一般 80–100 已能收敛。
  - --lr ：1e-3 起步，如果不稳定可降到 5e-4 或 1e-4。
  - --weight_decay ：1e-4–1e-3；过大可能抑制拟合能力。
  - --grad_norm ：5.0 是安全默认值。
  - --warmup_ratio ：0.05–0.1，一般不需要大幅调整。
  - --use_amp ：在有 GPU 时建议开启，加快训练并节省显存。
- 模型结构：
  
  - --hidden_size ：64–128，一般增大可以略微提升表达能力。
  - --layers ：2–4，层数太多可能带来过拟合和梯度问题。
  - --dropout ：0.2–0.5；若出现明显过拟合可适当调高。
  示例命令：

```
python -m src.run ^
  --model stgnn_mate ^
  --dataset_type treadmill ^
  --window_len 200 ^
  --step 100 ^
  --offset 50 ^
  --batch_size 64 ^
  --epochs 80 ^
  --lr 1e-3 ^
  --weight_decay 1e-4 ^
  --hidden_size 64 ^
  --layers 3 ^
  --dropout 0.3 ^
  --use_amp
```
## 四、CNN‑LSTM 基线超参数（src/baseline/cnn_lstm.py）
入口脚本： src/baseline/cnn_lstm.py <br/> 推荐运行方式（从项目根目录）：

```
python src/baseline/cnn_lstm.py 
--dataset_type treadmill
```
### 4.1 命令行参数列表
cnn_lstm.py 中的参数定义如下：

```
--dataset_root   str   默认 ./data
--dataset_type   str   
{"levelground","treadmill"}, 默认 
"treadmill"

# Data Params
--window_len     int   默认 200
--step           int   默认 50
--offset         int   默认 50
--n_components   int   默认 8（仅用
于 NMF/graph 占位，对 CNN 本身影响小）

# Training Params
--batch_size     int   默认 256
--epochs         int   默认 100
--lr             float 默认 2e-3

# Optimization Params
--weight_decay   float 默认 1e-2
--grad_norm      float 默认 5.0
--warmup_ratio   float 默认 0.1

# Model Params (CNN-LSTM)
--hidden_size    int   默认 64   # 
LSTM 隐层维度
--layers         int   默认 2    # 
LSTM 层数
--dropout        float 默认 0.3
```
内部会构造一个 Config 实例，并将上述参数同步到 Config ，再通过 build_data_pipeline 使用与 STGNN 相同的数据管道，因此：

- 数据划分、标准化、窗口构造方式完全一致；
- window_len , step , offset , dataset_root , dataset_type 对两个模型的含义相同，方便横向对比。
### 4.2 CNN‑LSTM 模型结构
核心类： CNNLSTM ，构造参数：

```
CNNLSTM(
    input_len=args.window_len,
    input_channels=num_nodes,   # 自
    动根据数据 EMG 通道数设置
    output_size=1,              # 当
    前为单关节回归
    hidden_size=args.hidden_size,
    num_layers=args.layers,
    dropout=args.dropout
)
```
- input_len ：时间维长度，对应 window_len 。
- input_channels ：EMG 通道数，来自数据集（例如 11 通道）。
- output_size ：当前为 1，对应单关节角度。
- hidden_size / num_layers / dropout ：控制 LSTM 容量和正则化强度。
### 4.3 常用调参建议
- 数据相关（保持与 STGNN 一致便于对比）：
  
  - --window_len ：建议与 STGNN 统一使用 200 或 300。
  - --step ：50 或 100，可根据样本量需求调整。
  - --offset ：与 STGNN 采用相同设置，保证预测时间点一致。
- 训练相关：
  
  - --batch_size ：默认 256，若显存不足可减小到 128 或 64。
  - --lr ：2e-3 略偏大，如果训练不稳定可以降到 1e-3 或 5e-4。
  - --weight_decay ：1e-2 对 CNN‑LSTM 来说是相对强一点的正则化，可尝试降到 1e-3 观察效果。
- 模型结构：
  
  - --hidden_size ：64–128 是一个比较合理的范围。
  - --layers ：1–3；层数过多通常不会明显提升效果，反而增加过拟合风险。
  - --dropout ：0.3 是常用默认，可在 0.2–0.5 之间微调。
  示例命令：

```
python src/baseline/cnn_lstm.py ^
  --dataset_type treadmill ^
  --window_len 200 ^
  --step 100 ^
  --offset 50 ^
  --batch_size 128 ^
  --epochs 80 ^
  --lr 1e-3 ^
  --weight_decay 1e-3 ^
  --hidden_size 128 ^
  --layers 2 ^
  --dropout 0.3
```
## 五、STGNN 与 CNN‑LSTM 超参数关系小结
- 数据相关参数（ dataset_root , dataset_type , window_len , step , offset , n_components ）在两个脚本中的 含义完全一致 ，且都通过相同的数据管道实现：
  - 推荐在做对比实验时，这部分参数保持一致。
- 训练相关参数（ batch_size , epochs , lr , weight_decay , grad_norm , warmup_ratio ）也具备相同语义，可以根据模型复杂度和训练稳定性分别微调。
- 模型结构参数：
  - STGNN：通过 Config 的 hidden_dim , layers , dropout 、 conv_channels 等控制；
  - CNN‑LSTM：通过命令行 --hidden_size , --layers , --dropout 控制。

## 六、多关节角度预测超参数设置（规划说明）

目前代码默认是**单关节回归**：

- 数据侧：优先使用 `knee_sagittal` 这一列作为标签；若不存在，则退化为使用 `gon` 中除 `Header` 以外的所有列。
- Config：`out_dim = 1`，表示模型最终输出 1 维标量。
- 模型：STGNN 与 CNN‑LSTM 的最后一层均为 `Linear(…, 1)`，Trainer 使用标量回归损失（MSE / SmoothL1）。

如果需要扩展到**多关节角度预测**（例如同时预测膝、髋、踝三个关节），推荐从「数据 → Config → 模型」三层统一规划超参数：

### 6.1 数据侧：选择多个关节列

标签来自 `gon` CSV 文件中的关节角度列。当前选择逻辑示意：

- 在 `src/pre/factory.py` 和 `src/dataloaders/factory.py` 中：
  - 若存在 `"knee_sagittal"` 列，则：
    ```python
    target_cols = ["knee_sagittal"]
    ```
  - 否则：
    ```python
    target_cols = [c for c in gon.columns if c != "Header"]
    ```

要进行多关节预测，可以根据需要规划以下两种使用方式：

1. **简单方式：使用所有关节列** 作为标签：
   - 将上述逻辑统一改为：
     ```python
     target_cols = [c for c in gon.columns if c != "Header"]
     ```
   - 此时标签维度 `J = len(target_cols)`，每个样本的 `y` 形状为 `(J,)`。

2. **精细方式：只选择指定的关节列**（推荐）：
   - 规划在 Config 中增加一个字段，例如：
     ```python
     # 在 Config 中新增（示意）
     target_gon_cols: Optional[List[str]] = None
     ```
   - 当 `target_gon_cols` 不为空时，只从 `gon` 中选取这些列作为标签：
     ```python
     if config.target_gon_cols is not None:
         target_cols = [c for c in config.target_gon_cols if c in gon.columns]
     else:
         # 继续使用现有 knee_sagittal / 全列 逻辑
     ```
   - 这样可以通过超参数明确控制「要预测哪些关节」。

在多关节设置下，建议把「目标关节列表」视为一个重要的**数据超参数**，写入实验配置与日志，便于复现。

### 6.2 Config 与输出维度超参数

当标签维度为 `J`（例如 3 个关节），Config 中的 **输出维度超参数**需要保持一致：

- `Config.out_dim`：
  - 当前默认值为 `1`，对应单关节输出。
  - 多关节时应设为 `out_dim = J`（即关节个数）。

为便于命令行控制，可以规划新增一个命令行参数（尚未在代码中实现，属于设计建议）：

```python
# run.py / cnn_lstm.py 中的 argparse（示意）
ap.add_argument("--out_dim", type=int, default=None,
                help="输出的关节数量（多关节回归时设置）")

# 覆盖 Config
if args.out_dim is not None:
    cfg.out_dim = args.out_dim
```

这样，在多关节实验中，只需保证：

- 数据侧选择了 `J` 个关节列；
- 命令行 `--out_dim J`；
- 模型最后一层输出维度等于 `cfg.out_dim`。

### 6.3 模型结构超参数（多关节版）

在多关节预测场景下，模型结构的核心变化点是**最后一层输出维度**：

1. **STGNN（stgnn_mate / stgnn_gc）**：
   - 当前：
     - Config：`out_dim = 1`。
     - 模型最后 `Linear` 输出为 1 维。
   - 多关节时：
     - 将 Config 中 `out_dim` 设置为关节数 `J`；
     - 将模型最后的线性层参数改为：
       ```python
       nn.Linear(end_channels, out_dim)
       ```
     - 训练脚本中的 MSELoss 不需要修改，`MSELoss` 可以直接处理 `(B, J)` 形状的输出和标签，只需保证形状匹配。

2. **CNN‑LSTM 基线**：
   - 当前：
     ```python
     CNNLSTM(..., output_size=1, ...)
     ```
   - 多关节时：
     - 将 `output_size` 设置为关节数 `J`；
     - 如果增加 `--out_dim` 参数，可以写成：
       ```python
       model = CNNLSTM(
           input_len=args.window_len,
           input_channels=num_nodes,
           output_size=cfg.out_dim,
           hidden_size=args.hidden_size,
           num_layers=args.layers,
           dropout=args.dropout,
       )
       ```
     - `SmoothL1Loss` 同样可以对 `(B, J)` 形状进行逐元素回归，只需确保 `pred` 与 `y` 形状一致。

### 6.4 评价指标与日志超参数

当前训练脚本（Trainer / CNN‑LSTM）在计算指标时，通常会对 `pred` 和 `target` 使用 `view(-1)` 展开为一维向量，然后计算整体的 MSE、MAE、R²：

- 单关节：这等价于按时间拼接所有样本的标量，结果容易解释；
- 多关节：这会把所有关节的误差混合在一起，得到一个「整体平均指标」。

在多关节场景下，可考虑以下「指标相关超参数」设计：

1. **是否需要按关节分别记录指标**：
   - 可以增加一个布尔开关，例如 `log_per_joint_metrics`；
   - 开启时，对每个关节分别计算 MAE / RMSE / R²，并写入日志或单独文件。

2. **是否对不同关节设置损失权重**：
   - 可增加一个向量超参数，例如 `joint_loss_weights`，对某些关节（例如膝关节）赋予更高权重；
   - Loss 形式类似：
     ```python
     # y, pred: (B, J)
     per_joint_mse = (pred - y) ** 2  # (B, J)
     weighted_mse = per_joint_mse * joint_loss_weights  # (B, J)
     loss = weighted_mse.mean()
     ```

### 6.5 小结：多关节超参数配置要点

当你准备从单关节扩展到多关节角度预测时，可以按照以下顺序检查超参数是否一致：

1. **数据侧**：
   - 通过 `target_cols` 或 `target_gon_cols` 选择好目标关节；
   - 确认标签维度 `J` 与你的实验设计一致。

2. **Config / 脚本侧**：
   - 设置 `Config.out_dim = J`；
   - 如有需要，通过 `--out_dim` 在命令行中显式指定。

3. **模型结构**：
   - STGNN / CNN‑LSTM 的最后一层 `Linear` 输出维度设为 `out_dim`；
   - 保证 `pred` 与 `y` 的形状为 `(B, J)`。

4. **训练与指标**：
   - 根据需要选择「整体指标」还是「逐关节指标」；
   - 可选地，对不同关节使用不同损失权重。

当前代码库默认仍为单关节回归（`out_dim = 1`，优先使用 `knee_sagittal`），以上多关节部分是基于现有结构的超参数规划说明，方便你在后续实现多关节支持时，有统一的参数配置思路和文档依据。
