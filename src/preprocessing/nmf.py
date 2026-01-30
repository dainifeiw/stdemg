import os
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from typing import List, Tuple, Optional

# 导入上面定义的滤波器
from .filters import get_envelope
# 导入 DataIO 类型提示 (仅用于类型检查，避免循环引用)
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.dataloaders.base_io import DataIO

def compute_and_save_nmf(
    data_io: "DataIO",
    train_items: List[Tuple[str, str]],
    n_components: int = 5,
    output_dir: str = "outputs/nmf",
    fs: int = 100,
    overwrite: bool = False
) -> np.ndarray:
    """
    执行 NMF 肌肉协同提取，保存 W 矩阵及相关指标。
    
    Args:
        data_io: 统一的数据 IO 接口实例
        train_items: 训练文件列表 [(subject, trial_base), ...]
        n_components: 协同数量 (Synergies)
        output_dir: 结果保存目录
        fs: 采样率
        overwrite: 是否覆盖已存在的结果
        
    Returns:
        W_synergy: (Channels, n_components) 协同矩阵
    """
    
    # 1. 确定保存路径
    os.makedirs(output_dir, exist_ok=True)
    w_path = os.path.join(output_dir, "nmf_W.csv")
    
    # 如果文件存在且不强制覆盖，直接读取返回
    if os.path.exists(w_path) and not overwrite:
        print(f"Loading existing NMF W matrix from {w_path}")
        return np.loadtxt(w_path, delimiter=",")

    print(f"Collecting training data for NMF (n_components={n_components})...")
    
    emg_list = []
    channel_names = None
    
    # 2. 读取并预处理所有文件
    for sub, base in train_items:
        try:
            # 使用传入的 data_io 读取数据
            emg, _ = data_io.read_trial(sub, base)
            
            # 记录列名 (用于后续保存带 Header 的 CSV)
            if channel_names is None:
                channel_names = [c for c in emg.columns if c != "Header"]
            
            # 移除 Header 列并转为 numpy
            cols = [c for c in emg.columns if c != "Header"]
            raw_data = emg[cols].to_numpy() # (T, C)
            
            # --- 步骤 A: 获取包络 ---
            env_data = get_envelope(raw_data, fs=fs, cut_off=6)
            emg_list.append(env_data)
            
        except Exception as e:
            print(f"Warning: Failed to process {sub}/{base} for NMF: {e}")
            continue

    if not emg_list:
        raise RuntimeError("No valid training data found for NMF.")

    # 3. 拼接所有数据 (Total_Time, Channels)
    V_full = np.concatenate(emg_list, axis=0)
    
    # --- 步骤 B: 归一化 (Normalization) ---
    # 使用 MinMax 归一化以匹配数据处理流程
    # 计算 Min 和 Range
    min_val = V_full.min(axis=0)
    max_val = V_full.max(axis=0)
    range_val = max_val - min_val
    range_val[range_val == 0] = 1.0
    
    # 执行归一化: (x - min) / (max - min)
    V_norm = (V_full - min_val) / range_val
    
    # 决策说明：
    # 之前使用的是 Max Normalization (x / max)，现在改为 MinMax Normalization ((x-min)/(max-min))。
    # 对于 NMF 来说，这两种方式都是合法的（只要输入非负）。
    # MinMax 更严格地将数据映射到 [0, 1] 区间，这与神经网络输入的 MinMax 归一化完全一致。
    # 这样 W 矩阵和神经网络权重都基于相同的 [0, 1] 尺度特征。
    
    # 注意：MinMax 可能导致 V_norm 中出现大量的 0 (原本是 min 的地方)。
    # 对于 NMF 稀疏性假设来说，这其实是好事。
    
    # 4. 准备 NMF 输入
    # Sklearn NMF 分解 X = W * H
    # 我们希望得到 W 为空间协同 (Channels, Syn)，H 为时间激活
    # 因此我们将 X 设为 (Channels, Time)，这样 fit_transform 输出的第一个矩阵就是 (Channels, Syn)
    X = V_norm.T  # Shape: (Channels, Total_Time)
    
    print(f"Running NMF on shape {X.shape}...")
    
    # init='nndsvda' 适用于稀疏数据，收敛较快且确定性强
    model = NMF(
        n_components=n_components, 
        init='nndsvda', 
        random_state=42, 
        max_iter=2000,
        tol=1e-4
    )
    
    W_synergy = model.fit_transform(X) # (Channels, n_components)
    H_activation = model.components_   # (n_components, Total_Time)
    
    # 5. 计算 VAF (Variance Accounted For)
    X_recon = np.dot(W_synergy, H_activation)
    diff = X - X_recon
    sst = np.sum(X**2)
    sse = np.sum(diff**2)
    vaf = 1 - (sse / sst)
    
    print(f"NMF Reconstruction Error: {model.reconstruction_err_:.6f}")
    print(f"NMF VAF: {vaf:.4%}")
    
    # 6. 保存结果
    
    # (1) 保存纯数据 W
    np.savetxt(w_path, W_synergy, delimiter=",")
    
    # (2) 保存带行列名的 W (方便查看)
    if channel_names and len(channel_names) == W_synergy.shape[0]:
        df_W = pd.DataFrame(
            W_synergy, 
            index=channel_names, 
            columns=[f"Syn_{i+1}" for i in range(n_components)]
        )
        named_path = w_path.replace(".csv", "_named.csv")
        df_W.to_csv(named_path)
    
    # (3) 保存指标
    metrics_path = w_path.replace("nmf_W", "nmf_metrics").replace(".csv", ".txt")
    with open(metrics_path, "w") as f:
        f.write(f"n_components: {n_components}\n")
        f.write(f"VAF: {vaf:.6f}\n")
        f.write(f"normalization: max_amplitude_per_channel\n")
        f.write(f"envelope_cutoff: 6Hz\n")
        f.write(f"training_samples: {len(train_items)}\n")
        
    print(f"Saved NMF results to {output_dir}")
    
    return W_synergy