import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import traceback

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from src.models.stgnn_gc import stgnn
from src.models.stgnn_se import DynamicSTGNN_Ultimate
from src.models.stgnn1dconv import DynamicSTGNN as DynamicSTGNN_1d
from src.models.stgnn_mate import DynamicSTGNN as DynamicSTGNN_mate
from src.config import Config
from src.dataloaders.factory import build_data_pipeline

print("\n正在导入模型...")


# -----------------------------------------------------------------------------
# 3. 验证函数定义
# -----------------------------------------------------------------------------
def verify_model(model_name, model_class, **kwargs):
    """
    验证模型的初始化、前向传播和反向传播
    """
    print(f"\n{'='*20} 验证模型: {model_name} {'='*20}")
    if model_class is None:
        print(f"⚠️ 跳过 {model_name} (未成功导入)")
        return

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 设置参数
    batch_size = 4
    num_nodes = kwargs.get('num_nodes', 20)
    seq_length = kwargs.get('seq_length', 12)
    in_dim = kwargs.get('in_dim', 2)
    
    # 构造虚拟输入数据 (Batch, In_Dim, Nodes, Seq_Len)
    x = torch.randn(batch_size, in_dim, num_nodes, seq_length).to(device)
    
    # 构造预定义矩阵 (随机初始化)
    predefined_matrices = torch.randn(5, num_nodes, num_nodes).to(device)
    
    # 初始化参数字典
    init_args = {
        'gcn_true': True,
        'buildA_true': True,
        'gcn_depth': 2,
        'num_nodes': num_nodes,
        'device': device,
        'dropout': 0.3,
        'seq_length': seq_length,
        'in_dim': in_dim,
        'out_dim': 1,
        'layers': 3
    }
    
    # 针对特定模型的参数调整
    if model_name == 'stgnn_gc':
        # stgnn_gc 使用 predefined_A 而不是 predefined_matrices
        # 且通常期望 None 或 2D 矩阵
        init_args['predefined_A'] = None 
    else:
        init_args['predefined_matrices'] = predefined_matrices

    # 1. 模型初始化
    try:
        model = model_class(**init_args).to(device)
        print("✅ 模型初始化成功")
    except TypeError as e:
        print(f"⚠️ 初始化参数错误: {e}")
        return
    except Exception as e:
        print(f"❌ 模型初始化失败: {e}")
        traceback.print_exc()
        return

    # 2. 前向传播
    try:
        model.train() # 启用训练模式
        output = model(x)
        
        pred = None
        # 处理可能的元组输出 (例如 stgnn_mate 返回 (output, query, pos, neg))
        if isinstance(output, tuple):
            pred = output[0]
            print(f"✅ 前向传播成功 (返回 Tuple, output[0] shape: {pred.shape})")
        else:
            pred = output
            print(f"✅ 前向传播成功 (output shape: {pred.shape})")
            
    except Exception as e:
        print(f"❌ 前向传播失败: {e}")
        traceback.print_exc()
        return

    # 3. 反向传播
    try:
        # 构造虚拟目标并计算 Loss
        target = torch.randn_like(pred)
        criterion = nn.MSELoss()
        loss = criterion(pred, target)
        
        # 反向传播
        loss.backward()
        print("✅ 反向传播成功")
    except Exception as e:
        print(f"❌ 反向传播失败: {e}")
        traceback.print_exc()
        return


def create_mock_dataset(config: Config):
    root = os.path.abspath(config.dataset_root)
    task = config.task_name
    subjects = ["AB01", "AB02"]
    num_trials = 5
    T = 200
    emg_channels = [f"emg_{i}" for i in range(config.num_nodes)]
    gon_cols = ["knee_sagittal"]

    for sub in subjects:
        emg_dir = os.path.join(root, sub, task, "emg")
        gon_dir = os.path.join(root, sub, task, "gon")
        os.makedirs(emg_dir, exist_ok=True)
        os.makedirs(gon_dir, exist_ok=True)
        for t in range(1, num_trials + 1):
            base = f"trial_{t:02d}"
            header = np.arange(T, dtype=np.int64)
            emg_data = np.random.randn(T, config.num_nodes).astype(np.float32)
            gon_data = np.random.randn(T, 1).astype(np.float32)

            emg_df = pd.DataFrame(emg_data, columns=emg_channels)
            emg_df.insert(0, "Header", header)
            gon_df = pd.DataFrame(gon_data, columns=gon_cols)
            gon_df.insert(0, "Header", header)

            emg_fp = os.path.join(emg_dir, f"{base}_data.csv")
            gon_fp = os.path.join(gon_dir, f"{base}_data.csv")
            emg_df.to_csv(emg_fp, index=False)
            gon_df.to_csv(gon_fp, index=False)


def verify_pipeline_with_mock_data():
    print("\n==================== 验证数据管线 + stgnn_gc ====================")
    cfg = Config(model_name="stgnn_gc", split_by_subject=True, test_subjects=["AB02"]) 
    create_mock_dataset(cfg)

    train_ds, val_ds, test_ds, emg_dim = build_data_pipeline(cfg, cfg.device)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
    )

    cfg_model = Config(
        model_name="stgnn_gc",
        num_nodes=emg_dim,
        window_len=cfg.window_len,
        in_dim=1,
        out_dim=1,
        subgraph_size=min(5, emg_dim),
    )
    model_args = cfg_model.get_model_args()
    model = stgnn(**model_args).to(cfg_model.device)

    batch_x, batch_y = next(iter(train_loader))
    batch_x = batch_x.to(cfg_model.device)
    batch_y = batch_y.to(cfg_model.device).view(-1, 1)

    model.train()
    pred = model(batch_x)
    criterion = nn.MSELoss()
    loss = criterion(pred, batch_y)
    loss.backward()

    print(f"输入形状: {batch_x.shape}")
    print(f"标签形状: {batch_y.shape}")
    print(f"预测形状: {pred.shape}")
    print("✅ 数据管线 + stgnn_gc 端到端前向/反向验证通过")


def verify_pipeline_with_real_data():
    print("\n==================== 验证真实数据管线 (data/ramp) ====================")
    # 使用真实数据的路径
    real_data_root = os.path.join(parent_dir, "data")
    if not os.path.exists(real_data_root):
        print(f"❌ 真实数据目录不存在: {real_data_root}")
        return

    # 配置：指向真实数据，任务为 ramp
    # 注意：真实数据可能很大，build_data_pipeline 可能会花一点时间计算统计量
    cfg = Config(
        dataset_root=real_data_root, 
        task_name="ramp",
        model_name="stgnn_gc",
        split_by_subject=True, # 真实数据通常用 LOSO
        test_subjects=["AB06"], # 选一个存在的受试者作为测试
        output_dir="./checkpoints_real", # 防止与 mock data 的 stats 冲突
        use_nmf=True, # 开启 NMF 验证
        nmf_components=5
    )
    
    print(f"正在从 {cfg.dataset_root} 加载任务 {cfg.task_name} ...")

    try:
        # 注意：现在返回 5 个值 (多了 priors)
        train_ds, val_ds, test_ds, emg_dim, priors = build_data_pipeline(cfg, cfg.device)
    except Exception as e:
        print(f"❌ 数据管线构建失败: {e}")
        traceback.print_exc()
        return

    print(f"训练集大小: {len(train_ds)}")
    print(f"验证集大小: {len(val_ds)}")
    print(f"测试集大小: {len(test_ds)}")
    print(f"EMG 维度: {emg_dim}")
    
    if priors is not None:
        print(f"✅ NMF Priors 加载成功: shape {priors.shape}")
    else:
        print("⚠️ NMF Priors 未返回 (可能是计算失败或配置未生效)")

    if len(train_ds) == 0:
        print("❌ 训练集为空，无法继续验证模型。")
        return

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
    )

    # 初始化模型
    cfg_model = Config(
        model_name="stgnn_gc",
        num_nodes=emg_dim,
        window_len=cfg.window_len,
        in_dim=1,
        out_dim=1,
        subgraph_size=min(5, emg_dim),
    )
    model_args = cfg_model.get_model_args()
    model = stgnn(**model_args).to(cfg_model.device)

    # 跑一个 Batch
    try:
        batch_x, batch_y = next(iter(train_loader))
        batch_x = batch_x.to(cfg_model.device)
        batch_y = batch_y.to(cfg_model.device).view(-1, 1)

        model.train()
        pred = model(batch_x)
        criterion = nn.MSELoss()
        loss = criterion(pred, batch_y)
        loss.backward()

        print(f"输入形状: {batch_x.shape}")
        print(f"标签形状: {batch_y.shape}")
        print(f"预测形状: {pred.shape}")
        print("✅ 真实数据管线 + stgnn_gc 端到端验证通过")
    except Exception as e:
        print(f"❌ 模型前向/反向传播失败: {e}")
        traceback.print_exc()

# -----------------------------------------------------------------------------
# 4. 执行验证
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # verify_model('stgnn_gc', stgnn)
    # verify_model('stgnn_se', DynamicSTGNN_Ultimate, seq_length=50)
    # verify_model('stgnn1dconv', DynamicSTGNN_1d)
    # verify_model('stgnn_mate', DynamicSTGNN_mate)
    # verify_pipeline_with_mock_data()
    verify_pipeline_with_real_data()
