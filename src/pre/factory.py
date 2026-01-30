import torch
from torch.utils.data import ConcatDataset
from typing import List, Tuple
from src.base_io import DataIO
from .preprocessing import Normalizer, NormStats
from .dataset import TimeSeriesWindowDataset

# 假设你还有一个函数用于 NMF 计算，这里我们先定义接口
# from src.preprocessing.muscle_synergy import compute_and_save_nmf

def create_dataset_from_list(
    io_handler: DataIO,
    file_list: List[Tuple[str, str]], # [(subject, trial), ...]
    config,
    normalizer: Normalizer,
    gon_normalizer: Normalizer, # [新增] GON 归一化器
    emg_cols: List[str] = None
) -> ConcatDataset:
    """
    辅助函数：遍历文件列表，读取并创建 Dataset
    """
    datasets = []
    
    for sub, base in file_list:
        try:
            # 1. 读取 & 对齐
            emg, gon = io_handler.read_trial(sub, base)
            emg, gon = io_handler.align_on_header(emg, gon)
            
            # 确定列名 (如果是第一次循环)
            if emg_cols is None:
                emg_cols = [c for c in emg.columns if c != "Header"]
            
            # 2. 确定目标列 (兼容原有逻辑)
            if getattr(config, "target_gon_cols", None):
                for col in config.target_gon_cols:
                    if col not in gon.columns:
                        raise ValueError(f"Target column {col} not found in GON data for {sub}/{base}")
                target_cols = list(config.target_gon_cols)
            else:
                target_cols = ["knee_sagittal"] if "knee_sagittal" in gon.columns else [c for c in gon.columns if c != "Header"]

            # 3. 创建单个文件的 Dataset
            ds = TimeSeriesWindowDataset(
                emg_df=emg,
                gon_df=gon,
                window_len=config.window_len,
                step=config.step,
                label_offset=config.offset,
                emg_channels=emg_cols,
                gon_targets=target_cols,
                normalizer=normalizer,
                gon_normalizer=gon_normalizer, # [新增] 传入
                gon_divide_180=False # [修改] 使用 Z-score 时关闭固定缩放
            )
            
            # 保留元数据用于 Debug 或 Plot
            ds.subject = sub
            ds.base = base
            
            datasets.append(ds)
            
        except Exception as e:
            print(f"Skipping {sub}/{base}: {e}")
            continue
            
    if not datasets:
        raise RuntimeError("No valid datasets created!")
        
    return ConcatDataset(datasets), emg_cols

def build_data_pipeline(config, device):
    """
    主入口：负责划分数据、计算统计量、计算 NMF、构建 DataLoader
    """
    # 1. 初始化 IO
    io_handler = DataIO(config.dataset_root, config.task_name)
    
    # 2. 获取数据列表 & 划分
    from src.utils.split import get_splits 
    train_items, val_items, test_items = get_splits(
        io_handler,
        seed=config.seed,
        split_by_subject=config.split_by_subject,
        test_subjects=config.test_subjects,
    )

    # 3. 计算训练集统计量 (Normalization Stats)
    print("Computing Normalization Stats for EMG and GON...")
    
    train_emg_list = []
    train_gon_list = [] # [新增] 用于收集 GON 数据
    
    emg_cols = None
    
    for sub, base in train_items:
        emg, gon = io_handler.read_trial(sub, base)
        emg, gon = io_handler.align_on_header(emg, gon)
        
        if emg_cols is None:
            emg_cols = [c for c in emg.columns if c != "Header"]
            
        if getattr(config, "target_gon_cols", None):
            for col in config.target_gon_cols:
                if col not in gon.columns:
                    raise ValueError(f"Target column {col} not found in GON data for {sub}/{base}")
            gon_cols = list(config.target_gon_cols)
        else:
            if "knee_sagittal" in gon.columns:
                gon_cols = ["knee_sagittal"]
            else:
                gon_cols = [c for c in gon.columns if c != "Header"]
            
        train_emg_list.append(emg[emg_cols].to_numpy())
        train_gon_list.append(gon[gon_cols].to_numpy())
        
    # 计算 EMG 统计量
    emg_stats = Normalizer.compute_stats(train_emg_list)
    normalizer = Normalizer(emg_stats)
    
    # [新增] 计算 GON 统计量
    gon_stats = Normalizer.compute_stats(train_gon_list)
    gon_normalizer = Normalizer(gon_stats)
    
    print(f"EMG Stats computed: Mean shape {emg_stats.mean.shape}")
    print(f"GON Stats computed: Mean {gon_stats.mean}, Std {gon_stats.std}")

    # 4. 计算 NMF (如果需要)
    # W = compute_and_save_nmf(io_handler, train_items, ...)
    # priors = build_priors(W, device) 
    
    # 5. 构建 Datasets
    print("Building Train Dataset...")
    train_ds, _ = create_dataset_from_list(
        io_handler, train_items, config, normalizer, gon_normalizer, emg_cols
    )
    
    print("Building Val Dataset...")
    val_ds, _ = create_dataset_from_list(
        io_handler, val_items, config, normalizer, gon_normalizer, emg_cols
    )
    
    print("Building Test Dataset...")
    test_ds, _ = create_dataset_from_list(
        io_handler, test_items, config, normalizer, gon_normalizer, emg_cols
    )

    # 返回时增加了 gon_normalizer，以便在预测后反归一化
    return train_ds, val_ds, test_ds, len(emg_cols), gon_normalizer
