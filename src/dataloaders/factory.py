import os
import torch
from torch.utils.data import ConcatDataset
from typing import List, Tuple
from src.base_io import DataIO
from .preprocessing import Normalizer, NormStats
from .dataset import TimeSeriesWindowDataset
from src.preprocessing.nmf import compute_and_save_nmf
# from src.preprocessing.fusion_nmf import GlobalSynergyExtractor # [移除] 避免顶层导入导致的循环依赖或 NameError

def create_dataset_from_list(
    io_handler: DataIO,
    file_list: List[Tuple[str, str]], 
    config,
    normalizer: Normalizer,
    emg_cols: List[str] = None
) -> Tuple[ConcatDataset, List[str]]:
    """
    辅助函数：遍历文件列表，读取并创建 Dataset
    """
    datasets = []
    final_emg_cols = emg_cols
    
    for sub, base in file_list:
        try:
            # 1. 读取 & 对齐
            emg, gon = io_handler.read_trial(sub, base)
            emg, gon = io_handler.align_on_header(emg, gon)
            
            # 确定列名 (如果是第一次循环且外部未传入)
            if final_emg_cols is None:
                final_emg_cols = [c for c in emg.columns if c != "Header"]
            
            # 2. 确定目标列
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
                emg_channels=final_emg_cols,
                gon_targets=target_cols,
                normalizer=normalizer,
                gon_divide_180=True
            )
            
            # 元数据
            ds.subject = sub
            ds.base = base
            
            datasets.append(ds)
            
        except Exception as e:
            # 这里的 print 可能会在大量跳过时刷屏，实际工程中建议用 logging
            print(f"Skipping {sub}/{base}: {e}")
            continue
            
    if not datasets:
        raise RuntimeError("No valid datasets created!")
        
    return ConcatDataset(datasets), final_emg_cols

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

    # ==========================================================
    # 3. 计算或加载 Normalization Stats (修改部分)
    # ==========================================================
    stats_file = "norm_stats.pkl"
    stats_path = os.path.join(config.output_dir, stats_file)
    
    # 为了获取 emg_cols，我们需要读取至少一个文件的 header
    # 即使加载了 stats，我们也需要知道列名来初始化 dataset
    sample_sub, sample_base = train_items[0]
    sample_emg, _ = io_handler.read_trial(sample_sub, sample_base)
    emg_cols = [c for c in sample_emg.columns if c != "Header"]

    if os.path.exists(stats_path):
        # 3a. 如果存在文件，直接加载
        print(f"Found existing stats at {stats_path}, loading...")
        normalizer = Normalizer.load(stats_path)
        
        # Check shape compatibility
        if len(emg_cols) != normalizer.stats.min_val.shape[0]:
            print(f"Stats shape mismatch: Data({len(emg_cols)}) vs Stats({normalizer.stats.min_val.shape[0]}). Recomputing...")
            need_recompute = True
        else:
            need_recompute = False
    else:
        need_recompute = True
        
    if need_recompute:
        # 3b. 如果不存在或不匹配，计算并保存
        print("Computing Normalization Stats from training set...")
        train_arrays = []
        
        for sub, base in train_items:
            try:
                emg, _ = io_handler.read_trial(sub, base)
                # 确保列顺序一致
                train_arrays.append(emg[emg_cols].to_numpy())
            except Exception as e:
                print(f"Warning: Failed to read {sub}/{base} for stats: {e}")

        if not train_arrays:
            raise RuntimeError("Failed to load any training data for stats computation.")

        stats = Normalizer.compute_stats(train_arrays)
        normalizer = Normalizer(stats)
        
        print(f"Stats computed: Min shape {stats.min_val.shape}")
        
        # 保存到 output_dir
        os.makedirs(config.output_dir, exist_ok=True)
        normalizer.save(config.output_dir, stats_file)

    # ==========================================================
    # 4. 计算或加载 NMF (新增集成)
    # ==========================================================
    priors = None
    
    # [新增逻辑] 优先检查是否启用 Fusion NMF
    if hasattr(config, 'use_fusion_nmf') and config.use_fusion_nmf:
        print(f"Executing Fusion NMF (Global Synergy Extraction) with {config.nmf_components} components...")
        try:
            # 延迟导入以避免循环依赖或未定义问题
            import numpy as np
            from src.preprocessing.fusion_nmf import GlobalSynergyExtractor
            
            extractor = GlobalSynergyExtractor(data_io=io_handler, n_components=config.nmf_components)
            # 提取全局协同矩阵 W (Channels, Synergies)
            # 注意：extract_global_synergy 内部会处理对齐和融合
            W = extractor.extract_global_synergy(train_items)
            
            # 保存一份副本
            os.makedirs(config.fusion_nmf_save_dir, exist_ok=True)
            np.savetxt(os.path.join(config.fusion_nmf_save_dir, "global_W.csv"), W, delimiter=",")
            
            # 转为 Tensor
            priors = torch.from_numpy(W).float().to(device)
            print(f"Fusion NMF W matrix computed. Shape: {priors.shape}")
            
        except Exception as e:
            print(f"❌ Fusion NMF computation failed: {e}")
            # 如果 Fusion NMF 失败，确保 priors 是 None，以便后续逻辑可以处理
            priors = None
            
    # 如果没有启用 Fusion NMF 或计算失败，且启用了普通 NMF，则回退到普通 NMF
    # 注意：这里需要检查 priors 是否仍为 None，以防 Fusion NMF 失败后可以回退
    if priors is None and config.use_nmf:
        print(f"Executing Standard NMF computation (components={config.nmf_components})...")
        try:
            # W shape: (Channels, Components)
            W = compute_and_save_nmf(
                data_io=io_handler,
                train_items=train_items,
                n_components=config.nmf_components,
                output_dir=config.output_dir,
                fs=100,  # 假设采样率，建议加到 Config 中
                overwrite=False
            )
            
            # 将 W 转为 Tensor 并移动到设备，作为 priors 返回
            # priors 通常用于初始化模型参数或作为辅助输入
            priors = torch.from_numpy(W).float().to(device)
            print(f"NMF W matrix loaded. Shape: {priors.shape}")
            
        except Exception as e:
            print(f"❌ NMF computation failed: {e}")
            # 根据需求决定是报错还是降级
            # raise e
            
    # 5. 构建 Datasets
    print("Building Train Dataset...")
    train_ds, _ = create_dataset_from_list(io_handler, train_items, config, normalizer, emg_cols)
    
    print("Building Val Dataset...")
    val_ds, _ = create_dataset_from_list(io_handler, val_items, config, normalizer, emg_cols)
    
    print("Building Test Dataset...")
    test_ds, _ = create_dataset_from_list(io_handler, test_items, config, normalizer, emg_cols)

    return train_ds, val_ds, test_ds, len(emg_cols), priors
