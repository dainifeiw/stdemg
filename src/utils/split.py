import numpy as np
from typing import List, Tuple, Optional, TYPE_CHECKING

# 仅用于类型检查，防止运行时循环导入
if TYPE_CHECKING:
    from ..base_io import DataIO

def get_splits(
    io_handler: "DataIO", 
    seed: int = 42, 
    split_ratio: Tuple[float, float, float] = (0.7, 0.2, 0.1),
    split_by_subject: bool = False,
    test_subjects: Optional[List[str]] = None
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    获取训练、验证、测试的文件列表。
    
    Args:
        io_handler: DataIO 实例，用于扫描文件
        seed: 随机种子，保证划分可复现
        split_ratio: (Train, Val, Test) 比例，仅在 split_by_subject=False 时严格生效
        split_by_subject: 是否按受试者划分 (Leave-Subjects-Out)
        test_subjects: 指定作为测试集的受试者 ID 列表 (仅当 split_by_subject=True 时生效)
        
    Returns:
        三个列表: (train_items, val_items, test_items)
        每个元素都是 (subject_name, trial_base_name) 的元组
    """
    # 1. 获取所有受试者
    subjects = io_handler.list_subjects()
    if not subjects:
        # 如果找不到受试者，抛出清晰的错误提示
        raise ValueError(f"No subjects found in {io_handler.dataset_root}. Check path.")

    # 2. 收集所有 Trial
    all_trials = []
    print(f"Scanning data for {len(subjects)} subjects...")
    
    for sub in subjects:
        trials = io_handler.list_trials(sub)
        for t in trials:
            all_trials.append((sub, t))
            
    if not all_trials:
        raise ValueError("No trials found across all subjects.")
            
    rng = np.random.RandomState(seed)
    
    train_items = []
    val_items = []
    test_items = []
    
    # --- 方案 A: 按受试者划分 (Leave-Subjects-Out) ---
    if split_by_subject:
        # 如果没有指定测试受试者，随机选 20% (或者至少 1 个)
        if test_subjects is None:
            n_test_sub = max(1, int(len(subjects) * 0.2))
            shuffled_subs = list(subjects)
            rng.shuffle(shuffled_subs)
            test_subjects = shuffled_subs[:n_test_sub]
            
        print(f"Split Strategy: Leave-Subjects-Out. Test Subjects: {test_subjects}")
        
        # 区分训练/验证受试者 vs 测试受试者
        train_val_subs = [s for s in subjects if s not in test_subjects]
        
        # 将 Trial 分配到对应池子
        train_val_pool = [t for t in all_trials if t[0] in train_val_subs]
        test_items = [t for t in all_trials if t[0] in test_subjects]
        
        # 在训练受试者的池子中，再随机分出验证集 (80% Train, 20% Val)
        rng.shuffle(train_val_pool)
        n_tv = len(train_val_pool)
        n_train = int(n_tv * 0.8)
        
        train_items = train_val_pool[:n_train]
        val_items = train_val_pool[n_train:]
        
    # --- 方案 B: 混合划分 (所有 Trial 混在一起随机切分) ---
    else:
        print(f"Split Strategy: Random Mix (Ratio: {split_ratio})")
        pool = list(all_trials)
        rng.shuffle(pool)
        
        n = len(pool)
        n_train = int(n * split_ratio[0])
        n_val = int(n * split_ratio[1])
        # 剩余归为测试集
        
        train_items = pool[:n_train]
        val_items = pool[n_train : n_train + n_val]
        test_items = pool[n_train + n_val :]
        
    print(f"Data Split Result: Train={len(train_items)}, Val={len(val_items)}, Test={len(test_items)}")
    
    return train_items, val_items, test_items