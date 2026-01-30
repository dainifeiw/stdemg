import os
import re
import pandas as pd
from typing import List, Tuple, Dict

def list_subjects(dataset_root: str) -> List[str]:
    """列出形如 ABxx 的受试者"""
    return sorted([
        d for d in os.listdir(dataset_root) 
        if os.path.isdir(os.path.join(dataset_root, d)) and re.match(r"^AB\d+$", d)
    ])

def list_trials(dataset_root: str, subject: str, task: str) -> List[str]:
    """
    列出指定任务(levelground/treadmill)下，EMG和GON都存在的trial_base
    """
    base_dir = os.path.join(dataset_root, subject, task)
    emg_dir = os.path.join(base_dir, "emg")
    gon_dir = os.path.join(base_dir, "gon")

    if not (os.path.exists(emg_dir) and os.path.exists(gon_dir)):
        return []

    def get_bases(d):
        return set(f[:-9] for f in os.listdir(d) if f.endswith("_data.csv"))

    emg_bases = get_bases(emg_dir)
    gon_bases = get_bases(gon_dir)
    return sorted(list(emg_bases.intersection(gon_bases)))

def read_aligned_pair(
    dataset_root: str, subject: str, task: str, trial_base: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    读取并对齐 EMG 和 GON 数据
    """
    base_dir = os.path.join(dataset_root, subject, task)
    emg_path = os.path.join(base_dir, "emg", f"{trial_base}_data.csv")
    gon_path = os.path.join(base_dir, "gon", f"{trial_base}_data.csv")

    emg = pd.read_csv(emg_path)
    gon = pd.read_csv(gon_path)

    # 基于 Header 对齐
    if "Header" in emg.columns and "Header" in gon.columns:
        common = pd.merge(emg["Header"], gon["Header"], on="Header", how="inner")
        valid_headers = common["Header"]
        emg = emg[emg["Header"].isin(valid_headers)].reset_index(drop=True)
        gon = gon[gon["Header"].isin(valid_headers)].reset_index(drop=True)
    else:
        # 如果没有Header，取最小长度截断
        min_len = min(len(emg), len(gon))
        emg = emg.iloc[:min_len]
        gon = gon.iloc[:min_len]

    return emg, gon