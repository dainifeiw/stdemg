import os
import re
import pandas as pd
from typing import Tuple, List

class DataIO:
    """
    统一的数据读取接口，用于解耦 Levelground 和 Treadmill 任务。
    """
    def __init__(self, dataset_root: str, task_name: str):
        self.dataset_root = dataset_root
        self.task_name = task_name  # 例如 "levelground" 或 "treadmill"

    def list_subjects(self) -> List[str]:
        """列出符合 ABxx 格式的受试者目录"""
        if not os.path.exists(self.dataset_root):
            return []
        subs = []
        for name in os.listdir(self.dataset_root):
            # 匹配 AB 开头后跟数字的文件夹
            if re.match(r"^AB\d+$", name) and os.path.isdir(os.path.join(self.dataset_root, name)):
                subs.append(name)
        subs.sort()
        return subs

    def list_trials(self, subject: str) -> List[str]:
        """列出指定受试者在当前任务下所有 Trial 的 base name (不含后缀)"""
        task_root = os.path.join(self.dataset_root, subject, self.task_name)
        emg_dir = os.path.join(task_root, "emg")
        
        if not os.path.exists(emg_dir):
            return []
            
        bases = []
        for fn in os.listdir(emg_dir):
            if fn.endswith("_data.csv"):
                # 移除后缀得到 base name，例如 "levelground_cw_fast_01"
                bases.append(fn.replace("_data.csv", ""))
        bases.sort()
        return bases

    def read_trial(self, subject: str, trial_base: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """读取指定受试者和 Trial 的 EMG 和 GON 数据"""
        root = os.path.join(self.dataset_root, subject, self.task_name)
        emg_fp = os.path.join(root, "emg", f"{trial_base}_data.csv")
        gon_fp = os.path.join(root, "gon", f"{trial_base}_data.csv")

        if not os.path.exists(emg_fp):
            raise FileNotFoundError(f"EMG file not found: {emg_fp}")
        if not os.path.exists(gon_fp):
            raise FileNotFoundError(f"GON file not found: {gon_fp}")

        emg = pd.read_csv(emg_fp)
        gon = pd.read_csv(gon_fp)
        return emg, gon

    @staticmethod
    def align_on_header(emg: pd.DataFrame, gon: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """基于 Header 列对齐两个 DataFrame"""
        if "Header" not in emg.columns or "Header" not in gon.columns:
            raise ValueError("Missing 'Header' column for alignment")
        
        # 使用 Inner Join 确保时间戳一致
        e = emg.set_index("Header")
        g = gon.set_index("Header")
        idx = e.index.intersection(g.index)
        
        e2 = e.loc[idx].sort_index().reset_index()
        g2 = g.loc[idx].sort_index().reset_index()
        return e2, g2