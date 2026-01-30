import numpy as np
import os
import torch
from sklearn.decomposition import NMF
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import linear_sum_assignment # 用于解决对齐问题的最优分配
from typing import List, Dict, Tuple
from src.preprocessing.filters import get_envelope

class GlobalSynergyExtractor:
    def __init__(self, data_io, n_components: int = 5, fs: int = 1000):
        self.data_io = data_io
        self.n_components = n_components
        self.fs = fs
        self.subject_ws = {}  # 存储每个受试者的 W 矩阵 {subject_id: W_matrix}

    def _get_representative_trials(self, train_items: List[Tuple[str, str]]) -> Dict[str, str]:
        """
        第一步：检索训练集中有哪些受试者，并为每个受试者任取一个 trial。
        """
        subject_map = {}
        for sub, base in train_items:
            if sub not in subject_map:
                subject_map[sub] = base
        print(f"Detected {len(subject_map)} subjects: {list(subject_map.keys())}")
        return subject_map

    def _run_individual_nmf(self, subject_id: str, trial_base: str) -> np.ndarray:
        """
        第二步：对单个受试者进行独立的 NMF 计算。
        """
        emg_df, _ = self.data_io.read_trial(subject_id, trial_base)
        cols = [c for c in emg_df.columns if c != "Header"]
        raw_data = emg_df[cols].to_numpy()
        
        # 预处理：包络 + 归一化
        env_data = get_envelope(raw_data, fs=self.fs)
        v_min = env_data.min(axis=0)
        v_max = env_data.max(axis=0)
        v_norm = (env_data - v_min) / (v_max - v_min + 1e-8)
        
        # NMF 分解 (X = W * H -> 我们取 W: Channels x Syn)
        model = NMF(n_components=self.n_components, init='nndsvda', random_state=42, max_iter=1000)
        W = model.fit_transform(v_norm.T) 
        
        # 归一化 W 的每一列（协同向量），使其模为 1，方便后续相似度比较
        W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-8)
        return W

    def _align_synergies(self, target_W: np.ndarray, reference_W: np.ndarray) -> np.ndarray:
        """
        第三步：使用类似 KNN 的思路（余弦相似度 + 匈牙利算法）消除排列随机性。
        将 target_W 的列重新排序以匹配 reference_W。
        """
        # 计算余弦相似度矩阵 (n_syn x n_syn)
        # similarity[i, j] 表示 target 的第 i 个协同与 ref 的第 j 个协同的相似度
        cost_matrix = np.dot(target_W.T, reference_W)
        
        # 使用匈牙利算法进行最优分配（最大化相似度之和）
        # 因为 linear_sum_assignment 是求最小代价，所以用 1 - similarity
        row_ind, col_ind = linear_sum_assignment(1 - cost_matrix)
        
        # 根据对齐索引重排 target_W
        aligned_W = np.zeros_like(target_W)
        for t_idx, r_idx in zip(row_ind, col_ind):
            aligned_W[:, r_idx] = target_W[:, t_idx]
            
        return aligned_W

    def _find_best_reference(self, all_ws: List[np.ndarray], subjects: List[str]) -> Tuple[np.ndarray, str]:
        """
        策略优化：中心受试者选择 (Center Subject Selection)
        计算所有受试者两两之间的相似度，选择与其他所有人平均相似度最高的那个作为 Reference。
        这能避免因为随机选择了质量差的第一个受试者作为基准而导致整体对齐失败。
        """
        n_subs = len(all_ws)
        if n_subs < 2:
            return all_ws[0], subjects[0]
            
        similarity_scores = np.zeros(n_subs)
        
        print("Selecting best reference subject (Center Subject)...")
        for i in range(n_subs):
            current_score = 0
            for j in range(n_subs):
                if i == j: continue
                
                # 计算 W_i 和 W_j 的最佳匹配相似度
                # 先对齐
                aligned_j = self._align_synergies(all_ws[j], all_ws[i])
                # 计算相似度 (对角线元素之和，即匹配对的余弦相似度总和)
                # 因为列向量已归一化，dot product 就是 cosine similarity
                sim_matrix = np.dot(aligned_j.T, all_ws[i])
                # 取对角线 (已对齐的对应协同)
                match_score = np.trace(sim_matrix)
                current_score += match_score
            
            similarity_scores[i] = current_score
            
        # 选择得分最高的索引
        best_idx = np.argmax(similarity_scores)
        print(f"Best reference found: {subjects[best_idx]} (Score: {similarity_scores[best_idx]:.2f})")
        
        return all_ws[best_idx], subjects[best_idx]

    def extract_global_synergy(self, train_items: List[Tuple[str, str]]) -> np.ndarray:
        """
        核心流水线：检索 -> 独立计算 -> 中心受试者选择 -> 对齐 -> 融合
        """
        # 1. 获取受试者列表
        subject_map = self._get_representative_trials(train_items)
        subjects = list(subject_map.keys())
        
        if not subjects:
            raise RuntimeError("No subjects found for global synergy extraction.")
        
        # 2. 独立计算每个受试者的 W
        all_ws = []
        for sub in subjects:
            print(f"Computing NMF for Subject: {sub}...")
            W = self._run_individual_nmf(sub, subject_map[sub])
            all_ws.append(W)
            
        # 3. 对齐处理 (使用中心受试者策略)
        # 寻找最佳基准
        reference_W, ref_sub_name = self._find_best_reference(all_ws, subjects)
        
        aligned_ws = []
        # 将包括 reference 自身在内的所有 W 都对齐到 reference_W
        # (虽然 reference 对齐自己是多余的，但为了逻辑统一和潜在的微小数值误差处理，统一过一遍)
        
        print(f"Aligning all subjects to reference: {ref_sub_name}...")
        for i, W in enumerate(all_ws):
            if subjects[i] == ref_sub_name:
                aligned_ws.append(W) # 自身直接添加
            else:
                aligned_W = self._align_synergies(W, reference_W)
                aligned_ws.append(aligned_W)
            
        # 4. 第四步：融合算法 (使用均值融合 Mean Fusion)
        # 也可以使用中位数融合以增强鲁棒性
        global_W = np.mean(np.stack(aligned_ws, axis=0), axis=0)
        
        # 最终归一化全局协同矩阵
        global_W = global_W / (np.linalg.norm(global_W, axis=0, keepdims=True) + 1e-8)
        
        print(f"Global Synergy Matrix computed. Shape: {global_W.shape}")
        return global_W
    
    def validate_global_synergy(self, global_W: np.ndarray, subject_id: str, trial_base: str) -> float:
        """
        验证通用协同矩阵在特定受试者上的重构效果。
        """
        emg_df, _ = self.data_io.read_trial(subject_id, trial_base)
        raw_data = emg_df[[c for c in emg_df.columns if c != "Header"]].to_numpy()
        V = get_envelope(raw_data, fs=self.fs)
        V_norm = (V - V.min(axis=0)) / (V.max(axis=0) - V.min(axis=0) + 1e-8)
        
        # 保持 global_W (Channels x Syn) 不变，求解对应的激活矩阵 H (Syn x Time)
        # 这是一个非负最小二乘问题
        from scipy.optimize import nnls # 修正：nnls 在 scipy.optimize 中
        X = V_norm.T # (Channels, Time)
        H = np.zeros((self.n_components, X.shape[1]))
        
        for i in range(X.shape[1]):
            h_i, _ = nnls(global_W, X[:, i])
            H[:, i] = h_i
            
        # 计算重构 VAF
        X_recon = np.dot(global_W, H)
        vaf = 1 - np.sum((X - X_recon)**2) / np.sum(X**2)
        return vaf

    def _align_align_synergies(self, target_W, reference_W):
        # 内部调用对齐逻辑
        return self._align_synergies(target_W, reference_W)

# ==========================================
# 测试主函数
# ==========================================
if __name__ == "__main__":
    import argparse
    import sys
    
    # 确保可以导入项目根目录模块
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if project_root not in sys.path:
        sys.path.append(project_root)
        
    from src.base_io import DataIO
    from src.utils.split import get_splits
    from src.config import Config
    
    def main():
        parser = argparse.ArgumentParser(description="Test Global Synergy Extraction")
        parser.add_argument("--dataset_root", type=str, default="./data", help="Path to dataset root")
        parser.add_argument("--dataset_type", type=str, default="treadmill", choices=["levelground", "treadmill"])
        parser.add_argument("--n_components", type=int, default=5, help="Number of synergies")
        args = parser.parse_args()
        
        # 1. 初始化配置和 IO
        if args.dataset_type == "treadmill":
            task_name = "ramp"
        else:
            task_name = "levelground"
            
        print(f"Initializing DataIO for task: {task_name}")
        data_io = DataIO(args.dataset_root, task_name)
        
        # 2. 获取训练集列表 (模拟真实场景)
        # 这里我们使用简单的随机划分，或者手动指定几个受试者
        # 为了演示，我们尝试获取所有受试者的数据
        subjects = data_io.list_subjects()
        print(f"Found {len(subjects)} subjects: {subjects}")
        
        train_items = []
        for sub in subjects:
            trials = data_io.list_trials(sub)
            if trials:
                # 每个受试者取前 2 个 trial 作为训练数据
                for t in trials[:2]:
                    train_items.append((sub, t))
        
        print(f"Collected {len(train_items)} training trials.")
        
        if not train_items:
            print("Error: No training items found. Please check dataset path.")
            return

        # 3. 初始化提取器
        extractor = GlobalSynergyExtractor(data_io, n_components=args.n_components)
        
        # 4. 执行提取
        print("\n=== Starting Global Synergy Extraction ===")
        global_W = extractor.extract_global_synergy(train_items)
        
        print("\n=== Global Synergy Matrix (First 5 rows) ===")
        print(np.round(global_W[:5, :], 4))
        
        # 5. 验证效果 (可选)
        print("\n=== Validating on first subject ===")
        test_sub, test_trial = train_items[0]
        vaf = extractor.validate_global_synergy(global_W, test_sub, test_trial)
        print(f"Reconstruction VAF on {test_sub}/{test_trial}: {vaf:.4%}")
        
        # 保存结果
        out_dir = "./outputs/fusion_nmf"
        os.makedirs(out_dir, exist_ok=True)
        np.savetxt(os.path.join(out_dir, "global_W.csv"), global_W, delimiter=",")
        print(f"\nSaved global W to {out_dir}/global_W.csv")

    main()