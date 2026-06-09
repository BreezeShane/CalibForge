from typing import List
import numpy as np
from sklearn.cluster import KMeans
from src.feature_selectors.base import BaseSelector

# TODO: 调研优化实现方案
# - 方案1: 维持当前实现
# - 方案2: 使用KMeans自带的 transform 方法配合 linear_sum_assignment 匈牙利匹配算法（需要研究验证是否有效可行）
# - 方案3: 改用 KMedoids 实现，直接以真实样本作为簇集合中心
class ClusteringSelector(BaseSelector):
    """基于特征空间聚类的样本筛选器"""

    def __init__(self, n_samples: int = 128, random_seed: int = 42) -> None:
        super().__init__(n_samples=n_samples)
        self.random_seed = random_seed

    def select(self, features: np.ndarray) -> List[int]:
        """
        Args:
            features: 全局特征大矩阵，形状: [Total_Samples, Feature_Dim]
        """
        total_samples = features.shape[0]

        if total_samples <= self.n_samples:
            raise RuntimeError(f"[Error] 候选样本总数 ({total_samples}) <= 目标校准集大小 ({self.n_samples})")

        print(f"[Selector] 开始对 {total_samples} 个样本进行特征聚类，目标簇数: {self.n_samples}...")
        kmeans = KMeans(
            n_clusters=self.n_samples,
            random_state=self.random_seed,
            n_init="auto"
        )
        cluster_labels = kmeans.fit_predict(features)
        centroids = kmeans.cluster_centers_

        selected_indices = []
        for i in range(self.n_samples):
            in_cluster_indices = np.where(cluster_labels == i)[0]
            if len(in_cluster_indices) == 0:
                continue

            cluster_features = features[in_cluster_indices]
            distances = np.linalg.norm(cluster_features - centroids[i], axis=1)
            closest_relative_idx = np.argmin(distances)

            closest_global_idx = in_cluster_indices[closest_relative_idx]
            selected_indices.append(int(closest_global_idx))

        return sorted(selected_indices)
