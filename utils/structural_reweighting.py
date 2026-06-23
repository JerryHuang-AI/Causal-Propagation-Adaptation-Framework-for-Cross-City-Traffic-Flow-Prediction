import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


def _to_numpy(array_like):
    if isinstance(array_like, np.ndarray):
        return array_like.astype(np.float32, copy=False)
    if torch.is_tensor(array_like):
        return array_like.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(array_like, dtype=np.float32)


def _safe_column_normalize(features):
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (features - mean) / std


def build_node_feature_matrix(train_windows, adj_matrix):
    """
    Build node-level descriptors from topology and traffic dynamics.
    Args:
        train_windows: [num_samples, seq_len, num_nodes] or [num_samples, seq_len, num_nodes, channels]
        adj_matrix: [num_nodes, num_nodes]
    Returns:
        features: [num_nodes, d]
    """
    windows = _to_numpy(train_windows)
    adj = _to_numpy(adj_matrix)

    if windows.ndim == 4:
        channel_idx = 1 if windows.shape[-1] >= 2 else 0
        windows = windows[..., channel_idx]
    if windows.ndim != 3:
        raise ValueError(f"Unexpected train window shape: {windows.shape}")

    # windows: [S, T, N]
    seq_profile_mean = windows.mean(axis=0).T
    seq_profile_std = windows.std(axis=0).T
    node_mean = windows.mean(axis=(0, 1), keepdims=False)
    node_std = windows.std(axis=(0, 1), keepdims=False)
    node_min = windows.min(axis=(0, 1), keepdims=False)
    node_max = windows.max(axis=(0, 1), keepdims=False)

    binary_adj = (adj > 0).astype(np.float32)
    out_degree = binary_adj.sum(axis=1)
    in_degree = binary_adj.sum(axis=0)
    two_hop_degree = (binary_adj @ binary_adj).sum(axis=1)
    self_loop = np.diag(binary_adj)

    topo_features = np.stack([out_degree, in_degree, two_hop_degree, self_loop], axis=1)
    stat_features = np.stack([node_mean, node_std, node_min, node_max], axis=1)
    features = np.concatenate([topo_features, stat_features, seq_profile_mean, seq_profile_std], axis=1)
    return _safe_column_normalize(features).astype(np.float32, copy=False)


def run_kmeans(features, num_clusters, seed=0, max_iters=100):
    features = _to_numpy(features)
    if num_clusters > features.shape[0]:
        raise ValueError(f"num_clusters={num_clusters} exceeds num_nodes={features.shape[0]}")

    kmeans = KMeans(
        n_clusters=num_clusters,
        random_state=seed,
        max_iter=max_iters,
        n_init=10,
    )
    labels = kmeans.fit_predict(features).astype(np.int64, copy=False)
    centroids = kmeans.cluster_centers_.astype(np.float32, copy=False)
    return labels, centroids


def align_clusters(source_centroids, target_centroids):
    source_centroids = _to_numpy(source_centroids)
    target_centroids = _to_numpy(target_centroids)

    src_norm = np.linalg.norm(source_centroids, axis=1, keepdims=True)
    tgt_norm = np.linalg.norm(target_centroids, axis=1, keepdims=True)
    src_norm[src_norm < 1e-6] = 1.0
    tgt_norm[tgt_norm < 1e-6] = 1.0

    cosine_sim = (source_centroids / src_norm) @ (target_centroids / tgt_norm).T
    cost_matrix = 1.0 - cosine_sim
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    mapping = np.zeros(source_centroids.shape[0], dtype=np.int64)
    mapping[row_ind] = col_ind
    return mapping, cost_matrix.astype(np.float32, copy=False)


def compute_inter_cluster_density(adj_matrix, labels, num_clusters):
    adj = _to_numpy(adj_matrix)
    labels = np.asarray(labels, dtype=np.int64)
    density = np.zeros((num_clusters, num_clusters), dtype=np.float32)

    for p in range(num_clusters):
        p_idx = np.where(labels == p)[0]
        if p_idx.size == 0:
            continue
        for q in range(num_clusters):
            q_idx = np.where(labels == q)[0]
            if q_idx.size == 0:
                continue
            block = adj[np.ix_(p_idx, q_idx)]
            density[p, q] = float(block.mean()) if block.size > 0 else 0.0

    return density


def apply_cross_city_structural_reweighting(
    source_base_adj,
    target_base_adj,
    source_train_windows,
    target_train_windows,
    num_clusters=8,
    epsilon=1e-6,
    seed=0,
    return_reweighted_adj=True,
):
    src_adj = _to_numpy(source_base_adj)
    tgt_adj = _to_numpy(target_base_adj)

    src_features = build_node_feature_matrix(source_train_windows, src_adj)
    tgt_features = build_node_feature_matrix(target_train_windows, tgt_adj)

    effective_clusters = max(1, min(int(num_clusters), src_features.shape[0], tgt_features.shape[0]))
    src_labels, src_centroids = run_kmeans(src_features, effective_clusters, seed=seed)
    tgt_labels, tgt_centroids = run_kmeans(tgt_features, effective_clusters, seed=seed)

    mapping, cost_matrix = align_clusters(src_centroids, tgt_centroids)
    aligned_src_labels = mapping[src_labels]

    omega_source = compute_inter_cluster_density(src_adj, aligned_src_labels, effective_clusters)
    omega_target = compute_inter_cluster_density(tgt_adj, tgt_labels, effective_clusters)
    gamma = omega_target / (omega_source + float(epsilon))
    gamma = np.clip(gamma, 0.0, 10.0).astype(np.float32, copy=False)

    metadata = {
        "source_labels": src_labels,
        "target_labels": tgt_labels,
        "aligned_source_labels": aligned_src_labels,
        "mapping": mapping,
        "cost_matrix": cost_matrix,
        "omega_source": omega_source,
        "omega_target": omega_target,
        "gamma": gamma,
        "num_clusters": effective_clusters,
    }

    if not return_reweighted_adj:
        return None, metadata

    reweighted_source = src_adj.copy()
    for i in range(reweighted_source.shape[0]):
        src_cluster_i = aligned_src_labels[i]
        for j in range(reweighted_source.shape[1]):
            if reweighted_source[i, j] <= 0:
                continue
            src_cluster_j = aligned_src_labels[j]
            reweighted_source[i, j] *= gamma[src_cluster_i, src_cluster_j]
    return torch.tensor(reweighted_source, dtype=torch.float32), metadata
