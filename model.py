import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.utils import from_scipy_sparse_matrix
import scipy.sparse as sp
import numpy as np
from torch_geometric.nn import GATConv, GCNConv
import math
from Series_Mix import TemporalLSTM
from DirectedGCNConv import DirectedGCNConv

class STGCN(nn.Module):
    def __init__(self, input_dim, lstm_hidden, temporal_dim=None, gcn_hidden=64, output_dim=64, args=None):
        super().__init__()
        self.input_dim = input_dim
        self.lstm_hidden = lstm_hidden
        self.gcn_hidden = gcn_hidden
        self.output_dim = output_dim
        self.args = args

        self.main_residual = nn.Sequential(
            nn.Linear(12, output_dim),
            nn.ReLU(),
        )
        # 时空主干：TemporalLSTM -> DirectedGCNConv
        temporal_out_dim = temporal_dim if temporal_dim is not None else output_dim
        self.temporal_encoder = TemporalLSTM(
            input_dim=1,
            lstm_hidden=lstm_hidden,
            output_dim=temporal_out_dim,
        )
        self.spatial_encoder = GCNModule(
            input_dim=temporal_out_dim,
            gcn_hidden=gcn_hidden,
            output_dim=output_dim,
            use_causal=True,
        )
        self.temporal_to_output = (
            nn.Linear(temporal_out_dim, output_dim) if temporal_out_dim != output_dim else nn.Identity()
        )

        self.fusion_dropout = nn.Dropout(0.1)
        self.fusion_gate = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
            nn.Sigmoid(),
        )
        self.fusion_ln = nn.LayerNorm(output_dim)

        # 保留这些字段，兼容 main.py 中参数组/消融引用
        self.global_residual_proj = nn.Linear(12, output_dim)
        self.global_residual_ln = nn.LayerNorm(output_dim)
        self.high_residual_proj = nn.Linear(output_dim, output_dim)
        self.low_residual_proj = nn.Linear(output_dim, output_dim)

        # Granger-MCI calibration: M_ij(x) = sigmoid(w_mod * C_ij(x) + b_mod).
        # Under the serial two-stage design, A_base already fixes edge existence, so M(.)
        # is a sample-wise strength calibration rather than a fusion of two views.
        # b_mod is initialised so that sigma(b_mod) ~ 0.88 (A_dyn ~ 0.88 * A_base at start);
        # this avoids the "halving everything" effect of b=0 while keeping a workable
        # slope sigma'(2) ~ 0.10 for the gate to learn from.
        self.mod_w = nn.Parameter(torch.tensor(1.0))
        self.mod_b = nn.Parameter(torch.tensor(2.0))
        # AR conditioning depth p_y on the target node j.
        self.short_term_max_lag = int(getattr(args, "short_term_max_lag", 2)) if args is not None else 2
        # Maximum propagation lag tau_max for testing X_i(t-tau) -> X_j(t).
        self.causal_tau_max = int(getattr(args, "causal_tau_max", 3)) if args is not None else 3
        # Lag used to gather j's other Granger parents into the conditioning set.
        self.pcmi_parent_lag = int(getattr(args, "pcmi_parent_lag", 1)) if args is not None else 1
        # If True, condition only on j's AR history (matches the previous lag-1 implementation).
        self.disable_pcmi_parents = bool(getattr(args, "disable_pcmi_parents", False)) if args is not None else False
        self.short_term_eps = 1e-6
        self.pcmi_ridge = float(getattr(args, "pcmi_ridge", 1e-3)) if args is not None else 1e-3
        self.struct_group_labels = None
        self.struct_gamma = None
        self.struct_reweight_lambda = 1.0
        # Lazy cache for per-node Granger parents (recomputed when A_base or road graph changes).
        self._parents_cache_key = None
        self._parents_idx = None
        self._parents_mask = None
        self._K_par_max = 0
        self._dyn_fallback_logged = False

    def _adj_matrix_to_edge_index(self, adj_matrix, return_weights=False):
        edge_indices = torch.nonzero(adj_matrix, as_tuple=True)
        edge_index = torch.stack([edge_indices[0], edge_indices[1]], dim=0)
        if return_weights:
            edge_weight = adj_matrix[edge_indices[0], edge_indices[1]]
            return edge_index, edge_weight
        return edge_index

    def set_structural_reweighting(
        self, group_labels=None, gamma_matrix=None, reweight_lambda: float = 1.0
    ):
        if group_labels is None or gamma_matrix is None:
            self.struct_group_labels = None
            self.struct_gamma = None
            self.struct_reweight_lambda = float(reweight_lambda)
            return
        labels = torch.as_tensor(group_labels, dtype=torch.long)
        gamma = torch.as_tensor(gamma_matrix, dtype=torch.float32)
        self.struct_group_labels = labels
        self.struct_gamma = gamma
        # lambda controls the degree to adopt reweighted messages (0=no reweight, 1=full reweight).
        self.struct_reweight_lambda = float(np.clip(reweight_lambda, 0.0, 1.0))

    def _apply_groupwise_reweight_after_dynamic(self, dyn_edge_weight, edge_index, B, N):
        if self.struct_group_labels is None or self.struct_gamma is None:
            return dyn_edge_weight
        if self.struct_group_labels.numel() != N:
            return dyn_edge_weight
        labels = self.struct_group_labels.to(edge_index.device)
        gamma = self.struct_gamma.to(edge_index.device)
        src = edge_index[0]
        dst = edge_index[1]
        edge_scale = gamma[labels[src], labels[dst]]
        lam = float(getattr(self, "struct_reweight_lambda", 1.0))
        mixed_scale = (1.0 - lam) + lam * edge_scale
        return dyn_edge_weight * mixed_scale.repeat(B)

    def _build_parent_buffer(self, base_adj, road_adj):
        """Per-node parents of j: k is a parent iff A_base[k, j] > 0 AND road[k, j] > 0.

        Returns padded tensors of shape [N, K_par_max] (indices, validity mask).
        """
        device = base_adj.device
        N = base_adj.size(0)
        parent_mat = (base_adj > 0) & (road_adj > 0)  # [N_src, N_dst]
        in_deg = parent_mat.sum(dim=0)  # [N_dst]
        K_par_max = int(in_deg.max().item()) if in_deg.numel() > 0 else 0
        if K_par_max == 0:
            return (
                torch.zeros((N, 0), dtype=torch.long, device=device),
                torch.zeros((N, 0), dtype=torch.bool, device=device),
                0,
            )
        parents_idx = torch.zeros((N, K_par_max), dtype=torch.long, device=device)
        parents_mask = torch.zeros((N, K_par_max), dtype=torch.bool, device=device)
        for j in range(N):
            k_list = torch.nonzero(parent_mat[:, j], as_tuple=False).flatten()
            n_k = k_list.numel()
            if n_k > 0:
                parents_idx[j, :n_k] = k_list
                parents_mask[j, :n_k] = True
        return parents_idx, parents_mask, K_par_max

    def _cached_parents(self, base_adj, road_adj):
        key = (base_adj.data_ptr(), road_adj.data_ptr(), base_adj.size(0))
        if self._parents_cache_key == key and self._parents_idx is not None:
            return self._parents_idx, self._parents_mask, self._K_par_max
        p_idx, p_mask, K = self._build_parent_buffer(base_adj, road_adj)
        self._parents_idx = p_idx
        self._parents_mask = p_mask
        self._K_par_max = K
        self._parents_cache_key = key
        return p_idx, p_mask, K

    def forward(self, x, edge_index_or_adj, causal_edge_index_or_adj):
        if x.dim() == 4:
            # 历史数据若仍为多通道，优先取原始通道
            x_main = x[..., 2] if x.size(-1) >= 3 else x[..., 0]
        else:
            x_main = x
        B, T, N = x_main.shape

        # 原始图
        if edge_index_or_adj.dim() == 2 and edge_index_or_adj.shape[0] == edge_index_or_adj.shape[1]:
            edge_index = self._adj_matrix_to_edge_index(edge_index_or_adj)
            road_adj_matrix = edge_index_or_adj
        else:
            edge_index = edge_index_or_adj
            road_adj_matrix = None
        edge_index = edge_index.to(x_main.device).long()

        # 因果图（A_base）
        causal_edge_index = None
        causal_edge_weight = None
        causal_adj_matrix = None
        if causal_edge_index_or_adj is not None:
            if causal_edge_index_or_adj.dim() == 2 and causal_edge_index_or_adj.shape[0] == causal_edge_index_or_adj.shape[1]:
                causal_adj_matrix = causal_edge_index_or_adj.to(x_main.device)
                causal_edge_index, causal_edge_weight = self._adj_matrix_to_edge_index(causal_edge_index_or_adj, return_weights=True)
            else:
                causal_edge_index = causal_edge_index_or_adj
            causal_edge_index = causal_edge_index.to(x_main.device).long()
            if causal_edge_weight is not None:
                causal_edge_weight = causal_edge_weight.to(x_main.device)

        # batched edge index
        E = edge_index.size(1)
        batch_offsets = (torch.arange(B, device=x_main.device) * N).repeat_interleave(E)
        batched_edge_index = edge_index.repeat(1, B) + batch_offsets.unsqueeze(0)

        batched_causal_edge_index = None
        batched_causal_edge_weight = None
        if causal_edge_index is not None:
            E_causal = causal_edge_index.size(1)
            causal_batch_offsets = (torch.arange(B, device=x_main.device) * N).repeat_interleave(E_causal)
            batched_causal_edge_index = causal_edge_index.repeat(1, B) + causal_batch_offsets.unsqueeze(0)
            if causal_edge_weight is not None:
                batched_causal_edge_weight = causal_edge_weight.repeat(B)

        # 动态因果图构造：A_dyn(x)=A_base ⊙ sigmoid(W_mod*C(x)+b_mod)
        if (causal_adj_matrix is not None) and (causal_edge_index is not None) and (causal_edge_weight is not None):
            dyn_edge_weight = self._build_dynamic_edge_weight(
                x_main, causal_adj_matrix, causal_edge_index, causal_edge_weight, road_adj_matrix
            )
            if dyn_edge_weight is not None:
                # 先动态门控，再进行跨域组级结构重加权。
                dyn_edge_weight = self._apply_groupwise_reweight_after_dynamic(
                    dyn_edge_weight, causal_edge_index, B, N
                )
                batched_causal_edge_weight = dyn_edge_weight

        # --- 时空主干：TemporalLSTM -> DirectedGCNConv ---
        temporal = self.temporal_encoder(x_main)  # [B,Ct,N]
        temporal_for_spatial = temporal.permute(0, 2, 1).reshape(B * N, -1)  # [B*N,Ct]
        spatial_nodes = self.spatial_encoder(
            temporal_for_spatial,
            batched_edge_index,
            B,
            N,
            batched_causal_edge_index,
            edge_weight=None,
            causal_edge_weight=batched_causal_edge_weight,
        )  # [B*N,C]
        spatial = spatial_nodes.reshape(B, N, -1).permute(0, 2, 1)  # [B,C,N]

        # --- normalize before fusion ---
        temporal_aligned = self.temporal_to_output(temporal.permute(0, 2, 1)).permute(0, 2, 1)
        temporal_norm = temporal_aligned
        spatial_norm = spatial

        spatial_bn = spatial_norm.permute(0, 2, 1)
        temporal_bn = temporal_norm.permute(0, 2, 1)
        gate = self.fusion_gate(torch.cat([spatial_bn, temporal_bn], dim=-1)).permute(0, 2, 1)
        fused = gate * spatial_norm + (1.0 - gate) * temporal_norm
        fused = fused + 0.25 * self.high_residual_proj(spatial_bn).permute(0, 2, 1)
        fused = fused + 0.15 * self.low_residual_proj(temporal_bn).permute(0, 2, 1)

        x_residual = x_main.permute(0, 2, 1)
        fused = fused + 0.15 * self.global_residual_ln(self.global_residual_proj(x_residual)).permute(0, 2, 1)
        fused = fused + 0.1 * self.main_residual(x_residual).permute(0, 2, 1)
        fused = F.gelu(self.fusion_ln(fused.permute(0, 2, 1)).permute(0, 2, 1))
        fused = self.fusion_dropout(fused)

        return fused, temporal_norm, spatial_norm

    def _build_dynamic_edge_weight(self, low_src, base_adj, edge_index, base_edge_weight, road_adj_matrix=None):
        """Granger-MCI multi-lag conditional MI for dynamic edge weights.

        Pipeline:
          1. Pre-prune candidate edges to 1-hop road neighbours (PCMCI physical locality);
             non-1-hop edges in A_base keep their static weight unchanged.
          2. Build the conditioning set Z = {j's AR up to depth p_y} ∪
             {j's other Granger parents at lag tau_par} (the parent (i, *) being tested is
             zeroed out per-edge).
          3. For each propagation lag tau ∈ {1, ..., tau_max}, residualise X_i(t-tau)
             and X_j(t) against Z, compute partial correlation, and convert to Gaussian
             conditional MI.
          4. Aggregate across lags by element-wise max (strongest evidence wins).
          5. Apply the multiplicative gate M = sigmoid(w_mod * C + b_mod) and multiply
             with A_base entrywise.
        """
        try:
            B, T, N = low_src.shape
            E = edge_index.size(1)
            device = low_src.device
            if E == 0 or T < 4 or road_adj_matrix is None:
                return base_edge_weight.repeat(B)

            src = edge_index[0]
            dst = edge_index[1]

            # (1) Pre-prune to 1-hop road neighbours.
            road_bool = road_adj_matrix.to(device) > 0
            hop1 = road_bool[src, dst]
            if not hop1.any():
                return base_edge_weight.repeat(B)
            src_h = src[hop1]
            dst_h = dst[hop1]
            base_w_h = base_edge_weight[hop1]
            E1 = src_h.numel()

            # (2) Pick lags and verify the window admits a valid regression.
            tau_max = max(1, min(self.causal_tau_max, T - 3))
            p_y = max(1, min(self.short_term_max_lag, T - tau_max - 1))
            tau_par = max(1, min(self.pcmi_parent_lag, T - 1))
            base_offset = max(tau_max, p_y, tau_par)
            L = T - base_offset
            if L < 4:
                return base_edge_weight.repeat(B)

            # (3a) j's AR conditioning, shape [B, L, E1, p_y].
            ar_slices = [low_src[:, base_offset - s:T - s, dst_h] for s in range(1, p_y + 1)]
            z_ar = torch.stack(ar_slices, dim=-1)

            # (3b) Other Granger parents of j at lag tau_par, with (i, *) zeroed out.
            if self.disable_pcmi_parents:
                z = z_ar
            else:
                p_idx, p_mask, K_par_max = self._cached_parents(base_adj, road_adj_matrix)
                if K_par_max == 0:
                    z = z_ar
                else:
                    parent_ids = p_idx[dst_h]                          # [E1, K_par_max]
                    parent_valid = p_mask[dst_h]                       # [E1, K_par_max]
                    exclude_i = parent_ids.eq(src_h.unsqueeze(1))
                    parent_valid = parent_valid & ~exclude_i
                    safe_parent_ids = parent_ids.clamp(min=0)
                    par_window = low_src[:, base_offset - tau_par:T - tau_par, :]   # [B, L, N]
                    z_par = par_window[:, :, safe_parent_ids]          # [B, L, E1, K_par_max]
                    z_par = z_par * parent_valid.to(z_par.dtype).unsqueeze(0).unsqueeze(0)
                    z = torch.cat([z_ar, z_par], dim=-1)

            # (4) Batched ridge OLS: residualise y (independent of tau) once.
            Kz = z.size(-1)
            z_vec = z.permute(0, 2, 1, 3).reshape(B * E1, L, Kz)
            yj = low_src[:, base_offset:T, dst_h]                       # [B, L, E1]
            y_vec = yj.permute(0, 2, 1).reshape(B * E1, L, 1)

            eye = torch.eye(Kz, device=device, dtype=low_src.dtype).unsqueeze(0).expand(B * E1, -1, -1)
            ztz = torch.bmm(z_vec.transpose(1, 2), z_vec) + self.pcmi_ridge * eye
            beta_y = torch.linalg.solve(ztz, torch.bmm(z_vec.transpose(1, 2), y_vec))
            ry = y_vec - torch.bmm(z_vec, beta_y)
            ry0 = ry - ry.mean(dim=1, keepdim=True)
            rystd = torch.sqrt(torch.clamp((ry0 ** 2).mean(dim=1), min=self.short_term_eps))

            # (5) For each lag, residualise X_i(t-tau) and compute partial correlation.
            c_per_lag = []
            for tau in range(1, tau_max + 1):
                xi = low_src[:, base_offset - tau:T - tau, src_h]       # [B, L, E1]
                x_vec = xi.permute(0, 2, 1).reshape(B * E1, L, 1)
                beta_x = torch.linalg.solve(ztz, torch.bmm(z_vec.transpose(1, 2), x_vec))
                rx = x_vec - torch.bmm(z_vec, beta_x)
                rx0 = rx - rx.mean(dim=1, keepdim=True)
                rxstd = torch.sqrt(torch.clamp((rx0 ** 2).mean(dim=1), min=self.short_term_eps))
                rho = (rx0 * ry0).mean(dim=1) / (rxstd * rystd + self.short_term_eps)
                rho = torch.clamp(rho.squeeze(-1), -0.999, 0.999)
                c_per_lag.append(-0.5 * torch.log1p(-rho * rho + self.short_term_eps))

            c_h = torch.relu(torch.stack(c_per_lag, dim=-1).amax(dim=-1)).view(B, E1)

            # (6) Gate and scatter back. Non-1-hop edges retain A_base unchanged.
            m_h = torch.sigmoid(self.mod_w * c_h + self.mod_b)
            dyn_h = base_w_h.unsqueeze(0) * m_h
            dyn_full = base_edge_weight.unsqueeze(0).expand(B, -1).clone()
            dyn_full[:, hop1] = dyn_h
            return dyn_full.reshape(-1)
        except Exception as exc:
            if not self._dyn_fallback_logged:
                print(f"[Granger-MCI] dynamic edge fallback to A_base, reason: {exc!r}")
                self._dyn_fallback_logged = True
            return base_edge_weight.repeat(low_src.size(0))

class GradReverse(torch.autograd.Function):
    """
    梯度反转(用于对抗)
    """
    @staticmethod
    def forward(ctx, x, constant):
        ctx.constant = constant
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        grad_output = grad_output.neg() * ctx.constant

        return grad_output, None
    @staticmethod
    def grad_reverse(x, constant):
        return GradReverse.apply(x, constant)

class Domain_classifier_DG(nn.Module):
    """域分类器（支持三维输入）- 简化2层版本
    功能：处理 [batch_size, encode_dim, numnodes] 输入
    原理：维度合并 + 特征压缩 + 对抗训练
    """
    def __init__(self, num_class, encode_dim):
        """初始化域分类器
        Args:
            num_class (int): 域的数量(如2个域对应num_class=2)
            encode_dim (int): 输入特征维度
        """
        super().__init__()
        self.num_class = num_class
        self.encode_dim = encode_dim


        self.fc1 = nn.Linear(self.encode_dim, 16)  # 输入层 → 隐藏层
        self.fc2 = nn.Linear(16, num_class)        # 隐藏层 → 输出层

        # 权重初始化优化
        self._init_weights()
    
    def _init_weights(self):
        """Xavier权重初始化，提高训练稳定性"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            # LayerNorm 通常不需要显式初始化权重偏置（默认为1/0），保留默认

    def forward(self, input, constant, Reverse):
        """前向传播（三维输入处理）- 简化2层版本
        Args:
            input (Tensor):   [batch_size, encode_dim, numnodes]
            constant (float): 梯度反转系数
            Reverse (bool):   梯度方向标志
        Returns:
            logits (Tensor): 域分类概率 [batch_size * numnodes, num_class]
        """
        # === 维度合并 ===
        # 将 batch_size 和 numnodes 维度合并为单一维度
        # 原始维度: [batch_size, encode_dim, numnodes]
        input = input.permute(0, 2, 1)  # 变为 [batch_size, numnodes, encode_dim]
        batch_size, num_nodes, feat_dim = input.shape
        input = input.reshape(-1, feat_dim)  # [batch_size * numnodes, encode_dim]

        # === 梯度反转层（GRL）===
        # 确保constant是torch.Tensor类型
        if isinstance(constant, (np.floating, float)):
            constant = torch.tensor(constant, dtype=torch.float32, device=input.device)

        if Reverse:
            input = GradReverse.grad_reverse(input, constant)

        # === 特征变换（2层简化版本）===
        logits = torch.tanh(self.fc1(input))
        logits = self.fc2(logits)
        logits = F.log_softmax(logits, 1)

        return logits

class GCNModule(nn.Module):
    """GCN模块: use_causal=True 时采用普通图+因果图的混合两层传播"""
    def __init__(self, input_dim, gcn_hidden, output_dim, use_causal=True):
        super().__init__()
        if use_causal:
            # 混合结构：第一层普通图卷积，第二层因果图卷积
            self.gcn1 = GCNConv(input_dim, gcn_hidden)
            self.gcn2 = DirectedGCNConv(gcn_hidden, output_dim)
        else:
            # 不使用因果图：两层都使用普通GCNConv
            self.gcn1 = GCNConv(input_dim, gcn_hidden)
            self.gcn2 = GCNConv(gcn_hidden, output_dim)
        
        self.dropout = nn.Dropout(0.1)
        self.post_residual_ln = nn.LayerNorm(gcn_hidden)
        self.post_residual_dropout = nn.Dropout(0.1)
        self.spatial_ffn = nn.Sequential(
            nn.Linear(output_dim, output_dim * 4),
            nn.ReLU(inplace=True),
            nn.Linear(output_dim * 4, output_dim),
        )
        self.spatial_ffn_dropout = nn.Dropout(0.1)
        self.output_ln = nn.LayerNorm(output_dim)
        self.output_relu = nn.ReLU()
        self.residual_proj = nn.Linear(input_dim, gcn_hidden)  # 局部残差投影到第一层输出维度
        self.global_residual_proj = nn.Linear(input_dim, output_dim)  # 贯穿两层GCN的全局残差
        self.use_causal = use_causal

    def forward(self, x, edge_index, B, N, causal_edge_index, edge_weight=None, causal_edge_weight=None):
        x_input = x
        
        if self.use_causal and causal_edge_index is not None:
            # 混合结构：第一层走普通图，第二层走因果图
            x_gcn1 = self.gcn1(x, edge_index, edge_weight=edge_weight)
            x_gcn1 = x_gcn1.reshape(B, N, -1)  # 依赖外部batch offset处理
            x_gcn1 = F.gelu(x_gcn1)  # 统一使用GELU
            x_gcn1 = self.dropout(x_gcn1)
            
            # 局部残差连接 - 从输入到第一层输出
            residual = self.residual_proj(x_input)
            residual = residual.reshape(B, N, -1)
            x_gcn1 = x_gcn1 + 0.3 * residual  # 局部残差，强度为0.4（推荐范围0.3-0.5）
            x_gcn1 = self.post_residual_ln(x_gcn1)
            x_gcn1 = self.post_residual_dropout(x_gcn1)
            
            # 第二层走因果图卷积
            x_gcn1_reshaped = x_gcn1.reshape(B * N, -1)  # 依赖外部batch offset处理
            spatial = self.gcn2(x_gcn1_reshaped, causal_edge_index, edge_weight=causal_edge_weight)
            spatial = F.gelu(spatial)  # 统一使用GELU
        else:
            # 不使用因果图：两层都使用基础图
            # 第一层
            x_gcn1 = self.gcn1(x, edge_index, edge_weight=edge_weight)
            x_gcn1 = x_gcn1.reshape(B, N, -1)  # 依赖外部batch offset处理
            x_gcn1 = F.gelu(x_gcn1)  # 统一使用GELU
            x_gcn1 = self.dropout(x_gcn1)
            
            # 局部残差连接 - 从输入到第一层输出
            residual = self.residual_proj(x_input)
            residual = residual.reshape(B, N, -1)
            x_gcn1 = x_gcn1 + 0.3 * residual  # 局部残差，强度为0.4（推荐范围0.3-0.5）
            x_gcn1 = self.post_residual_ln(x_gcn1)
            x_gcn1 = self.post_residual_dropout(x_gcn1)
            
            # 第二层
            x_gcn1_reshaped = x_gcn1.reshape(B * N, -1)  # 依赖外部batch offset处理
            spatial = self.gcn2(x_gcn1_reshaped, edge_index, edge_weight=edge_weight)
            spatial = F.gelu(spatial)  # 统一使用GELU
        spatial = spatial.reshape(B, N, -1)
        spatial_ffn_out = self.spatial_ffn(spatial)
        spatial = spatial + 0.1 * self.spatial_ffn_dropout(spatial_ffn_out)
        # 跨两层GCN并贯穿到FFN后的全局残差。
        global_residual = self.global_residual_proj(x_input).reshape(B, N, -1)
        spatial = spatial + 0.1 * global_residual
        spatial = self.output_ln(spatial)
        spatial = self.output_relu(spatial)
        spatial = spatial.reshape(B * N, -1)
        return spatial

class SpeedPredictor(nn.Module):
    """Light per-node head: one residual MLP block + graph-level mean pooling."""

    def __init__(self, input_dim, hidden_dim=None, out_steps=12, dropout=0.1, global_pool_weight=0.35):
        super().__init__()
        hidden_dim = hidden_dim or max(96, input_dim)
        self.out_steps = out_steps
        self.global_pool_weight = global_pool_weight
        mid_dim = hidden_dim + hidden_dim // 2

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.in_ln = nn.LayerNorm(hidden_dim)
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.global_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_steps)

    def forward(self, x):
        # x: [B, C, N] -> [B, N, C]
        h = self.in_ln(self.in_proj(x.permute(0, 2, 1)))
        g = self.global_proj(h.mean(dim=1, keepdim=True))
        h = h + self.global_pool_weight * g
        h = self.ln1(h + self.block1(h))
        out = self.out_proj(h)
        return out.permute(0, 2, 1)

def pyg_adj_to_edge_index(adj_matrix):
    """
    将邻接矩阵转换为PyTorch Geometric的edge_index格式
    Args:
        adj_matrix: [N, N] 邻接矩阵
    Returns:
        edge_index: [2, E] 边索引
    """
    if torch.is_tensor(adj_matrix):
        if adj_matrix.is_cuda:
            adj_matrix = adj_matrix.cpu()
        adj_matrix = adj_matrix.numpy()

    sparse_adj = sp.coo_matrix(adj_matrix)
    edge_index, _ = from_scipy_sparse_matrix(sparse_adj)

    # 确保返回的edge_index是正确的格式
    if edge_index.dim() == 1:
        edge_index = edge_index.view(2, -1)
    elif edge_index.dim() == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    return edge_index
