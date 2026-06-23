import argparse
import torch
import torch.nn.functional as F
import time
import os
import contextlib   
import torch.optim as optim
import matplotlib.pyplot as plt
from utils.funcs import load_data, load_all_adj, masked_loss, horizon_mape_percent, print_mape_table
from utils.structural_reweighting import apply_cross_city_structural_reweighting
from model import STGCN, SpeedPredictor, pyg_adj_to_edge_index, Domain_classifier_DG
import torch.nn as nn
import numpy as np

# === 新增：模块消融工具开始 ===
def _zero_like_output(output):
    if isinstance(output, tuple):
        return tuple(torch.zeros_like(o) if torch.is_tensor(o) else o for o in output)
    if torch.is_tensor(output):
        return torch.zeros_like(output)
    return output

def _make_zero_output_hook():
    def hook(module, inputs, output):
        return _zero_like_output(output)
    return hook

@contextlib.contextmanager
def ablate_module(module):
    hook = module.register_forward_hook(_make_zero_output_hook())
    try:
        yield
    finally:
        hook.remove()

def eval_val_target_mae_once():
    pre_domain_classifier.eval()
    domain_classifier.eval()
    pre_feature_projector.eval()
    source_STGCN.eval()
    target_STGCN.eval()
    speed_predictor1.eval()
    speed_predictor2.eval()
    maes = []
    with torch.no_grad():
        t_iter = iter(t_val_dataloader.get_iterator())
        for s_feat, s_label in s_val_dataloader.get_iterator():
            try:
                t_feat, t_label = next(t_iter)
            except StopIteration:
                t_iter = iter(t_val_dataloader.get_iterator())
                t_feat, t_label = next(t_iter)

            s_feat = torch.FloatTensor(s_feat).to(device)
            s_label = torch.FloatTensor(s_label).to(device)
            t_feat = torch.FloatTensor(t_feat).to(device)
            t_label = torch.FloatTensor(t_label).to(device)

            s_pre = map_features_with_pre_fc(s_feat)
            t_pre = map_features_with_pre_fc(t_feat)
            s_fused, s_temporal_branch, s_spatial_branch = source_STGCN(s_pre, s_adj, s_causal_adj)
            t_fused, t_temporal_branch, t_spatial_branch = target_STGCN(t_pre, t_adj, t_causal_adj)

            t_pred = speed_predictor2(t_fused)

            if t_scaler is not None:
                t_pred = t_scaler.inverse_transform(t_pred)
                t_label = t_scaler.inverse_transform(t_label)

            mae_val, _, _ = masked_loss(t_pred, t_label)
            maes.append(mae_val.item())
    return float(np.mean(maes)) if len(maes) > 0 else float('nan')

def run_module_ablation():
    print("=== 模块消融评估（目标域验证） ===")
    base_mae = eval_val_target_mae_once()
    print(f"[ablation] baseline MAE={base_mae:.4f}")

    modules_to_check = {
        'src.global_residual_proj': source_STGCN.global_residual_proj,
        'src.global_residual_ln': source_STGCN.global_residual_ln,
        'src.high_residual_proj': source_STGCN.high_residual_proj,
        'src.low_residual_proj': source_STGCN.low_residual_proj,
        'tgt.global_residual_proj': target_STGCN.global_residual_proj,
        'tgt.global_residual_ln': target_STGCN.global_residual_ln,
        'tgt.high_residual_proj': target_STGCN.high_residual_proj,
        'tgt.low_residual_proj': target_STGCN.low_residual_proj,
        'speed_predictor2': speed_predictor2,
        'domain_classifier': domain_classifier,
        'pre_domain_classifier': pre_domain_classifier,
        'pre_feature_projector': pre_feature_projector,
    }

    impact = []
    for name, mod in modules_to_check.items():
        try:
            with ablate_module(mod):
                mae = eval_val_target_mae_once()
            delta = mae - base_mae if (not np.isnan(mae) and not np.isnan(base_mae)) else float('nan')
            impact.append((name, delta, mae))
            print(f"[ablation] {name:30s} ΔMAE={delta:.4f} (MAE={mae:.4f})")
        except Exception as e:
            print(f"[ablation] {name:30s} 跳过，原因: {e}")

    # 排序并汇总
    impact = [x for x in impact if not np.isnan(x[1])]
    impact.sort(key=lambda x: x[1], reverse=True)
    print("=== 消融影响排序（ΔMAE降序） ===")
    for name, delta, mae in impact:
        print(f"{name:30s} ΔMAE={delta:.4f} | MAE={mae:.4f}")

# === 新增：模块消融工具结束 ===
# === 参数更新检查工具 ===
def module_checksum(module):
    with torch.no_grad():
        total = 0.0
        for p in module.parameters(recurse=True):
            if p is not None:
                total += p.detach().double().sum().item()
        return float(total)

class ResidualPreFeatureProjector(nn.Module):
    """Residual pre-FC over the temporal dimension."""

    def __init__(self, seq_len):
        super().__init__()
        self.delta_proj = nn.Linear(seq_len, seq_len)
        with torch.no_grad():
            self.delta_proj.weight.zero_()
            self.delta_proj.bias.zero_()

    def forward(self, x):
        delta = self.delta_proj(x.transpose(-1, -2))
        delta = delta.transpose(-1, -2)
        return x + delta

def map_features_with_pre_fc(x):
    """Map raw node features with Pre FC before ST-NET."""
    return pre_feature_projector(x)


def compute_structural_reweighting_metadata(
    args,
    s_train_dataloader,
    t_train_dataloader,
    s_adj,
    t_adj,
    s_causal_adj,
    t_causal_adj,
):
    if getattr(args, "disable_struct_reweight", False):
        print("Cross-city structural reweighting disabled.")
        return None

    print("Applying cross-city structural reweighting...")
    _, metadata = apply_cross_city_structural_reweighting(
        source_base_adj=s_causal_adj,
        target_base_adj=t_causal_adj,
        source_train_windows=s_train_dataloader.xs,
        target_train_windows=t_train_dataloader.xs,
        num_clusters=args.struct_reweight_clusters,
        epsilon=args.struct_reweight_eps,
        seed=args.seed,
        return_reweighted_adj=False,
    )

    gamma = metadata["gamma"]
    mapping = metadata["mapping"]
    print(
        "Structural reweighting summary | "
        f"K={metadata['num_clusters']} | "
        f"gamma[min={gamma.min():.4f}, mean={gamma.mean():.4f}, max={gamma.max():.4f}]"
    )
    print(f"Aligned source->target clusters: {mapping.tolist()}")
    # Pseudo target cluster labels and gamma are computed once here and held
    # fixed for the entire training run (no epoch-wise re-clustering).
    return metadata


def attach_structural_reweighting_to_model(model, metadata):
    if metadata is None:
        return
    lambda_strength = float(getattr(args, "struct_reweight_lambda", 1.0))
    model.set_structural_reweighting(
        group_labels=metadata["aligned_source_labels"],
        gamma_matrix=metadata["gamma"],
        reweight_lambda=lambda_strength,
    )
    print(
        "Source STGCN enabled post-dynamic structural reweighting "
        f"(lambda={lambda_strength:.3f})."
    )


def arg_parse(parser):
    parser = argparse.ArgumentParser()  # 在函数内初始化
    parser.add_argument('--dataset', type=str, default='4', help='dataset')
    parser.add_argument('--seed', type=int, default=0, help='seed')
    parser.add_argument('--division_seed', type=int, default=0, help='division_seed')
    parser.add_argument('--model', type=str, default='DASTNet', help='model')
    parser.add_argument('--labelrate', type=float, default=100, help='percent')
    parser.add_argument('--patience', type=int, default=15, help='patience')
    parser.add_argument("--input_dim", type=int, default=1)
    parser.add_argument("--lstm_hidden", type=int, default=64)
    parser.add_argument("--gcn_hidden", type=int, default=64)
    parser.add_argument("--temporal_dim", type=int, default=64)
    parser.add_argument("--output_dim", type=int, default=64)
    parser.add_argument("--theta", type=float, default=1)
    parser.add_argument("--p", type=float, default=1)
    parser.add_argument("--q", type=float, default=1)
    parser.add_argument("--learning_rate", "--lr", type=float, default=1e-4)
    parser.add_argument("--epoch", type=int, default=300)
    parser.add_argument('--device', type=int, default=0, help='CUDA Device')
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seq_len", type=int, default=12)
    parser.add_argument("--pre_len", type=int, default=12)
    parser.add_argument("--split_ratio", type=float, default=0.7)
    parser.add_argument("--normalize", type=bool, default=True)
    parser.add_argument("--short_term_max_lag", type=int, default=2)
    parser.add_argument("--pcmi_spatial_topk", type=int, default=1)
    parser.add_argument("--pcmi_update_every", type=int, default=4)
    parser.add_argument("--pcmi_ridge", type=float, default=1e-3)
    parser.add_argument("--causal_tau_max", type=int, default=3,
                        help="Granger-MCI max propagation lag tau_max for sample-wise testing.")
    parser.add_argument("--pcmi_parent_lag", type=int, default=1,
                        help="Lag used to gather j's other Granger parents into MCI conditioning set.")
    parser.add_argument("--disable_pcmi_parents", action="store_true",
                        help="Disable parent-set conditioning in MCI (AR-only fallback).")
    parser.add_argument("--struct_reweight_clusters", type=int, default=5)
    parser.add_argument("--struct_reweight_eps", type=float, default=1e-6)
    parser.add_argument("--struct_reweight_lambda", type=float, default=0.8)
    parser.add_argument("--disable_struct_reweight", action="store_true")
    parser.add_argument("--domain_loss_weight", type=float, default=0.1)
    parser.add_argument("--domain_source_ratio", type=float, default=0.4)
    parser.add_argument("--domain_target_ratio", type=float, default=0.6)
    parser.add_argument("--pre_domain_warmup_epochs", type=int, default=5)
    parser.add_argument("--grl_lambda_max", type=float, default=1.0)
    parser.add_argument("--grl_gamma", type=float, default=8.0)
    parser.add_argument("--grad_clip_norm", type=float, default=5.0)
    parser.add_argument("--source-dataset", type=str, default="7", help="源域数据集编号")
    parser.add_argument("--target-dataset", type=str, default="8", help="目标域数据集编号")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best_model_pems07_08.pth",
        help="最佳模型保存/测试加载路径",
    )
    return parser.parse_args()

def train(
    dur,
    s_train_dataloader,
    t_train_dataloader,
    s_val_dataloader,
    t_val_dataloader,
    source_STGCN,
    target_STGCN,
    speed_predictor1,
    speed_predictor2,
    optimizer_G,
    optimizer_D,
    total_step,
    start_step,
    grl_on_this_epoch,
):
    t0 = time.time()
    train_mae, val_mae, train_rmse, val_rmse = [], [], [], []
    pre_acc_hist, post_acc_hist = [], []

    domain_classifier.train()
    pre_domain_classifier.train()
    pre_feature_projector.train()
    source_STGCN.train()
    target_STGCN.train()
    speed_predictor1.train()
    speed_predictor2.train()

    # 源域主导：以源域batch数为训练步数，目标域仅做循环补齐。
    s_iter = iter(s_train_dataloader.get_iterator())
    t_iter = iter(t_train_dataloader.get_iterator())
    num_s_batches = s_train_dataloader.get_num_batch()
    for i in range(num_s_batches):
        try:
            s_feat, s_label = next(s_iter)
        except StopIteration:
            s_iter = iter(s_train_dataloader.get_iterator())
            s_feat, s_label = next(s_iter)
        try:
            t_feat, t_label = next(t_iter)
        except StopIteration:
            t_iter = iter(t_train_dataloader.get_iterator())
            t_feat, t_label = next(t_iter)

        s_feat = torch.as_tensor(s_feat, dtype=torch.float32, device=device)
        s_label = torch.as_tensor(s_label, dtype=torch.float32, device=device)
        t_feat = torch.as_tensor(t_feat, dtype=torch.float32, device=device)
        t_label = torch.as_tensor(t_label, dtype=torch.float32, device=device)

        post_reverse = True
        pre_reverse = bool(grl_on_this_epoch)
        p = float(i + start_step) / max(1, total_step)
        constant = float(getattr(args, "grl_lambda_max", 1.0)) * (
            2.0 / (1.0 + np.exp(-float(getattr(args, "grl_gamma", 8.0)) * p)) - 1.0
        )

        # ========= Step 1: 更新域分类器 D（特征detach，不更新主干） =========
        optimizer_D.zero_grad(set_to_none=True)
        s_pre = map_features_with_pre_fc(s_feat)
        t_pre = map_features_with_pre_fc(t_feat)
        s_fused, _, _ = source_STGCN(s_pre, s_adj, s_causal_adj)
        t_fused, _, _ = target_STGCN(t_pre, t_adj, t_causal_adj)

        s_pred_pre = pre_domain_classifier(s_pre.detach(), constant, False)
        s_lab_pre = torch.zeros(s_pred_pre.size(0), dtype=torch.long, device=device)
        src_pre_dom_loss = F.nll_loss(s_pred_pre, s_lab_pre, reduction="mean")
        s_pre_acc = (
            s_pred_pre.max(1, keepdim=True)[1]
            .eq(s_lab_pre.view_as(s_pred_pre.max(1, keepdim=True)[1]))
            .float()
            .mean()
            .item()
        )
        t_pred_pre = pre_domain_classifier(t_pre.detach(), constant, False)
        t_lab_pre = torch.ones(t_pred_pre.size(0), dtype=torch.long, device=device)
        tgt_pre_dom_loss = F.nll_loss(t_pred_pre, t_lab_pre, reduction="mean")
        t_pre_acc = (
            t_pred_pre.max(1, keepdim=True)[1]
            .eq(t_lab_pre.view_as(t_pred_pre.max(1, keepdim=True)[1]))
            .float()
            .mean()
            .item()
        )
        pre_acc = 0.5 * (s_pre_acc + t_pre_acc)
        pre_domain_loss = 0.5 * (src_pre_dom_loss + tgt_pre_dom_loss)

        s_pred = domain_classifier(s_fused.detach(), constant, False)
        s_lab = torch.zeros(s_pred.size(0), dtype=torch.long, device=device)
        src_dom_loss = F.nll_loss(s_pred, s_lab, reduction="mean")
        s_acc = (
            s_pred.max(1, keepdim=True)[1]
            .eq(s_lab.view_as(s_pred.max(1, keepdim=True)[1]))
            .float()
            .mean()
            .item()
        )
        tgt_pred = domain_classifier(t_fused.detach(), constant, False)
        tgt_lab = torch.ones(tgt_pred.size(0), dtype=torch.long, device=device)
        tgt_dom_loss = F.nll_loss(tgt_pred, tgt_lab, reduction="mean")
        t_acc = (
            tgt_pred.max(1, keepdim=True)[1]
            .eq(tgt_lab.view_as(tgt_pred.max(1, keepdim=True)[1]))
            .float()
            .mean()
            .item()
        )
        post_acc = 0.5 * (s_acc + t_acc)
        post_domain_loss = 0.5 * (src_dom_loss + tgt_dom_loss)
        loss_D = 0.5 * (pre_domain_loss + post_domain_loss)
        loss_D.backward()
        optimizer_D.step()

        # ========= Step 2: 更新主干/预测器 G（冻结D，仅通过对抗梯度更新特征） =========
        for p_d in pre_domain_classifier.parameters():
            p_d.requires_grad_(False)
        for p_d in domain_classifier.parameters():
            p_d.requires_grad_(False)

        optimizer_G.zero_grad(set_to_none=True)

        if pre_reverse:
            s_pred_pre_adv = pre_domain_classifier(s_pre, constant, True)
            t_pred_pre_adv = pre_domain_classifier(t_pre, constant, True)
            pre_domain_loss_adv = 0.5 * (
                F.nll_loss(s_pred_pre_adv, s_lab_pre, reduction="mean")
                + F.nll_loss(t_pred_pre_adv, t_lab_pre, reduction="mean")
            )
        else:
            pre_domain_loss_adv = torch.zeros((), device=device)

        s_pred_adv = domain_classifier(s_fused, constant, post_reverse)
        t_pred_adv = domain_classifier(t_fused, constant, post_reverse)
        post_domain_loss_adv = 0.5 * (
            F.nll_loss(s_pred_adv, s_lab, reduction="mean")
            + F.nll_loss(t_pred_adv, tgt_lab, reduction="mean")
        )
        domain_loss = 0.5 * (pre_domain_loss_adv + post_domain_loss_adv)
        pre_acc_hist.append(pre_acc)
        post_acc_hist.append(post_acc)

        s_pred_speed = speed_predictor1(s_fused)
        t_pred_speed = speed_predictor2(t_fused)
        if s_scaler is not None:
            s_pred_speed = s_scaler.inverse_transform(s_pred_speed)
            s_label = s_scaler.inverse_transform(s_label)
        if t_scaler is not None:
            t_pred_speed = t_scaler.inverse_transform(t_pred_speed)
            t_label = t_scaler.inverse_transform(t_label)

        s_mae_train, s_rmse_train, _ = masked_loss(s_pred_speed, s_label)
        t_mae_train, t_rmse_train, _ = masked_loss(t_pred_speed, t_label)

        mae_train = 0.1 * s_mae_train + 0.9 * t_mae_train
        domain_loss_weight = float(getattr(args, "domain_loss_weight", 0.1))
        loss = mae_train + domain_loss_weight * domain_loss
        loss.backward()
        grad_clip = float(getattr(args, "grad_clip_norm", 5.0))
        if grad_clip > 0:
            g_params = []
            for group in optimizer_G.param_groups:
                g_params.extend(group["params"])
            torch.nn.utils.clip_grad_norm_(g_params, grad_clip)
        optimizer_G.step()

        for p_d in pre_domain_classifier.parameters():
            p_d.requires_grad_(True)
        for p_d in domain_classifier.parameters():
            p_d.requires_grad_(True)

        train_mae.append(t_mae_train.item())
        train_rmse.append(t_rmse_train.item())

    pre_domain_classifier.eval()
    domain_classifier.eval()
    pre_feature_projector.eval()
    source_STGCN.eval()
    target_STGCN.eval()
    speed_predictor1.eval()
    speed_predictor2.eval()
    with torch.no_grad():
        for t_feat, t_label in t_val_dataloader.get_iterator():
            t_feat = torch.as_tensor(t_feat, dtype=torch.float32, device=device)
            t_label = torch.as_tensor(t_label, dtype=torch.float32, device=device)

            t_pre = map_features_with_pre_fc(t_feat)
            t_fused, _, _ = target_STGCN(t_pre, t_adj, t_causal_adj)
            t_pred = speed_predictor2(t_fused)
            if t_scaler is not None:
                t_pred = t_scaler.inverse_transform(t_pred)
                t_label = t_scaler.inverse_transform(t_label)
            t_mae_val, t_rmse_val, _ = masked_loss(t_pred, t_label)
            val_mae.append(t_mae_val.item())
            val_rmse.append(t_rmse_val.item())

    dur.append(time.time() - t0)
    val_mae_avg = np.mean(val_mae) if val_mae else float("inf")
    val_rmse_avg = np.mean(val_rmse) if val_rmse else float("inf")
    train_mae_avg = np.mean(train_mae) if train_mae else float("inf")
    train_rmse_avg = np.mean(train_rmse) if train_rmse else float("inf")
    pre_acc_avg = float(np.mean(pre_acc_hist)) if pre_acc_hist else 0.0
    post_acc_avg = float(np.mean(post_acc_hist)) if post_acc_hist else 0.0

    return train_mae_avg, train_rmse_avg, val_mae_avg, val_rmse_avg, pre_acc_avg, post_acc_avg


def model_train(
    args,
    source_STGCN,
    target_STGCN,
    SpeedPredictor1,
    SpeedPredictor2,
    optimizer_G,
    optimizer_D,
):
    # 初始化训练过程记录变量
    dur = []                  # 存储每个epoch的训练耗时
    epoch = 1                 # 当前epoch计数器（从1开始）
    best = 999999999999999    # 初始化最佳验证损失（设为极大值）
    best_model_path = args.checkpoint
    acc = list()
    cnt = 0                   # 早停计数器

    # 需要监测参数更新的模块（外部与模型内部）
    modules_to_check = {
        'src.global_residual_proj': source_STGCN.global_residual_proj,
        'src.global_residual_ln': source_STGCN.global_residual_ln,
        'src.high_residual_proj': source_STGCN.high_residual_proj,
        'src.low_residual_proj': source_STGCN.low_residual_proj,
        'tgt.global_residual_proj': target_STGCN.global_residual_proj,
        'tgt.global_residual_ln': target_STGCN.global_residual_ln,
        'tgt.high_residual_proj': target_STGCN.high_residual_proj,
        'tgt.low_residual_proj': target_STGCN.low_residual_proj,
        'speed_predictor1': speed_predictor1,
        'speed_predictor2': speed_predictor2,
        'domain_classifier': domain_classifier,
        'pre_domain_classifier': pre_domain_classifier,
        'pre_feature_projector': pre_feature_projector,
    }

    # 计算训练相关参数
    step_per_epoch = s_train_dataloader.get_num_batch()  # 获取每个epoch的批次数（以源域为主）
    total_step = max(1, args.epoch * step_per_epoch)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_G, T_max=max(1, args.epoch), eta_min=args.learning_rate * 0.1)

    start_time = time.time()
    end_time = time.time()

    # 记录曲线
    history_train_mae = []
    history_train_rmse = []
    history_val_mae = []
    history_val_rmse = []

    while epoch <= args.epoch:  # 当未达到最大epoch数时继续训练
        start_step = (epoch - 1) * step_per_epoch

        # 记录epoch开始时的参数校验和
        start_checksums = {name: module_checksum(mod) for name, mod in modules_to_check.items()}

            # 联合训练阶段：加入域对抗
        # 底层对抗warmup：先训练主任务，再开启Pre-FC上的GRL
        grl_on_this_epoch = 1 if epoch > args.pre_domain_warmup_epochs else 0
        mae_train, rmse_train, mae_val, rmse_val, pre_acc, post_acc = train(
            dur, s_train_dataloader, t_train_dataloader, s_val_dataloader, t_val_dataloader,
            source_STGCN, target_STGCN, speed_predictor1, speed_predictor2, optimizer_G, optimizer_D, total_step, start_step,
            grl_on_this_epoch
            )
        scheduler.step()

        # 记录epoch结束时的参数校验和并打印更新状态
        end_checksums = {name: module_checksum(mod) for name, mod in modules_to_check.items()}
        
        '''
        print(f"[ParamUpdate][Epoch {epoch}] 模块参数是否更新：")
        for name in modules_to_check.keys():
            updated = abs(end_checksums[name] - start_checksums[name]) > 0
            print(f"  - {name}: {'UPDATED' if updated else 'NO-CHANGE'} (Δ={end_checksums[name]-start_checksums[name]:.6e})")
        '''

        print(
            f"Epoch {epoch} | mae_train: {mae_train: .4f} | rmse_train: {rmse_train: .4f} | "
            f"mae_val: {mae_val: .4f} | rmse_val: {rmse_val: .4f} | "
            f"Time(s) {dur[-1]: .4f}"
        )

        # 追加历史
        history_train_mae.append(mae_train)
        history_train_rmse.append(rmse_train)
        history_val_mae.append(mae_val)
        history_val_rmse.append(rmse_val)
        # 早停机制：检查验证损失是否改善
        if mae_val <= best:   # 当前验证损失优于历史最佳
            best = mae_val
            cnt = 0
            # 保存当前最佳模型
            print(f"保存最佳模型到 {best_model_path}")
            torch.save({
                'source_STGCN': source_STGCN.state_dict(),
                'target_STGCN': target_STGCN.state_dict(),
                'speed_predictor1': speed_predictor1.state_dict(),
                'speed_predictor2': speed_predictor2.state_dict(),
                'pre_domain_classifier': pre_domain_classifier.state_dict(),
                'pre_feature_projector': pre_feature_projector.state_dict(),
                'domain_classifier': domain_classifier.state_dict(),
                'epoch': epoch,
                'best_mae_val': best
            }, best_model_path)
        else:  # 验证损失未改善
            cnt += 1  # 早停计数器递增

        # 早停条件检查：达到耐心值或超过最大epoch
        if cnt == args.patience or epoch > args.epoch:
            print(f'Stop!!')  # 训练终止提示
            break  # 终止训练循环

        epoch += 1            # epoch计数器递增

    # 训练完成提示
    print("训练完成！")

    # === 绘制并保存损失曲线 ===
    try:
        if len(history_train_mae) > 0:
            plt.figure()
            plt.plot(history_train_mae, label='train_mae')
            plt.plot(history_val_mae, label='val_mae')
            plt.xlabel('Epoch')
            plt.ylabel('MAE')
            plt.title('MAE over epochs')
            plt.legend()
            plt.tight_layout()
            plt.savefig('mae_curve.png')
            print('保存损失曲线: mae_curve.png')

        if len(history_train_rmse) > 0:
            plt.figure()
            plt.plot(history_train_rmse, label='train_rmse')
            plt.plot(history_val_rmse, label='val_rmse')
            plt.xlabel('Epoch')
            plt.ylabel('RMSE')
            plt.title('RMSE over epochs')
            plt.legend()
            plt.tight_layout()
            plt.savefig('rmse_curve.png')
            print('保存损失曲线: rmse_curve.png')
        plt.close('all')
    except Exception as e:
        print(f'绘制损失曲线失败: {e}')
    return

def test():
    # 加载最佳模型
    best_model_path = args.checkpoint
    if os.path.exists(best_model_path):
        print(f"加载最佳模型从 {best_model_path}")
        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        source_STGCN.load_state_dict(checkpoint['source_STGCN'])
        target_STGCN.load_state_dict(checkpoint['target_STGCN'])
        speed_predictor1.load_state_dict(checkpoint['speed_predictor1'])
        speed_predictor2.load_state_dict(checkpoint['speed_predictor2'])
        if 'pre_domain_classifier' in checkpoint:
            pre_domain_classifier.load_state_dict(checkpoint['pre_domain_classifier'])
        if 'pre_feature_projector' in checkpoint:
            pre_feature_projector.load_state_dict(checkpoint['pre_feature_projector'])
        domain_classifier.load_state_dict(checkpoint['domain_classifier'])
        print(f"最佳模型在 epoch {checkpoint['epoch']} 保存，验证 MAE: {checkpoint['best_mae_val']:.4f}")
    else:
        print(f"未找到最佳模型文件 {best_model_path}，使用当前模型进行测试")

    pre_domain_classifier.eval()
    domain_classifier.eval()
    pre_feature_projector.eval()
    source_STGCN.eval()
    target_STGCN.eval()
    speed_predictor1.eval()
    speed_predictor2.eval()

    # 测试目标域
    test_mape_3, test_rmse_3, test_mae_3 = list(), list(), list()
    test_mape_6, test_rmse_6, test_mae_6 = list(), list(), list()
    test_mape_12, test_rmse_12, test_mae_12 = list(), list(), list()
    all_predictions = []
    all_labels = []
    
    for i, (t_feat, t_label) in enumerate(t_test_dataloader.get_iterator()):
        with torch.no_grad():  # 关键修复：禁用梯度计算
            feat = torch.FloatTensor(t_feat).to(device)
            label = torch.FloatTensor(t_label).to(device)
            
            t_edge_index = pyg_adj_to_edge_index(t_adj).to(device)
            feat_pre = map_features_with_pre_fc(feat)
            feat, t_temporal_branch, t_spatial_branch = target_STGCN(feat_pre, t_adj, t_causal_adj)
            pred = speed_predictor2(feat)
            
            if t_scaler is not None:
                pred = t_scaler.inverse_transform(pred)
                label = t_scaler.inverse_transform(label)
            
            # 调试：送入loss前的整体分布
            try:
                print(f"[TEST batch {i}] pred  min={pred.min().item():.3f} max={pred.max().item():.3f} mean={pred.mean().item():.3f} std={pred.std().item():.3f}")
                print(f"[TEST batch {i}] label min={label.min().item():.3f} max={label.max().item():.3f} mean={label.mean().item():.3f} std={label.std().item():.3f}")
            except Exception:
                pass
            
            # 收集所有batch的预测和标签用于整体性能计算
            all_predictions.append(pred)
            all_labels.append(label)
            
            # 计算特定步骤的性能指标
            step_3 = pred[:, 2, :]  # 第3步 
            step_6 = pred[:, 5, :]  # 第6步
            step_12 = pred[:, 11, :] # 第12步

            label_3 = label[:, 2, :]
            label_6 = label[:, 5, :]
            label_12 = label[:, 11, :]

            mae_test_3, rmse_test_3, mape_test_3 = masked_loss(step_3, label_3)
            mae_test_6, rmse_test_6, mape_test_6 = masked_loss(step_6, label_6)
            mae_test_12, rmse_test_12, mape_test_12 = masked_loss(step_12, label_12)
            
            # 调试：分步分布
            try:
                print(f"[TEST batch {i}] step3  pred mean={step_3.mean().item():.3f} std={step_3.std().item():.3f} | label mean={label_3.mean().item():.3f} std={label_3.std().item():.3f}")
                print(f"[TEST batch {i}] step6  pred mean={step_6.mean().item():.3f} std={step_6.std().item():.3f} | label mean={label_6.mean().item():.3f} std={label_6.std().item():.3f}")
                print(f"[TEST batch {i}] step12 pred mean={step_12.mean().item():.3f} std={step_12.std().item():.3f} | label mean={label_12.mean().item():.3f} std={label_12.std().item():.3f}")
            except Exception:
                pass

            test_mae_3.append(mae_test_3.item())
            test_rmse_3.append(rmse_test_3.item())
            test_mape_3.append(mape_test_3.item())

            test_mae_6.append(mae_test_6.item())
            test_rmse_6.append(rmse_test_6.item())
            test_mape_6.append(mape_test_6.item())

            test_mae_12.append(mae_test_12.item())
            test_rmse_12.append(rmse_test_12.item())
            test_mape_12.append(mape_test_12.item())
            
            # 清理当前batch的GPU内存
            del feat, pred, label, step_3, step_6, step_12, label_3, label_6, label_12
            del mae_test_3, rmse_test_3, mape_test_3, mae_test_6, rmse_test_6, mape_test_6, mae_test_12, rmse_test_12, mape_test_12

    # 计算特定步骤的平均性能指标
    test_rmse_3 = np.mean(test_rmse_3)
    test_mae_3 = np.mean(test_mae_3)
    test_mape_3 = np.mean(test_mape_3)

    test_rmse_6 = np.mean(test_rmse_6)
    test_mae_6 = np.mean(test_mae_6)
    test_mape_6 = np.mean(test_mape_6)

    test_rmse_12 = np.mean(test_rmse_12)
    test_mae_12 = np.mean(test_mae_12)
    test_mape_12 = np.mean(test_mape_12)

    print(f'step3  mae: {test_mae_3: .2f},  step3  rmse: {test_rmse_3: .2f}')
    print(f'step6  mae: {test_mae_6: .2f},  step6  rmse: {test_rmse_6: .2f}')
    print(f'step12 mae: {test_mae_12: .2f},  step12 rmse: {test_rmse_12: .2f}')

    batch_overall_mae = []
    batch_overall_rmse = []
    for i in range(len(all_predictions)):
        pred_batch = all_predictions[i]
        label_batch = all_labels[i]
        batch_mae, batch_rmse, _ = masked_loss(pred_batch, label_batch)
        batch_overall_mae.append(batch_mae.item())
        batch_overall_rmse.append(batch_rmse.item())

    overall_mae = np.mean(batch_overall_mae)
    overall_rmse = np.mean(batch_overall_rmse)

    print(f'=== 整体12步平均 ===')
    print(f'整体 MAE:  {overall_mae: .2f}')
    print(f'整体 RMSE: {overall_rmse: .2f}')

    all_pred = torch.cat(all_predictions, dim=0)
    all_label = torch.cat(all_labels, dim=0)
    horizon_mapes = horizon_mape_percent(all_pred, all_label)
    avg_mape12 = print_mape_table(horizon_mapes)
    print(
        f"（对照）step3/6/12 MAPE: "
        f"{horizon_mapes[2]:.2f} / {horizon_mapes[5]:.2f} / {horizon_mapes[11]:.2f}，"
        f"12步平均 {avg_mape12:.2f}"
    )

    print("测试结束")
    
    # 清理GPU内存
    torch.cuda.empty_cache()
    return


parser = argparse.ArgumentParser()  # 初始化解析器
args = arg_parse(parser)           # 传入解析器对象

torch.manual_seed(args.seed)
np.random.seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

print(f"跨域任务: PEMS0{args.source_dataset} -> PEMS0{args.target_dataset}, checkpoint={args.checkpoint}")
args.dataset = args.source_dataset
args.labelrate = 100  # 确保源域数据不被截断
s_train_dataloader, s_val_dataloader, s_test_dataloader, s_causal_adj, s_adj, s_scaler = load_data(args)
args.dataset = args.target_dataset
args.labelrate = 10
t_train_dataloader, t_val_dataloader, t_test_dataloader, t_causal_adj, t_adj, t_scaler = load_data(args)
struct_reweight_metadata = compute_structural_reweighting_metadata(
    args,
    s_train_dataloader,
    t_train_dataloader,
    s_adj,
    t_adj,
    s_causal_adj,
    t_causal_adj,
)

'''
# === 根据数据集自动计算 K(每个目标域batch配对的源域batch数)===
try:
    s_steps = s_train_dataloader.get_num_batch()
    t_steps = t_train_dataloader.get_num_batch()
    t_steps = max(1, int(t_steps))
    s_steps = max(1, int(s_steps))
    auto_k = max(1, (s_steps + t_steps - 1) // t_steps)  # 等价于 ceil(s_steps / t_steps)
    args.k_source_per_target = auto_k
    print(f"自动计算K: 源域批次数={s_steps}, 目标域批次数={t_steps}, k_source_per_target={auto_k}")
except Exception as e:
    print(f"自动计算K失败,使用默认K=1,原因: {e}")
    args.k_source_per_target = 1
'''

device = torch.device("cuda:"+str(args.device) if torch.cuda.is_available() else "cpu")  # 设置训练设备（优先GPU）
print(f'device: {device}, seed: {args.seed}, struct_lambda: {args.struct_reweight_lambda}')

# 标签率上限处理（确保不超过100%）
if args.labelrate > 100:
    args.labelrate = 100  # 限制标签率最大值为100

# 初始化域分类器
domain_classifier = Domain_classifier_DG(num_class=2, encode_dim=args.output_dim)
pre_domain_classifier = Domain_classifier_DG(num_class=2, encode_dim=args.seq_len)
pre_feature_projector = ResidualPreFeatureProjector(args.seq_len)

# 设备转移与状态初始化
domain_classifier = domain_classifier.to(device)  # 将域分类器移至指定设备
pre_domain_classifier = pre_domain_classifier.to(device)  # 将底层域分类器移至指定设备
pre_feature_projector = pre_feature_projector.to(device)  # 将Pre FC投影层移至指定设备
state = None, None  # 初始化模型状态

'''
# 备份原始训练参数
bak_epoch = args.epoch  # 备份原始epoch数
bak_val = args.val      # 备份原始验证标志
bak_test = args.test    # 备份原始测试标志
'''

print(f'开始训练')
print(f'正在初始化数据迭代器...')

# 添加调试信息
print(f'源域验证数据加载器: {s_val_dataloader}')
print(f'目标域验证数据加载器: {t_val_dataloader}')

# 创建距离矩阵（从邻接矩阵）
# 确保邻接矩阵在正确的设备上
s_adj = s_adj.to(device)
t_adj = t_adj.to(device)

# 使用 STGCN 主干模型


# 初始化共享 STGCN 主干（源/目标共用同一实例）
source_STGCN = STGCN(
    input_dim=args.input_dim,
    lstm_hidden=args.lstm_hidden,
    temporal_dim=args.temporal_dim,
    gcn_hidden=args.gcn_hidden,
    output_dim=args.output_dim,
    args=args
).to(device)
target_STGCN = source_STGCN

attach_structural_reweighting_to_model(source_STGCN, struct_reweight_metadata)

pred_hidden = max(96, args.output_dim)
shared_speed_predictor = SpeedPredictor(
    args.output_dim, hidden_dim=pred_hidden, out_steps=args.pre_len
).to(device)
speed_predictor1 = shared_speed_predictor
speed_predictor2 = shared_speed_predictor

# 配置交替优化器：G(主干+预测) 与 D(域分类器)
optimizer_G = optim.AdamW([
    {'params': source_STGCN.parameters(), 'lr': args.learning_rate, 'weight_decay': 1e-4},
    {'params': shared_speed_predictor.parameters(), 'lr': args.learning_rate, 'weight_decay': 1e-4},
    {'params': pre_feature_projector.parameters(), 'lr': args.learning_rate, 'weight_decay': 1e-4},
], lr=args.learning_rate, weight_decay=1e-4)

optimizer_D = optim.AdamW([
    {'params': pre_domain_classifier.parameters(), 'lr': args.learning_rate},
    {'params': domain_classifier.parameters(), 'lr': args.learning_rate},
], lr=args.learning_rate, weight_decay=1e-4)

# 训练当前数据集
print("开始调用model_train...")
model_train(
    args,
    source_STGCN,
    target_STGCN,
    speed_predictor1,
    speed_predictor2,
    optimizer_G,
    optimizer_D,
)
print("model_train完成,开始测试...")
test()
print("测试完成")
