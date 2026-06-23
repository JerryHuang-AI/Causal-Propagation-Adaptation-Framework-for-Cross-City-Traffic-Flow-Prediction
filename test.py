"""
独立测试脚本：流程与 main.py 的 test() 一致（不训练、不 import main）。

当前基线：
  - STGCN：门控融合 + high/low/global 残差
  - SpeedPredictor：轻量残差 MLP + 全局池化（共享头）
  - 结构重加权 lambda=0.8，源 PEMS07 / 目标 PEMS04 labelrate=10%

用法（trans 环境）:
    python test.py
    python test.py --checkpoint best_model.pth
    python test.py --checkpoint best_model.pth --verbose
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from model import STGCN, SpeedPredictor, Domain_classifier_DG
from utils.funcs import load_data, masked_loss, horizon_mape_percent, print_mape_table
from utils.structural_reweighting import apply_cross_city_structural_reweighting


# ---------------------------------------------------------------------------
# 与 main.py 相同的辅助模块 / 函数
# ---------------------------------------------------------------------------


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
        return x + delta.transpose(-1, -2)


def map_features_with_pre_fc(x, pre_feature_projector):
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
    return metadata


def attach_structural_reweighting_to_model(model, metadata, args):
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


def _predictor_kind(state_dict) -> str:
    if "mlp.0.weight" in state_dict:
        return "shared_mlp"
    if "in_proj.weight" in state_dict:
        if "block2.0.weight" in state_dict:
            return "residual_heavy"
        return "residual_light"
    return "unknown"


def check_checkpoint_vs_code(checkpoint_path, source_STGCN, speed_predictor):
    if not os.path.exists(checkpoint_path):
        print(f"[对齐检查] 未找到 {checkpoint_path}")
        return False

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ck_stgcn = set(checkpoint["source_STGCN"].keys())
    cur_stgcn = set(source_STGCN.state_dict().keys())
    ck_sp = set(checkpoint["speed_predictor2"].keys())
    cur_sp = set(speed_predictor.state_dict().keys())

    ck_has_gate = any(k.startswith("fusion_gate") for k in ck_stgcn)
    cur_has_gate = any(k.startswith("fusion_gate") for k in cur_stgcn)
    ck_sp_type = _predictor_kind(ck_sp)
    cur_sp_type = _predictor_kind(cur_sp)

    print("=== checkpoint 与当前代码对齐检查 ===")
    print(f"  checkpoint: {checkpoint_path}")
    print(
        f"  epoch={checkpoint.get('epoch')}, "
        f"val MAE={checkpoint.get('best_mae_val', float('nan')):.4f}"
    )
    print(f"  STGCN fusion_gate: checkpoint={ck_has_gate}, 当前代码={cur_has_gate}")
    print(f"  SpeedPredictor: checkpoint={ck_sp_type}, 当前代码={cur_sp_type}")

    stgcn_ok = ck_stgcn == cur_stgcn
    sp_ok = ck_sp == cur_sp
    if stgcn_ok and sp_ok:
        print("  结论: 结构一致，可直接 strict 加载")
        return True

    if ck_stgcn - cur_stgcn:
        print(f"  STGCN checkpoint 多出键: 示例 {list(ck_stgcn - cur_stgcn)[:4]}")
    if cur_stgcn - ck_stgcn:
        print(f"  当前 STGCN 多出键: 示例 {list(cur_stgcn - ck_stgcn)[:6]}")
    if ck_sp - cur_sp:
        print(f"  predictor checkpoint 多出键: 示例 {list(ck_sp - cur_sp)[:4]}")
    if cur_sp - ck_sp:
        print(f"  当前 predictor 多出键: 示例 {list(cur_sp - ck_sp)[:4]}")
    print("  结论: 结构不一致，strict load 会失败或结果不可信")
    return False


def load_checkpoint(
    checkpoint_path,
    device,
    source_STGCN,
    target_STGCN,
    speed_predictor1,
    speed_predictor2,
    pre_domain_classifier,
    pre_feature_projector,
    domain_classifier,
):
    if not os.path.exists(checkpoint_path):
        print(f"未找到 {checkpoint_path}，使用随机初始化权重")
        return None

    print(f"加载最佳模型从 {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    source_STGCN.load_state_dict(checkpoint["source_STGCN"])
    target_STGCN.load_state_dict(checkpoint["target_STGCN"])
    speed_predictor1.load_state_dict(checkpoint["speed_predictor1"])
    speed_predictor2.load_state_dict(checkpoint["speed_predictor2"])
    if "pre_domain_classifier" in checkpoint:
        pre_domain_classifier.load_state_dict(checkpoint["pre_domain_classifier"])
    if "pre_feature_projector" in checkpoint:
        pre_feature_projector.load_state_dict(checkpoint["pre_feature_projector"])
    domain_classifier.load_state_dict(checkpoint["domain_classifier"])
    print(
        f"最佳模型在 epoch {checkpoint['epoch']} 保存，"
        f"验证 MAE: {checkpoint['best_mae_val']:.4f}"
    )
    return checkpoint


def run_test(
    t_test_dataloader,
    t_adj,
    t_causal_adj,
    t_scaler,
    target_STGCN,
    speed_predictor2,
    pre_feature_projector,
    device,
    verbose=False,
):
    """与 main.py 中 test() 相同的目标域测试逻辑。"""
    target_STGCN.eval()
    speed_predictor2.eval()
    pre_feature_projector.eval()

    test_mape_3, test_rmse_3, test_mae_3 = [], [], []
    test_mape_6, test_rmse_6, test_mae_6 = [], [], []
    test_mape_12, test_rmse_12, test_mae_12 = [], [], []
    all_predictions, all_labels = [], []

    print("=== 目标域测试 ===")
    for i, (t_feat, t_label) in enumerate(t_test_dataloader.get_iterator()):
        with torch.no_grad():
            feat = torch.FloatTensor(t_feat).to(device)
            label = torch.FloatTensor(t_label).to(device)

            feat_pre = map_features_with_pre_fc(feat, pre_feature_projector)
            feat, _, _ = target_STGCN(feat_pre, t_adj, t_causal_adj)
            pred = speed_predictor2(feat)

            if t_scaler is not None:
                pred = t_scaler.inverse_transform(pred)
                label = t_scaler.inverse_transform(label)

            if verbose:
                print(
                    f"[TEST batch {i}] pred  min={pred.min().item():.3f} "
                    f"max={pred.max().item():.3f} mean={pred.mean().item():.3f}"
                )
                print(
                    f"[TEST batch {i}] label min={label.min().item():.3f} "
                    f"max={label.max().item():.3f} mean={label.mean().item():.3f}"
                )

            all_predictions.append(pred)
            all_labels.append(label)

            for step_idx, mae_l, rmse_l, mape_l in (
                (2, test_mae_3, test_rmse_3, test_mape_3),
                (5, test_mae_6, test_rmse_6, test_mape_6),
                (11, test_mae_12, test_rmse_12, test_mape_12),
            ):
                m, r, p = masked_loss(pred[:, step_idx, :], label[:, step_idx, :])
                mae_l.append(m.item())
                rmse_l.append(r.item())
                mape_l.append(p.item())
                if verbose:
                    step_pred = pred[:, step_idx, :]
                    step_label = label[:, step_idx, :]
                    print(
                        f"[TEST batch {i}] step{step_idx + 1} "
                        f"pred mean={step_pred.mean().item():.3f} | "
                        f"label mean={step_label.mean().item():.3f}"
                    )

    def _mean(xs):
        return float(np.mean(xs))

    print(
        f"step3  mae: {_mean(test_mae_3): .2f},  step3  rmse: {_mean(test_rmse_3): .2f}"
    )
    print(
        f"step6  mae: {_mean(test_mae_6): .2f},  step6  rmse: {_mean(test_rmse_6): .2f}"
    )
    print(
        f"step12 mae: {_mean(test_mae_12): .2f},  step12 rmse: {_mean(test_rmse_12): .2f}"
    )

    batch_mae, batch_rmse = [], []
    for pred_batch, label_batch in zip(all_predictions, all_labels):
        m, r, _ = masked_loss(pred_batch, label_batch)
        batch_mae.append(m.item())
        batch_rmse.append(r.item())

    print("=== 整体12步平均 ===")
    print(f"整体 MAE:  {_mean(batch_mae): .2f}")
    print(f"整体 RMSE: {_mean(batch_rmse): .2f}")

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

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_models(args, device, struct_metadata):
    """与 main.py 模型构建段一致。"""
    domain_classifier = Domain_classifier_DG(num_class=2, encode_dim=args.output_dim).to(device)
    pre_domain_classifier = Domain_classifier_DG(num_class=2, encode_dim=args.seq_len).to(device)
    pre_feature_projector = ResidualPreFeatureProjector(args.seq_len).to(device)

    print("STGCN: gated fusion + wired high/low/global residuals")
    source_STGCN = STGCN(
        input_dim=args.input_dim,
        lstm_hidden=args.lstm_hidden,
        temporal_dim=args.temporal_dim,
        gcn_hidden=args.gcn_hidden,
        output_dim=args.output_dim,
        args=args,
    ).to(device)
    target_STGCN = source_STGCN
    attach_structural_reweighting_to_model(source_STGCN, struct_metadata, args)

    pred_hidden = max(96, args.output_dim)
    shared_speed_predictor = SpeedPredictor(
        args.output_dim, hidden_dim=pred_hidden, out_steps=args.pre_len
    ).to(device)
    speed_predictor1 = shared_speed_predictor
    speed_predictor2 = shared_speed_predictor
    print(f"Flow predictor: residual-MLP + global-pool (shared), hidden={pred_hidden}")

    return (
        source_STGCN,
        target_STGCN,
        speed_predictor1,
        speed_predictor2,
        pre_domain_classifier,
        pre_feature_projector,
        domain_classifier,
        shared_speed_predictor,
    )


def build_args():
    p = argparse.ArgumentParser(description="PEMS07->PEMS04 目标域测试（流程同 main.py test）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--input_dim", type=int, default=1)
    p.add_argument("--lstm_hidden", type=int, default=64)
    p.add_argument("--gcn_hidden", type=int, default=64)
    p.add_argument("--temporal_dim", type=int, default=64)
    p.add_argument("--output_dim", type=int, default=64)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=12)
    p.add_argument("--pre_len", type=int, default=12)
    p.add_argument("--split_ratio", type=float, default=0.7)
    p.add_argument("--normalize", type=bool, default=True)
    p.add_argument("--short_term_max_lag", type=int, default=2)
    p.add_argument("--causal_tau_max", type=int, default=3)
    p.add_argument("--pcmi_parent_lag", type=int, default=1)
    p.add_argument("--disable_pcmi_parents", action="store_true")
    p.add_argument("--pcmi_ridge", type=float, default=1e-3)
    p.add_argument("--struct_reweight_clusters", type=int, default=5)
    p.add_argument("--struct_reweight_eps", type=float, default=1e-6)
    p.add_argument("--struct_reweight_lambda", type=float, default=0.8)
    p.add_argument("--disable_struct_reweight", action="store_true")
    p.add_argument("--checkpoint", type=str, default="best_model.pth")
    p.add_argument(
        "--skip-align-check",
        action="store_true",
        help="跳过结构对齐检查（旧 checkpoint 仅供调试，结果可能无意义）",
    )
    p.add_argument("--verbose", action="store_true", help="打印与 main.py test() 相同的 batch 调试信息")
    return p.parse_args()


def main():
    args = build_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}, seed: {args.seed}, struct_lambda: {args.struct_reweight_lambda}")

    # --- 数据：与 main.py 相同 ---
    args.dataset = "7"
    args.labelrate = 100
    s_train_dataloader, _, _, s_causal_adj, s_adj, _ = load_data(args)
    args.dataset = "4"
    args.labelrate = 10
    t_train_dataloader, _, t_test_dataloader, t_causal_adj, t_adj, t_scaler = load_data(args)

    struct_metadata = compute_structural_reweighting_metadata(
        args,
        s_train_dataloader,
        t_train_dataloader,
        s_adj,
        t_adj,
        s_causal_adj,
        t_causal_adj,
    )

    s_adj = s_adj.to(device)
    t_adj = t_adj.to(device)
    t_causal_adj = t_causal_adj.to(device)

    (
        source_STGCN,
        target_STGCN,
        speed_predictor1,
        speed_predictor2,
        pre_domain_classifier,
        pre_feature_projector,
        domain_classifier,
        shared_speed_predictor,
    ) = build_models(args, device, struct_metadata)

    if not args.skip_align_check:
        aligned = check_checkpoint_vs_code(
            args.checkpoint, source_STGCN, shared_speed_predictor
        )
        if not aligned:
            raise SystemExit(
                "\ncheckpoint 与当前代码不一致。"
                "请重训或换匹配的 .pth；调试可加 --skip-align-check。\n"
            )

    load_checkpoint(
        args.checkpoint,
        device,
        source_STGCN,
        target_STGCN,
        speed_predictor1,
        speed_predictor2,
        pre_domain_classifier,
        pre_feature_projector,
        domain_classifier,
    )

    run_test(
        t_test_dataloader,
        t_adj,
        t_causal_adj,
        t_scaler,
        target_STGCN,
        speed_predictor2,
        pre_feature_projector,
        device,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
