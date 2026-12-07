"""Mask-aware PyTorch sequence & graph models with epoch-level resume checkpointing."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .artifacts import ExperimentStore, atomic_save_torch, commit_volume, restore_rng_state
from .data_loader import WindowedPoseDataset, split_inner_subjects
from .metrics import compute_window_metrics, select_best_threshold

TORCH_MODELS = ("causal_tcn", "light_stgcn", "causal_conv_gru")


def _compute_raw_channels(dataset: WindowedPoseDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute velocity channels without zero-fill and return (xy, v_xy, v_valid)."""
    xy = dataset.xy  # (W, 60, J, 2), NaN where ~valid
    vm = dataset.valid_mask
    v_xy = np.full_like(xy, np.nan, dtype=np.float32)
    v_valid = np.zeros_like(vm, dtype=bool)

    v_valid[:, 0, :] = vm[:, 0, :]
    v_xy[:, 0, :, :] = np.where(vm[:, 0, :, None], 0.0, np.nan)

    adj = vm[:, 1:, :] & vm[:, :-1, :]
    diff = (xy[:, 1:, :, :] - xy[:, :-1, :, :]) * np.float32(30.0)
    v_valid[:, 1:, :] = adj
    v_xy[:, 1:, :, :][adj] = diff[adj]
    return xy, v_xy, v_valid


def _fit_standardizer(
    xy_tr: np.ndarray,
    vm_tr: np.ndarray,
    v_tr: np.ndarray,
    vv_tr: np.ndarray,
    joint_names: tuple[str, ...],
) -> dict[str, Any]:
    n_joints = xy_tr.shape[2]
    mean_xy = np.zeros((n_joints, 2), dtype=np.float32)
    std_xy = np.ones((n_joints, 2), dtype=np.float32)
    mean_v = np.zeros((n_joints, 2), dtype=np.float32)
    std_v = np.ones((n_joints, 2), dtype=np.float32)

    for j in range(n_joints):
        mj = vm_tr[:, :, j]
        if mj.any():
            pts = xy_tr[:, :, j, :][mj]
            mean_xy[j] = pts.mean(axis=0)
            std_xy[j] = np.maximum(pts.std(axis=0), 1e-4)
        mv = vv_tr[:, :, j]
        if mv.any():
            vel = v_tr[:, :, j, :][mv]
            mean_v[j] = vel.mean(axis=0)
            std_v[j] = np.maximum(vel.std(axis=0), 1e-4)

    return {
        "type": "mask_aware_joint_standardizer",
        "joint_names": list(joint_names),
        "mean_xy": mean_xy,
        "std_xy": std_xy,
        "mean_v": mean_v,
        "std_v": std_v,
    }


def _apply_standardizer(
    xy: np.ndarray,
    vm: np.ndarray,
    v_xy: np.ndarray,
    vv: np.ndarray,
    conf: np.ndarray,
    imp: np.ndarray,
    state: dict[str, Any],
) -> np.ndarray:
    """Return tensor (N, 60, J, 7): [x_std, y_std, vx_std, vy_std, conf, valid_mask, imputed_mask]."""
    w_n, t_n, j_n, _ = xy.shape
    out = np.zeros((w_n, t_n, j_n, 7), dtype=np.float32)

    mean_xy = state["mean_xy"][None, None, :, :]
    std_xy = state["std_xy"][None, None, :, :]
    mean_v = state["mean_v"][None, None, :, :]
    std_v = state["std_v"][None, None, :, :]

    xy_norm = (xy - mean_xy) / std_xy
    v_norm = (v_xy - mean_v) / std_v

    xy_clean = np.zeros((w_n, t_n, j_n, 2), dtype=np.float32)
    xy_clean[vm] = xy_norm[vm]

    v_clean = np.zeros((w_n, t_n, j_n, 2), dtype=np.float32)
    v_clean[vv] = v_norm[vv]

    out[..., 0:2] = xy_clean
    out[..., 2:4] = v_clean
    out[..., 4] = np.where(vm, conf, 0.0).astype(np.float32)
    out[..., 5] = vm.astype(np.float32)
    out[..., 6] = imp.astype(np.float32)
    return out


def _lower_body_adjacency(n_joints: int) -> torch.Tensor:
    adj = np.eye(n_joints, dtype=np.float32)
    edges = [(0, 2), (1, 3), (0, 1), (2, 3)]
    if n_joints >= 8:
        edges.extend([(2, 4), (3, 5), (2, 6), (3, 7), (4, 6), (5, 7), (4, 5), (6, 7)])
    for u, v in edges:
        if u < n_joints and v < n_joints:
            adj[u, v] = 1.0
            adj[v, u] = 1.0
    deg = adj.sum(axis=1)
    d_inv_sqrt = np.power(deg, -0.5)
    norm_adj = d_inv_sqrt[:, None] * adj * d_inv_sqrt[None, :]
    return torch.from_numpy(norm_adj.astype(np.float32))


class _CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = nn.functional.pad(x, (self.pad, 0))
        return self.conv(x)


class _TCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int, dropout: float = 0.2) -> None:
        super().__init__()
        groups = min(8, out_ch) if out_ch % 8 == 0 else 1
        self.net = nn.Sequential(
            _CausalConv1d(in_ch, out_ch, kernel_size=3, dilation=dilation),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            _CausalConv1d(out_ch, out_ch, kernel_size=3, dilation=dilation),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.res(x)


class CausalDilatedTCN(nn.Module):
    """Mask-aware causal dilated TCN on flattened (J * C_in) temporal sequence."""

    def __init__(self, n_joints: int, in_channels: int = 7, hidden: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        c_total = n_joints * in_channels
        self.stem = nn.Sequential(
            nn.Conv1d(c_total, hidden, kernel_size=1),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            _TCNBlock(hidden, hidden, dilation=1, dropout=dropout),
            _TCNBlock(hidden, hidden, dilation=2, dropout=dropout),
            _TCNBlock(hidden, hidden, dilation=4, dropout=dropout),
            _TCNBlock(hidden, hidden, dilation=8, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, J, C)
        b, t, j, c = x.shape
        h = x.permute(0, 2, 3, 1).reshape(b, j * c, t)
        h = self.stem(h)
        h = self.blocks(h)
        mean_pool = h.mean(dim=-1)
        max_pool = h.max(dim=-1).values
        feat = torch.cat([mean_pool, max_pool], dim=-1)
        return self.head(feat).squeeze(-1)


class _STGCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, n_joints: int, dilation: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.edge_delta = nn.Parameter(torch.zeros(n_joints, n_joints))
        self.spatial = nn.Linear(in_ch, out_ch)
        self.norm1 = nn.LayerNorm(out_ch)
        self.tcn = _CausalConv1d(out_ch, out_ch, kernel_size=3, dilation=dilation)
        self.norm2 = nn.LayerNorm(out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Linear(in_ch, out_ch) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (B, T, J, C)
        res = self.res(x)
        eff_adj = adj + 0.1 * torch.tanh(self.edge_delta)
        s = torch.einsum("uv,btvc->btuc", eff_adj, x)
        s = torch.relu(self.norm1(self.spatial(s)))

        b, t, j, c = s.shape
        tc = s.permute(0, 2, 3, 1).reshape(b * j, c, t)
        tc = self.tcn(tc)
        tc = tc.reshape(b, j, c, t).permute(0, 3, 1, 2)
        out = self.drop(torch.relu(self.norm2(tc))) + res
        return out


class LightSTGCN(nn.Module):
    """Lightweight lower-body ST-GCN supporting both LB4 (4 joints) and LB8 (8 joints)."""

    def __init__(self, n_joints: int, in_channels: int = 7, hidden: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.register_buffer("adj", _lower_body_adjacency(n_joints))
        self.b1 = _STGCNBlock(in_channels, hidden, n_joints, dilation=1, dropout=dropout)
        self.b2 = _STGCNBlock(hidden, hidden, n_joints, dilation=2, dropout=dropout)
        self.b3 = _STGCNBlock(hidden, hidden, n_joints, dilation=4, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b1(x, self.adj)
        h = self.b2(h, self.adj)
        h = self.b3(h, self.adj)
        pooled = torch.cat([h.mean(dim=(1, 2)), h.max(dim=1).values.mean(dim=1)], dim=-1)
        return self.head(pooled).squeeze(-1)


class CausalConvGRU(nn.Module):
    """Causal Conv1d stem + 2-layer unidirectional GRU classifier."""

    def __init__(self, n_joints: int, in_channels: int = 7, hidden: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        c_total = n_joints * in_channels
        self.conv = nn.Sequential(
            _CausalConv1d(c_total, hidden, kernel_size=3, dilation=1),
            nn.GELU(),
            nn.Dropout(dropout),
            _CausalConv1d(hidden, hidden, kernel_size=3, dilation=2),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=False,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, j, c = x.shape
        h = x.permute(0, 2, 3, 1).reshape(b, j * c, t)
        h = self.conv(h).permute(0, 2, 1)  # (B, T, hidden)
        seq_out, _ = self.gru(h)
        last_step = seq_out[:, -1, :]
        mean_pool = seq_out.mean(dim=1)
        return self.head(torch.cat([last_step, mean_pool], dim=-1)).squeeze(-1)


def _build_torch_model(model_name: str, n_joints: int, in_channels: int = 7) -> nn.Module:
    if model_name == "causal_tcn":
        return CausalDilatedTCN(n_joints=n_joints, in_channels=in_channels)
    if model_name == "light_stgcn":
        return LightSTGCN(n_joints=n_joints, in_channels=in_channels)
    if model_name == "causal_conv_gru":
        return CausalConvGRU(n_joints=n_joints, in_channels=in_channels)
    raise ValueError(f"Unknown torch model {model_name!r}; expected one of {TORCH_MODELS}")


def _resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


@torch.no_grad()
def _predict_loader(model: nn.Module, X_tensor: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(X_tensor), batch_size):
        xb = torch.from_numpy(X_tensor[start : start + batch_size]).to(device, non_blocking=True)
        logits = model(xb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0).astype(np.float32) if probs else np.zeros(0, dtype=np.float32)


def train_torch_loso(
    dataset: WindowedPoseDataset,
    store: ExperimentStore,
    *,
    model_name: str,
    folds: list[int],
    all_subjects: list[int],
    seed: int = 42,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    commit_every_epochs: int = 5,
    device_pref: str = "auto",
    resume: bool = True,
    modal_vol: Any | None = None,
) -> tuple[int, int]:
    """Run zero-leakage LOSO training for PyTorch sequence/graph classifiers with epoch resume."""
    if model_name not in TORCH_MODELS:
        raise ValueError(f"Unsupported torch model {model_name!r}")

    if resume:
        all_done = True
        for sid in folds:
            dm = store.load_fold_metrics(sid)
            if not (
                store.is_fold_done(sid)
                and dm is not None
                and (bool(dm.get("finished_early", False)) or int(dm.get("epochs_completed", 0)) >= epochs)
            ):
                all_done = False
                break
        if all_done:
            for sid in folds:
                store.append_log(sid, f"RESUME_SKIP fold_{sid:02d} already done.")
            return 0, len(folds)

    device = _resolve_device(device_pref)
    xy_all, v_all, vv_all = _compute_raw_channels(dataset)
    y_by_subject = {sid: int((dataset.y[dataset.subject_id == sid] == 1).sum()) for sid in all_subjects}
    n_joints = len(dataset.joint_names)

    resumed_count = 0
    completed_now = 0

    for idx, test_sid in enumerate(folds, start=1):
        done_metrics = store.load_fold_metrics(test_sid) if resume else None
        if resume and store.is_fold_done(test_sid) and done_metrics is not None:
            finished_early = bool(done_metrics.get("finished_early", False))
            done_epochs = int(done_metrics.get("epochs_completed", 0))
            if finished_early or done_epochs >= epochs:
                resumed_count += 1
                store.append_log(test_sid, f"RESUME_SKIP fold_{test_sid:02d} already done (epochs={done_epochs}).")
                continue

        t0 = time.monotonic()
        inner_train_subjs, inner_val_subjs = split_inner_subjects(
            all_subjects, y_by_subject, test_subject_id=test_sid, seed=seed, val_fraction=0.20
        )
        tr_mask = np.isin(dataset.subject_id, inner_train_subjs)
        va_mask = np.isin(dataset.subject_id, inner_val_subjs)
        te_mask = dataset.subject_id == test_sid

        preprocess = _fit_standardizer(
            xy_all[tr_mask], dataset.valid_mask[tr_mask], v_all[tr_mask], vv_all[tr_mask], dataset.joint_names
        )
        X_tr = _apply_standardizer(
            xy_all[tr_mask], dataset.valid_mask[tr_mask], v_all[tr_mask], vv_all[tr_mask],
            dataset.conf[tr_mask], dataset.imputed_mask[tr_mask], preprocess,
        )
        X_va = _apply_standardizer(
            xy_all[va_mask], dataset.valid_mask[va_mask], v_all[va_mask], vv_all[va_mask],
            dataset.conf[va_mask], dataset.imputed_mask[va_mask], preprocess,
        )
        X_te = _apply_standardizer(
            xy_all[te_mask], dataset.valid_mask[te_mask], v_all[te_mask], vv_all[te_mask],
            dataset.conf[te_mask], dataset.imputed_mask[te_mask], preprocess,
        )
        y_tr, y_va, y_te = dataset.y[tr_mask], dataset.y[va_mask], dataset.y[te_mask]

        torch.manual_seed(seed + test_sid)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + test_sid)

        model = _build_torch_model(model_name, n_joints=n_joints, in_channels=7).to(device)
        pos = int((y_tr == 1).sum())
        neg = int((y_tr == 0).sum())
        pos_weight = torch.tensor([min(float(neg / max(1, pos)), 10.0)], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        start_epoch = 1
        best_metric = -float("inf")
        best_epoch = 0
        no_improve = 0
        history: list[dict[str, Any]] = []
        best_state: dict[str, Any] | None = None

        ckpt = store.load_resume_checkpoint(test_sid, map_location="cpu") if resume else None
        if ckpt is not None and int(ckpt.get("epoch", 0)) < epochs:
            ckpt_epoch = int(ckpt["epoch"])
            model.load_state_dict(ckpt["model_state"])
            if ckpt.get("optimizer_state") is not None:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            if ckpt.get("scheduler_state") is not None:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            scheduler.T_max = max(1, epochs)
            best_metric = float(ckpt.get("best_metric") if ckpt.get("best_metric") is not None else -float("inf"))
            best_epoch = int(ckpt.get("best_epoch") or 0)
            extra = ckpt.get("extra") or {}
            no_improve = int(extra.get("no_improve", 0))
            restore_rng_state(ckpt.get("rng_state"))
            best_path = store.model_best_torch_path(test_sid)
            if best_path.is_file():
                best_state = torch.load(best_path, map_location="cpu", weights_only=True)
            else:
                best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            prev_hist = store.load_epoch_history(test_sid)
            history = [r for r in prev_hist if int(r["epoch"]) <= ckpt_epoch]
            start_epoch = ckpt_epoch + 1
            resumed_count += 1
            store.append_log(
                test_sid,
                f"RESUME_MID_FOLD fold_{test_sid:02d} from epoch={ckpt_epoch} -> target_epochs={epochs} "
                f"(best_metric={best_metric:.4f} at epoch={best_epoch})",
            )
        else:
            store.append_log(
                test_sid,
                f"START model={model_name} device={device} epochs={epochs} inner_train={len(inner_train_subjs)} "
                f"subjs ({len(X_tr)}w) inner_val={len(inner_val_subjs)} subjs ({len(X_va)}w)",
            )

        train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32)))
        g_cpu = torch.Generator().manual_seed(seed + test_sid + start_epoch)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g_cpu)

        finished_early = False
        epochs_done = start_epoch - 1
        can_pr = len(np.unique(y_va)) == 2

        for epoch in range(start_epoch, epochs + 1):
            ep_t0 = time.monotonic()
            model.train()
            running_loss = 0.0
            seen = 0
            for xb, yb in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item()) * len(yb)
                seen += len(yb)

            scheduler.step()
            train_loss = running_loss / max(1, seen)

            # Evaluate inner_val loss + metrics
            val_prob = _predict_loader(model, X_va, device, batch_size * 2)
            with torch.no_grad():
                va_t = torch.from_numpy(y_va.astype(np.float32)).to(device)
                vp_clamped = torch.from_numpy(np.clip(val_prob, 1e-6, 1.0 - 1e-6)).to(device)
                val_logits = torch.log(vp_clamped / (1.0 - vp_clamped))
                val_loss = float(criterion(val_logits, va_t).item())

            val_pr = float(average_precision_score(y_va, val_prob)) if can_pr else -val_loss
            val_roc = float(roc_auc_score(y_va, val_prob)) if can_pr else float("nan")
            lr_now = float(optimizer.param_groups[0]["lr"])
            ep_sec = time.monotonic() - ep_t0

            history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_pr_auc": round(val_pr, 6),
                "val_roc_auc": round(val_roc, 6) if np.isfinite(val_roc) else "",
                "lr": f"{lr_now:.6e}",
                "elapsed_sec": round(ep_sec, 3),
            })
            store.save_epoch_history(test_sid, history)

            if val_pr > best_metric:
                best_metric = val_pr
                best_epoch = epoch
                no_improve = 0
                best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
                atomic_save_torch(store.model_best_torch_path(test_sid), best_state)
            else:
                no_improve += 1

            finished_early = patience > 0 and no_improve >= patience
            epochs_done = epoch

            store.save_resume_checkpoint(
                test_sid,
                epoch=epoch,
                model_state=model.state_dict(),
                optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict(),
                best_metric=best_metric,
                best_epoch=best_epoch,
                extra={"no_improve": no_improve, "finished_early": finished_early},
            )
            store.append_log(
                test_sid,
                f"epoch={epoch}/{epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_pr_auc={val_pr:.4f} lr={lr_now:.2e} ({ep_sec:.2f}s)",
            )
            if (epoch % max(1, commit_every_epochs) == 0) or finished_early or (epoch == epochs):
                commit_volume(modal_vol)
            if finished_early:
                break

        if best_state is None:
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        val_prob_best = _predict_loader(model, X_va, device, batch_size * 2)
        chosen_thr = select_best_threshold(y_va, val_prob_best)
        test_prob = _predict_loader(model, X_te, device, batch_size * 2)
        test_pred = (test_prob >= chosen_thr).astype(np.int8)

        elapsed = time.monotonic() - t0
        test_win = compute_window_metrics(y_te, test_prob, test_pred)
        fold_metrics = {
            "model": model_name,
            "epochs_completed": epochs_done,
            "best_epoch": best_epoch,
            "finished_early": finished_early,
            "inner_val_pr_auc": float(best_metric),
            "chosen_threshold": float(chosen_thr),
            "elapsed_sec": round(elapsed, 3),
            "n_inner_train_windows": int(len(X_tr)),
            "n_inner_val_windows": int(len(X_va)),
            "n_test_windows": int(len(X_te)),
            "n_test_pos": int((y_te == 1).sum()),
            "test_roc_auc": test_win["roc_auc"],
            "test_pr_auc": test_win["pr_auc"],
            "test_f1": test_win["f1"],
            "test_specificity": test_win["specificity"],
        }
        store.append_log(
            test_sid,
            f"DONE fold_{test_sid:02d} best_ep={best_epoch}/{epochs_done} thr={chosen_thr:.2f} "
            f"val_pr_auc={best_metric:.4f} test_pr_auc={test_win['pr_auc']} elapsed={elapsed:.2f}s",
        )
        store.finalize_fold(
            test_sid,
            fold_metrics=fold_metrics,
            test_preds={
                "probs": test_prob,
                "preds": test_pred,
                "y_true": y_te.astype(np.int8),
                "subject_id": dataset.subject_id[te_mask],
                "trial_name": dataset.trial_name[te_mask],
                "in_clean68": dataset.in_clean68[te_mask],
                "win_start": dataset.win_start[te_mask],
                "win_end": dataset.win_end[te_mask],
                "usable_flag": dataset.usable_flag[te_mask],
                "chosen_threshold": np.float32(chosen_thr),
            },
            val_preds={
                "probs": val_prob_best,
                "y_true": y_va.astype(np.int8),
                "subject_id": dataset.subject_id[va_mask],
                "chosen_threshold": np.float32(chosen_thr),
            },
            preprocess_state=preprocess,
            torch_best_state=best_state,
        )
        completed_now += 1
        done_total = sum(1 for sid in all_subjects if store.is_fold_done(sid))
        store.update_run_status(
            {"status": "running", "completed_folds": done_total, "total_folds": len(all_subjects), "last_fold": test_sid}
        )
        store.update_experiment_progress(
            status="running",
            completed_folds=done_total,
            total_folds=len(all_subjects),
            resumed_count=resumed_count,
        )
        commit_volume(modal_vol)
        print(
            f"[{idx}/{len(folds)}] fold={test_sid:02d} ep={epochs_done}(best={best_epoch}) "
            f"thr={chosen_thr:.2f} val_pr_auc={best_metric:.4f} test_pr_auc={test_win['pr_auc']} ({elapsed:.1f}s)",
            flush=True,
        )

    return completed_now, resumed_count
