"""Mask-aware full-trial PyTorch models (MS-TCN, MS-GCN, Mamba) with 30Hz native LOSO evaluation."""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from .artifacts import ExperimentStore, atomic_save_npz, atomic_save_torch, commit_volume, restore_rng_state
from .data_loader import FullTrialPoseDataset, split_inner_subjects
from .metrics import compute_window_metrics, select_best_threshold
from .models_torch import _lower_body_adjacency, _resolve_device

FULL_TRIAL_MODELS = (
    "mstcn_causal",
    "mstcn_acausal",
    "msgcn_causal",
    "msgcn_acausal",
    "mamba_causal",
    "mamba_bi",
)


def _compute_trial_raw_features(trial: dict[str, Any], joint_names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Compute strictly causal velocity, acceleration, and 8 global gait kinematics per trial."""
    xy = trial["xy"]              # (T, J, 2), NaN where ~vm
    vm = trial["valid_mask"]      # (T, J)
    t_len, n_joints, _ = xy.shape

    v_xy = np.full_like(xy, np.nan, dtype=np.float32)
    vv = np.zeros_like(vm, dtype=bool)
    vv[0] = vm[0]
    v_xy[0] = np.where(vm[0, :, None], 0.0, np.nan)
    v_adj = vm[1:] & vm[:-1]
    vv[1:] = v_adj
    v_xy[1:][v_adj] = (xy[1:] - xy[:-1])[v_adj] * np.float32(30.0)

    a_xy = np.full_like(xy, np.nan, dtype=np.float32)
    av = np.zeros_like(vm, dtype=bool)
    av[0] = vv[0]
    a_xy[0] = np.where(vv[0, :, None], 0.0, np.nan)
    a_adj = vv[1:] & vv[:-1]
    av[1:] = a_adj
    a_xy[1:][a_adj] = (v_xy[1:] - v_xy[:-1])[a_adj] * np.float32(30.0)

    names = list(joint_names)
    lk = names.index("L_Knee")
    rk = names.index("R_Knee")
    la = names.index("L_Ankle")
    ra = names.index("R_Ankle")

    g_ch = np.full((t_len, 8), np.nan, dtype=np.float32)
    g_vm = np.zeros((t_len, 8), dtype=bool)

    m_ank = vm[:, la] & vm[:, ra]
    ank_dx = np.where(m_ank, xy[:, la, 0] - xy[:, ra, 0], np.nan)
    ank_dy = np.where(m_ank, xy[:, la, 1] - xy[:, ra, 1], np.nan)
    g_ch[:, 0] = ank_dx
    g_ch[:, 1] = ank_dy
    g_ch[:, 2] = np.where(m_ank, np.hypot(ank_dx, ank_dy), np.nan)
    g_vm[:, 0:3] = m_ank[:, None]

    m_knee = vm[:, lk] & vm[:, rk]
    g_ch[:, 3] = np.where(m_knee, xy[:, lk, 0] - xy[:, rk, 0], np.nan)
    g_vm[:, 3] = m_knee

    for ch_i, j_idx in ((4, la), (5, ra), (6, lk), (7, rk)):
        mv = vv[:, j_idx]
        g_ch[:, ch_i] = np.where(mv, np.hypot(v_xy[:, j_idx, 0], v_xy[:, j_idx, 1]), np.nan)
        g_vm[:, ch_i] = mv

    return {
        "trial_name": trial["trial_name"],
        "subject_id": trial["subject_id"],
        "xy": xy,
        "vm": vm,
        "v_xy": v_xy,
        "vv": vv,
        "a_xy": a_xy,
        "av": av,
        "g_ch": g_ch,
        "g_vm": g_vm,
        "imp": trial["imputed_mask"],
        "conf": trial["conf"],
        "imu": trial["inside_imu_mask"],
        "y_fog": trial["y_fog"],
        "win_start": trial["win_start"],
        "win_end": trial["win_end"],
        "win_y": trial["win_y"],
        "win_usable": trial["win_usable"],
    }


def _fit_trial_standardizer(train_feats: list[dict[str, np.ndarray]], joint_names: tuple[str, ...]) -> dict[str, Any]:
    n_joints = len(joint_names)
    mean_xy = np.zeros((n_joints, 2), dtype=np.float32)
    std_xy = np.ones((n_joints, 2), dtype=np.float32)
    mean_v = np.zeros((n_joints, 2), dtype=np.float32)
    std_v = np.ones((n_joints, 2), dtype=np.float32)
    mean_a = np.zeros((n_joints, 2), dtype=np.float32)
    std_a = np.ones((n_joints, 2), dtype=np.float32)
    mean_g = np.zeros(8, dtype=np.float32)
    std_g = np.ones(8, dtype=np.float32)

    xy_all = np.concatenate([f["xy"] for f in train_feats], axis=0)
    vm_all = np.concatenate([f["vm"] for f in train_feats], axis=0)
    v_all = np.concatenate([f["v_xy"] for f in train_feats], axis=0)
    vv_all = np.concatenate([f["vv"] for f in train_feats], axis=0)
    a_all = np.concatenate([f["a_xy"] for f in train_feats], axis=0)
    av_all = np.concatenate([f["av"] for f in train_feats], axis=0)
    g_all = np.concatenate([f["g_ch"] for f in train_feats], axis=0)
    gvm_all = np.concatenate([f["g_vm"] for f in train_feats], axis=0)
    imu_all = np.concatenate([f["imu"] for f in train_feats], axis=0)

    for j in range(n_joints):
        mj = vm_all[:, j] & imu_all
        if mj.any():
            pts = xy_all[:, j, :][mj].astype(np.float64)
            mean_xy[j] = pts.mean(axis=0).astype(np.float32)
            std_xy[j] = np.maximum(pts.std(axis=0), 1e-4).astype(np.float32)
        mv = vv_all[:, j] & imu_all
        if mv.any():
            vel = v_all[:, j, :][mv].astype(np.float64)
            mean_v[j] = vel.mean(axis=0).astype(np.float32)
            std_v[j] = np.maximum(vel.std(axis=0), 1e-4).astype(np.float32)
        ma = av_all[:, j] & imu_all
        if ma.any():
            acc = a_all[:, j, :][ma].astype(np.float64)
            mean_a[j] = acc.mean(axis=0).astype(np.float32)
            std_a[j] = np.maximum(acc.std(axis=0), 1e-4).astype(np.float32)

    for c in range(8):
        mc = gvm_all[:, c] & imu_all
        if mc.any():
            vals = g_all[:, c][mc].astype(np.float64)
            mean_g[c] = np.float32(vals.mean())
            std_g[c] = np.float32(max(vals.std(), 1e-4))

    return {
        "type": "mask_aware_fulltrial_standardizer",
        "joint_names": list(joint_names),
        "mean_xy": mean_xy,
        "std_xy": std_xy,
        "mean_v": mean_v,
        "std_v": std_v,
        "mean_a": mean_a,
        "std_a": std_a,
        "mean_g": mean_g,
        "std_g": std_g,
    }


def _apply_trial_standardizer(tr: dict[str, np.ndarray], state: dict[str, Any]) -> dict[str, Any]:
    """Return standardized node_x (T, J, 9), global_x (T, 8), flat_x (T, J*9+8), mask, target."""
    xy, vm = tr["xy"], tr["vm"]
    v_xy, vv = tr["v_xy"], tr["vv"]
    a_xy, av = tr["a_xy"], tr["av"]
    g_ch, g_vm = tr["g_ch"], tr["g_vm"]
    t_len, n_joints, _ = xy.shape

    node_x = np.zeros((t_len, n_joints, 9), dtype=np.float32)
    xy_norm = np.where(vm[:, :, None], (xy - state["mean_xy"][None, :, :]) / state["std_xy"][None, :, :], 0.0)
    v_norm = np.where(vv[:, :, None], (v_xy - state["mean_v"][None, :, :]) / state["std_v"][None, :, :], 0.0)
    a_norm = np.where(av[:, :, None], (a_xy - state["mean_a"][None, :, :]) / state["std_a"][None, :, :], 0.0)

    node_x[:, :, 0:2] = xy_norm
    node_x[:, :, 2:4] = v_norm
    node_x[:, :, 4:6] = a_norm
    node_x[:, :, 6] = np.where(vm, tr["conf"], 0.0).astype(np.float32)
    node_x[:, :, 7] = vm.astype(np.float32)
    node_x[:, :, 8] = tr["imp"].astype(np.float32)

    global_x = np.where(g_vm, (g_ch - state["mean_g"][None, :]) / state["std_g"][None, :], 0.0).astype(np.float32)
    flat_x = np.concatenate([node_x.reshape(t_len, n_joints * 9), global_x], axis=-1).astype(np.float32)

    return {
        "trial_name": tr["trial_name"],
        "node_x": node_x,
        "global_x": global_x,
        "flat_x": flat_x,
        "imu": tr["imu"],
        "y_fog": tr["y_fog"],
        "win_start": tr["win_start"],
        "win_end": tr["win_end"],
        "win_y": tr["win_y"],
    }


class _ChannelLayerNorm1d(nn.Module):
    """Per-timestep channel LayerNorm on (B, C, T) — strictly zero cross-timestep mixing."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class _DilatedConv1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        dilation: int = 1,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.causal = causal
        self.pad_left = (kernel_size - 1) * dilation if causal else 0
        sym_pad = 0 if causal else ((kernel_size - 1) * dilation) // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=sym_pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0:
            x = F.pad(x, (self.pad_left, 0))
        return self.conv(x)


class _DilatedResidualBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, causal: bool, dropout: float = 0.30) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _DilatedConv1d(ch, ch, kernel_size=3, dilation=dilation, causal=causal),
            _ChannelLayerNorm1d(ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _RefinementStage(nn.Module):
    """Probability-to-logits temporal refinement stage shared across MS-TCN / MS-GCN / Mamba."""

    def __init__(
        self,
        hidden: int = 64,
        causal: bool = True,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, hidden, kernel_size=1), nn.GELU())
        self.blocks = nn.Sequential(*[_DilatedResidualBlock(hidden, d, causal, dropout) for d in dilations])
        self.head = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, probs_1d: torch.Tensor) -> torch.Tensor:
        # probs_1d: (B, 1, T)
        return self.head(self.blocks(self.stem(probs_1d))).squeeze(1)


class FullTrialMSTCN(nn.Module):
    """Multi-stage dilated TCN operating over full uncropped 30Hz trials (causal or acausal)."""

    def __init__(
        self,
        in_dim: int,
        hidden: int = 64,
        causal: bool = True,
        n_stages: int = 3,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_dim, hidden, kernel_size=1), nn.GELU())
        self.s1_blocks = nn.Sequential(
            *[_DilatedResidualBlock(hidden, d, causal, dropout) for d in (1, 2, 4, 8, 16, 32, 64, 128, 256)]
        )
        self.s1_head = nn.Conv1d(hidden, 1, kernel_size=1)
        self.refine_stages = nn.ModuleList(
            [
                _RefinementStage(hidden=hidden, causal=causal, dilations=(1, 2, 4, 8, 16, 32, 64), dropout=dropout)
                for _ in range(max(0, n_stages - 1))
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # x: (B, T, in_dim)
        h = self.s1_blocks(self.stem(x.transpose(1, 2)))
        logits = self.s1_head(h).squeeze(1)
        outputs = [logits]
        for stage in self.refine_stages:
            logits = stage(torch.sigmoid(outputs[-1]).unsqueeze(1))
            outputs.append(logits)
        return outputs


class _FullTrialSTGCNBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        n_joints: int,
        dilation: int,
        causal: bool,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.edge_delta = nn.Parameter(torch.zeros(n_joints, n_joints))
        self.spatial = nn.Linear(in_ch, out_ch)
        self.norm1 = nn.LayerNorm(out_ch)
        self.tcn = _DilatedConv1d(out_ch, out_ch, kernel_size=3, dilation=dilation, causal=causal)
        self.norm2 = nn.LayerNorm(out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Linear(in_ch, out_ch) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (B, T, J, C)
        res = self.res(x)
        eff_adj = adj + 0.1 * torch.tanh(self.edge_delta)
        s = torch.einsum("uv,btvc->btuc", eff_adj, x)
        s = F.gelu(self.norm1(self.spatial(s)))

        b, t, j, c = s.shape
        tc = s.permute(0, 2, 3, 1).reshape(b * j, c, t)
        tc = self.tcn(tc).reshape(b, j, c, t).permute(0, 3, 1, 2)
        return self.drop(F.gelu(self.norm2(tc))) + res


class FullTrialMSGCN(nn.Module):
    """Multi-stage spatio-temporal graph network (LB4 / LB8) + temporal refinement stages."""

    def __init__(
        self,
        n_joints: int,
        node_ch: int = 9,
        hidden: int = 64,
        causal: bool = True,
        n_stages: int = 3,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.register_buffer("adj", _lower_body_adjacency(n_joints))
        dils = (1, 2, 4, 8, 16, 32, 64)
        self.gcn_blocks = nn.ModuleList(
            [
                _FullTrialSTGCNBlock(node_ch if i == 0 else hidden, hidden, n_joints, d, causal, dropout)
                for i, d in enumerate(dils)
            ]
        )
        self.stage1_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.refine_stages = nn.ModuleList(
            [
                _RefinementStage(hidden=hidden, causal=causal, dilations=dils, dropout=dropout)
                for _ in range(max(0, n_stages - 1))
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # x: (B, T, J, 9)
        h = x
        for blk in self.gcn_blocks:
            h = blk(h, self.adj)
        pooled = torch.cat([h.mean(dim=2), h.max(dim=2).values], dim=-1)
        logits = self.stage1_head(pooled).squeeze(-1)
        outputs = [logits]
        for stage in self.refine_stages:
            logits = stage(torch.sigmoid(outputs[-1]).unsqueeze(1))
            outputs.append(logits)
        return outputs


def _parallel_selective_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hillis-Steele associative scan solving h_t = a_t * h_{t-1} + b_t strictly in FP32 without in-place edits."""
    a = a.float()
    b = b.float()
    t_len = a.shape[1]
    step = 1
    while step < t_len:
        b = torch.cat([b[:, :step], a[:, step:] * b[:, :-step] + b[:, step:]], dim=1)
        if step * 2 < t_len:
            a = torch.cat([a[:, :step], a[:, step:] * a[:, :-step]], dim=1)
        step *= 2
    return b


class _CausalMambaBlock(nn.Module):
    def __init__(self, d_model: int = 64, d_state: int = 8, expand: int = 1, d_conv: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.d_conv = d_conv

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner, padding=0)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        self.b_proj = nn.Linear(self.d_inner, d_state)
        self.c_proj = nn.Linear(self.d_inner, d_state)

        a_init = torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(a_init)
        self.D = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def _scan_core(self, h: torch.Tensor) -> torch.Tensor:
        x_raw, z = self.in_proj(h).chunk(2, dim=-1)
        x_conv = self.conv1d(F.pad(x_raw.transpose(1, 2), (self.d_conv - 1, 0))).transpose(1, 2)
        x = F.silu(x_conv)

        # Keep discretization & associative scan strictly in FP32 to prevent underflow/NaN on T4
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            x_f = x.float()
            dt = F.softplus(self.dt_proj(x_f))
            b_mat = self.b_proj(x_f)
            c_mat = self.c_proj(x_f)
            a_neg = -torch.exp(self.A_log.float())
            a_disc = torch.exp(torch.clamp(dt.unsqueeze(-1) * a_neg[None, None, :, :], min=-30.0, max=0.0))
            b_disc = (dt * x_f).unsqueeze(-1) * b_mat.unsqueeze(2)
            states = _parallel_selective_scan(a_disc, b_disc)
            y_f = (states * c_mat.unsqueeze(2)).sum(dim=-1) + x_f * self.D[None, None, :].float()

        y = y_f.to(dtype=z.dtype) * F.silu(z)
        return self.out_proj(y)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self._scan_core(h)


class _MambaLayer(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        d_state: int = 8,
        expand: int = 1,
        d_conv: int = 4,
        bidirectional: bool = False,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.norm = nn.LayerNorm(d_model)
        self.fwd_ssm = _CausalMambaBlock(d_model=d_model, d_state=d_state, expand=expand, d_conv=d_conv)
        if bidirectional:
            self.bwd_ssm = _CausalMambaBlock(d_model=d_model, d_state=d_state, expand=expand, d_conv=d_conv)
            self.merge = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        y_fwd = self.fwd_ssm(h)
        if self.bidirectional:
            y_bwd = torch.flip(self.bwd_ssm(torch.flip(h, dims=[1])), dims=[1])
            y = self.merge(torch.cat([y_fwd, y_bwd], dim=-1))
        else:
            y = y_fwd
        return x + self.drop(y)


class FullTrialMamba(nn.Module):
    """30Hz Conv1d stem + strictly-causal 2x subsampled Selective SSM (Causal/Bi-Mamba) + refinement."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 64,
        d_state: int = 8,
        expand: int = 1,
        d_conv: int = 4,
        n_layers: int = 3,
        bidirectional: bool = False,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        is_causal = not bidirectional
        self.stem_proj = nn.Conv1d(in_dim, d_model, kernel_size=1)
        self.stem_conv1 = _DilatedConv1d(d_model, d_model, kernel_size=3, dilation=1, causal=is_causal)
        self.stem_norm1 = _ChannelLayerNorm1d(d_model)
        self.stem_conv2 = _DilatedConv1d(d_model, d_model, kernel_size=3, dilation=2, causal=is_causal)
        self.stem_norm2 = _ChannelLayerNorm1d(d_model)
        self.layers = nn.ModuleList(
            [
                _MambaLayer(
                    d_model=d_model,
                    d_state=d_state,
                    expand=expand,
                    d_conv=d_conv,
                    bidirectional=bidirectional,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.refine = _RefinementStage(
            hidden=d_model,
            causal=is_causal,
            dilations=(1, 2, 4, 8, 16),
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h = F.gelu(self.stem_proj(x.transpose(1, 2)))
        h = F.gelu(self.stem_norm1(self.stem_conv1(h)))
        h30 = F.gelu(self.stem_norm2(self.stem_conv2(h))).transpose(1, 2)
        h_down = h30[:, 0::2, :]
        for layer in self.layers:
            h_down = layer(h_down)
        h_up = h_down.repeat_interleave(2, dim=1)[:, : x.shape[1], :]
        h_fused = self.out_norm(h30 + h_up)
        logits1 = self.head(h_fused).squeeze(-1)
        logits2 = self.refine(torch.sigmoid(logits1).unsqueeze(1))
        return [logits1, logits2]


def _build_fulltrial_model(model_name: str, n_joints: int, node_ch: int = 9, global_ch: int = 8) -> nn.Module:
    flat_dim = n_joints * node_ch + global_ch
    if model_name == "mstcn_causal":
        return FullTrialMSTCN(in_dim=flat_dim, causal=True)
    if model_name == "mstcn_acausal":
        return FullTrialMSTCN(in_dim=flat_dim, causal=False)
    if model_name == "msgcn_causal":
        return FullTrialMSGCN(n_joints=n_joints, node_ch=node_ch, causal=True)
    if model_name == "msgcn_acausal":
        return FullTrialMSGCN(n_joints=n_joints, node_ch=node_ch, causal=False)
    if model_name == "mamba_causal":
        return FullTrialMamba(in_dim=flat_dim, bidirectional=False)
    if model_name == "mamba_bi":
        return FullTrialMamba(in_dim=flat_dim, bidirectional=True)
    raise ValueError(f"Unsupported full-trial model {model_name!r}; expected one of {FULL_TRIAL_MODELS}")


def _multistage_fog_loss(
    stage_logits: list[torch.Tensor],
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor,
    tmse_weight: float = 0.15,
) -> torch.Tensor:
    """Deeply supervised masked BCEWithLogits + truncated MSE temporal smoothness loss."""
    targets_f = targets.float()
    mask_f = mask.float()
    pw_f = pos_weight.float()
    total_loss = stage_logits[0].new_zeros((), dtype=torch.float32)
    denom = mask_f.sum().clamp_min(1.0)
    m_adj = mask_f[:, 1:] * mask_f[:, :-1]
    adj_denom = m_adj.sum().clamp_min(1.0)

    for logits in stage_logits:
        lg = logits.float()
        bce_map = F.binary_cross_entropy_with_logits(lg, targets_f, pos_weight=pw_f, reduction="none")
        bce = (bce_map * mask_f).sum() / denom

        log_p1 = F.logsigmoid(lg)
        log_p0 = F.logsigmoid(-lg)
        d1 = torch.clamp(log_p1[:, 1:] - log_p1[:, :-1], min=-4.0, max=4.0).pow(2)
        d0 = torch.clamp(log_p0[:, 1:] - log_p0[:, :-1], min=-4.0, max=4.0).pow(2)
        tmse = 0.5 * ((d1 + d0) * m_adj).sum() / adj_denom

        total_loss = total_loss + bce + tmse_weight * tmse
    return total_loss


def _model_input_key(model_name: str) -> str:
    return "node_x" if model_name.startswith("msgcn_") else "flat_x"


def _sample_epoch_batches(
    train_data: list[dict[str, Any]],
    *,
    input_key: str,
    crop_len: int,
    crops_per_trial: int,
    batch_size: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build lightly augmented random trial crops and group into shuffled mini-batches."""
    crops_x: list[np.ndarray] = []
    crops_y: list[np.ndarray] = []
    crops_m: list[np.ndarray] = []

    for tr in train_data:
        x_full = tr[input_key]
        y_full = tr["y_fog"]
        m_full = tr["imu"]
        t_len = len(y_full)

        for _ in range(crops_per_trial):
            if t_len >= crop_len:
                start = int(rng.integers(0, t_len - crop_len + 1))
                x_c = x_full[start : start + crop_len].copy()
                y_c = y_full[start : start + crop_len].astype(np.float32)
                m_c = m_full[start : start + crop_len].astype(np.float32)
            else:
                pad_t = crop_len - t_len
                pad_shape = (pad_t,) + x_full.shape[1:]
                x_c = np.concatenate([x_full.copy(), np.zeros(pad_shape, dtype=np.float32)], axis=0)
                y_c = np.concatenate([y_full.astype(np.float32), np.zeros(pad_t, dtype=np.float32)], axis=0)
                m_c = np.concatenate([m_full.astype(np.float32), np.zeros(pad_t, dtype=np.float32)], axis=0)

            # Apply jitter strictly on kinematic channels (0..5 per joint + trailing 8 global), never binary masks
            if input_key == "node_x":
                vm_j = x_c[:, :, 7:8] > 0.5
                noise = rng.normal(0.0, 0.02, size=x_c[:, :, 0:6].shape).astype(np.float32)
                x_c[:, :, 0:6] += np.where(vm_j, noise, 0.0)
                if rng.random() < 0.05:
                    s_len = int(rng.integers(5, 16))
                    s0 = int(rng.integers(0, max(1, crop_len - s_len)))
                    x_c[s0 : s0 + s_len, :, :] = 0.0
            else:
                n_j = (x_c.shape[1] - 8) // 9
                x_node = x_c[:, : n_j * 9].reshape(crop_len, n_j, 9)
                vm_j = x_node[:, :, 7:8] > 0.5
                x_node[:, :, 0:6] += np.where(
                    vm_j, rng.normal(0.0, 0.02, size=x_node[:, :, 0:6].shape).astype(np.float32), 0.0
                )
                g_noise = rng.normal(0.0, 0.02, size=(crop_len, 8)).astype(np.float32)
                all_j_valid = vm_j[:, :, 0].any(axis=1, keepdims=True)
                x_c[:, n_j * 9 :] += np.where(all_j_valid, g_noise, 0.0)
                if rng.random() < 0.05:
                    s_len = int(rng.integers(5, 16))
                    s0 = int(rng.integers(0, max(1, crop_len - s_len)))
                    x_c[s0 : s0 + s_len, :] = 0.0

            crops_x.append(x_c)
            crops_y.append(y_c)
            crops_m.append(m_c)

    order = rng.permutation(len(crops_x))
    batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        batches.append(
            (
                np.stack([crops_x[k] for k in idx], axis=0),
                np.stack([crops_y[k] for k in idx], axis=0),
                np.stack([crops_m[k] for k in idx], axis=0),
            )
        )
    return batches


@torch.no_grad()
def _predict_full_trials(
    model: nn.Module,
    trials_data: list[dict[str, Any]],
    *,
    input_key: str,
    device: torch.device,
    pos_weight: torch.Tensor | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, float]:
    """Run uncropped full-trial forward passes, return frame probs, window probs, window y, and mean BCE loss."""
    model.eval()
    frame_probs: dict[str, np.ndarray] = {}
    win_probs_list: list[np.ndarray] = []
    win_y_list: list[np.ndarray] = []
    loss_sum = 0.0
    mask_sum = 0.0

    for tr in trials_data:
        xb = torch.from_numpy(tr[input_key]).unsqueeze(0).to(device, non_blocking=True)
        logits_list = model(xb)
        final_logits = logits_list[-1][0].float()
        f_prob = torch.sigmoid(final_logits).cpu().numpy().astype(np.float32)
        frame_probs[tr["trial_name"]] = f_prob

        if pos_weight is not None:
            yb = torch.from_numpy(tr["y_fog"].astype(np.float32)).to(device)
            mb = torch.from_numpy(tr["imu"].astype(np.float32)).to(device)
            bce = F.binary_cross_entropy_with_logits(final_logits, yb, pos_weight=pos_weight, reduction="none")
            loss_sum += float((bce * mb).sum().item())
            mask_sum += float(mb.sum().item())

        ws_arr = tr["win_start"]
        we_arr = tr["win_end"]
        w_probs = np.array([f_prob[ws:we].mean() for ws, we in zip(ws_arr, we_arr)], dtype=np.float32)
        win_probs_list.append(w_probs)
        win_y_list.append(tr["win_y"])

    win_prob_cat = np.concatenate(win_probs_list, axis=0) if win_probs_list else np.zeros(0, dtype=np.float32)
    win_y_cat = np.concatenate(win_y_list, axis=0) if win_y_list else np.zeros(0, dtype=np.int8)
    mean_bce = loss_sum / max(1.0, mask_sum)
    return frame_probs, win_prob_cat, win_y_cat, float(mean_bce)


def train_fulltrial_loso(
    dataset: FullTrialPoseDataset,
    store: ExperimentStore,
    *,
    model_name: str,
    folds: list[int],
    all_subjects: list[int],
    seed: int = 42,
    epochs: int = 50,
    batch_size: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 15,
    commit_every_epochs: int = 10,
    crop_len: int = 1800,
    crops_per_trial: int = 2,
    device_pref: str = "auto",
    resume: bool = True,
    modal_vol: Any | None = None,
) -> tuple[int, int]:
    """Run zero-leakage LOSO full-trial training & evaluation with epoch checkpointing."""
    if model_name not in FULL_TRIAL_MODELS:
        raise ValueError(f"Unsupported full-trial model {model_name!r}; expected one of {FULL_TRIAL_MODELS}")

    if resume:
        all_done = True
        for sid in folds:
            dm = store.load_fold_metrics(sid)
            f_path = store.fold_dir(sid) / "test_frame_preds.npz"
            if not (
                store.is_fold_done(sid)
                and f_path.is_file()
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
    n_joints = len(dataset.joint_names)
    input_key = _model_input_key(model_name)
    trial_feats = [_compute_trial_raw_features(t, dataset.joint_names) for t in dataset.trials]
    y_by_subject = {sid: int((dataset.y[dataset.subject_id == sid] == 1).sum()) for sid in all_subjects}

    resumed_count = 0
    completed_now = 0

    for idx, test_sid in enumerate(folds, start=1):
        done_metrics = store.load_fold_metrics(test_sid) if resume else None
        f_path = store.fold_dir(test_sid) / "test_frame_preds.npz"
        if resume and store.is_fold_done(test_sid) and f_path.is_file() and done_metrics is not None:
            if bool(done_metrics.get("finished_early", False)) or int(done_metrics.get("epochs_completed", 0)) >= epochs:
                resumed_count += 1
                store.append_log(test_sid, f"RESUME_SKIP fold_{test_sid:02d} already done.")
                continue

        t0 = time.monotonic()
        inner_train_subjs, inner_val_subjs = split_inner_subjects(
            all_subjects, y_by_subject, test_subject_id=test_sid, seed=seed, val_fraction=0.20
        )
        tr_set, va_set = set(inner_train_subjs), set(inner_val_subjs)
        tr_raw = [f for f in trial_feats if f["subject_id"] in tr_set]
        va_raw = [f for f in trial_feats if f["subject_id"] in va_set]
        te_raw = [f for f in trial_feats if f["subject_id"] == test_sid]

        preprocess = _fit_trial_standardizer(tr_raw, dataset.joint_names)
        tr_data = [_apply_trial_standardizer(f, preprocess) for f in tr_raw]
        va_data = [_apply_trial_standardizer(f, preprocess) for f in va_raw]
        te_data = [_apply_trial_standardizer(f, preprocess) for f in te_raw]

        torch.manual_seed(seed + test_sid)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + test_sid)

        model = _build_fulltrial_model(model_name, n_joints=n_joints, node_ch=9, global_ch=8).to(device)
        pos_f = sum(int(((t["y_fog"] == 1) & t["imu"]).sum()) for t in tr_data)
        neg_f = sum(int(((t["y_fog"] == 0) & t["imu"]).sum()) for t in tr_data)
        pos_weight = torch.tensor([min(float(neg_f / max(1, pos_f)), 10.0)], dtype=torch.float32, device=device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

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
                f"START model={model_name} device={device} epochs={epochs} train_trials={len(tr_data)} val_trials={len(va_data)}",
            )

        rng = np.random.default_rng(seed * 1009 + test_sid + start_epoch)
        finished_early = False
        epochs_done = start_epoch - 1

        for epoch in range(start_epoch, epochs + 1):
            ep_t0 = time.monotonic()
            model.train()
            running_loss = 0.0
            seen_batches = 0
            batches = _sample_epoch_batches(
                tr_data, input_key=input_key, crop_len=crop_len, crops_per_trial=crops_per_trial,
                batch_size=batch_size, rng=rng,
            )

            for xb_np, yb_np, mb_np in batches:
                xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
                yb = torch.from_numpy(yb_np).to(device, non_blocking=True)
                mb = torch.from_numpy(mb_np).to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                stage_logits = model(xb)
                loss = _multistage_fog_loss(stage_logits, yb, mb, pos_weight=pos_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                running_loss += float(loss.item())
                seen_batches += 1

            scheduler.step()
            train_loss = running_loss / max(1, seen_batches)

            _, val_win_prob, y_va_win, val_loss = _predict_full_trials(
                model, va_data, input_key=input_key, device=device, pos_weight=pos_weight
            )
            can_pr = len(np.unique(y_va_win)) == 2
            val_pr = float(average_precision_score(y_va_win, val_win_prob)) if can_pr else -val_loss
            lr_now = float(optimizer.param_groups[0]["lr"])
            ep_sec = time.monotonic() - ep_t0

            history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_pr_auc": round(val_pr, 6),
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

        _, val_prob_best, y_va_win, _ = _predict_full_trials(model, va_data, input_key=input_key, device=device)
        chosen_thr = select_best_threshold(y_va_win, val_prob_best)

        te_frame_probs, te_win_prob, y_te_win, _ = _predict_full_trials(
            model, te_data, input_key=input_key, device=device
        )
        te_win_pred = (te_win_prob >= chosen_thr).astype(np.int8)

        # Build aligned window metadata arrays matching dataset window concatenation order for test_sid
        te_subj_w = np.concatenate([np.full(len(t["win_y"]), test_sid, dtype=np.int32) for t in te_raw], axis=0)
        te_tname_w = np.asarray([n for t in te_raw for n in [t["trial_name"]] * len(t["win_y"])])
        te_clean_w = np.ones(len(te_win_prob), dtype=bool) if dataset.cohort == "clean68" else np.concatenate(
            [np.full(len(t["win_y"]), bool(dataset.trials_meta[t["trial_name"]]["in_clean68"]), dtype=bool) for t in te_raw]
        )
        te_ws_w = np.concatenate([t["win_start"] for t in te_raw], axis=0)
        te_we_w = np.concatenate([t["win_end"] for t in te_raw], axis=0)
        te_use_w = np.concatenate([t["win_usable"] for t in te_raw], axis=0)
        va_subj_w = np.concatenate(
            [np.full(len(t["win_y"]), t["subject_id"], dtype=np.int32) for t in va_raw], axis=0
        )

        # Persist native 30Hz trial predictions atomically before finalizing fold_metrics.json
        frame_arrays: dict[str, Any] = {f"prob__{tname}": fp for tname, fp in te_frame_probs.items()}
        frame_arrays["chosen_threshold"] = np.float32(chosen_thr)
        atomic_save_npz(f_path, compressed=True, **frame_arrays)

        elapsed = time.monotonic() - t0
        test_win = compute_window_metrics(y_te_win, te_win_prob, te_win_pred)
        fold_metrics = {
            "model": model_name,
            "epochs_completed": epochs_done,
            "best_epoch": best_epoch,
            "finished_early": finished_early,
            "inner_val_pr_auc": float(best_metric),
            "chosen_threshold": float(chosen_thr),
            "elapsed_sec": round(elapsed, 3),
            "n_train_trials": len(tr_data),
            "n_val_trials": len(va_data),
            "n_test_trials": len(te_data),
            "n_test_windows": int(len(te_win_prob)),
            "n_test_pos": int((y_te_win == 1).sum()),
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
                "probs": te_win_prob,
                "preds": te_win_pred,
                "y_true": y_te_win.astype(np.int8),
                "subject_id": te_subj_w,
                "trial_name": te_tname_w,
                "in_clean68": te_clean_w,
                "win_start": te_ws_w,
                "win_end": te_we_w,
                "usable_flag": te_use_w,
                "chosen_threshold": np.float32(chosen_thr),
            },
            val_preds={
                "probs": val_prob_best,
                "y_true": y_va_win.astype(np.int8),
                "subject_id": va_subj_w,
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
