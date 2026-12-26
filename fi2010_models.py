"""Clean-Room PyTorch Architectures for Official FI-2010 Benchmark:
1. Canonical DeepLOB (Zhang et al., IEEE TSP 2019) faithful baseline.
2. BW-LOB-PRISM: Translation-Invariant Multi-Scale Spatial-Temporal WaveNet-TCN + BiGRU
   with Exact Z2 Bid-Ask Irrep Decomposition, Training-Only Future-State LOB World-Model,
   and Multi-Horizon Joint Supervision (k = 10, 20, 30, 50, 100).
3. BW-LOB-PRISM-Ablation-NoZ2WM: Identical spatial-temporal backbone without Z2 Irrep
   decomposition and without future-state LOB world-model supervision.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

Z2_SWAP_LIST = [x for l in range(10) for x in (4 * l + 2, 4 * l + 3, 4 * l + 0, 4 * l + 1)]


def canonicalize_window_torch(x: torch.Tensor) -> torch.Tensor:
    """Make (B, T, 40) raw FI-2010 LOB window strictly price-level translation invariant.

    Subtracts the window-end mid-price m_last = 0.5*(AskP_1[T-1] + BidP_1[T-1]) from ALL 20 price
    columns (0::2) across all T steps. Volumes (1::2) are left untouched.
    Strictly causal (uses only t <= T-1) and exact under Z2 reflection around m_last!
    """
    m_last = 0.5 * (x[:, -1:, 0:1] + x[:, -1:, 2:3])  # (B, 1, 1)
    out = x.clone()
    out[:, :, 0::2] = out[:, :, 0::2] - m_last
    return out


def apply_z2_lob_torch(x_can: torch.Tensor, swap_idx: torch.Tensor) -> torch.Tensor:
    """Exact Z2 Bid-Ask Involution on canonicalized (B, T, 40) LOB tensor.

    Swaps (AskP_l, AskV_l) <-> (BidP_l, BidV_l) and negates all centered prices p' -> -p'.
    Satisfies Z2(Z2(x)) == x BIT-EXACTLY and maps labels (Down, Stat, Up) -> (Up, Stat, Down)!
    """
    out = x_can.index_select(2, swap_idx).clone()
    out[:, :, 0::2] = -out[:, :, 0::2]
    return out


class CanonicalDeepLOB(nn.Module):
    """Faithful PyTorch reproduction of DeepLOB (Zhang, Zohren, Roberts, IEEE TSP 2019).

    Input: (B, T=100, 40) raw Z-scored FI-2010 LOB snapshots -> reshaped to (B, 1, 100, 40).
    Outputs: (B, 3) logits for (Down, Stationary, Up) at a single horizon k.
    """
    def __init__(self, n_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.Tanh(),
            nn.BatchNorm2d(32),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 10)),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(32),
        )
        self.inp1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=(3, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(64),
        )
        self.inp2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=(5, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(64),
        )
        self.inp3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01),
            nn.BatchNorm2d(64),
        )
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(1)  # (B, 1, T, 40)
        h = self.conv1(h)
        h = self.conv2(h)
        h = self.conv3(h)
        h = torch.cat([self.inp1(h), self.inp2(h), self.inp3(h)], dim=1)  # (B, 192, T, 1)
        h = h.squeeze(-1).transpose(1, 2)  # (B, T, 192)
        h, _ = self.lstm(h)
        return self.fc(h[:, -1, :])


class CausalGatedTCNBlock(nn.Module):
    """Strictly causal left-padded Gated WaveNet-TCN block with Squeeze-Excite."""
    def __init__(self, d_model: int, dilation: int, dropout: float = 0.15):
        super().__init__()
        self.pad = 2 * dilation  # kernel_size = 3 -> left pad = 2*dilation for strict causality
        self.norm = nn.LayerNorm(d_model)
        self.conv_f = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=dilation)
        self.conv_g = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=dilation)
        self.se = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, d_model),
            nn.Sigmoid(),
        )
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)  # (B, D, T)
        h = F.pad(h, (self.pad, 0))
        z = torch.tanh(self.conv_f(h)) * torch.sigmoid(self.conv_g(h))
        z = z.transpose(1, 2)  # (B, T, D)
        w = self.se(z.mean(dim=1)).unsqueeze(1)
        return x + self.drop(self.proj(z * w))


class PRISMLOBBackbone(nn.Module):
    """Multi-Scale Spatial LOB Hierarchy + Causal Microstructure Stream + Dilated WaveNet-TCN + BiGRU."""
    def __init__(self, d_model: int = 128, dropout: float = 0.15):
        super().__init__()
        # Spatial LOB hierarchy (GroupNorm: zero cross-day running-stat drift & exact per-sample Z2!)
        self.sp1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.SiLU(),
            nn.GroupNorm(8, 32),
        )
        self.sp2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.SiLU(),
            nn.GroupNorm(8, 32),
        )
        self.sp3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 10)),
            nn.SiLU(),
            nn.GroupNorm(8, 64),
        )
        # Explicit causal microstructure stream (24 exact Z2-covariant channels per step!)
        self.micro_proj = nn.Sequential(
            nn.Linear(24, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # Multi-scale causal dilated WaveNet-TCN
        self.tcn = nn.ModuleList([
            CausalGatedTCNBlock(d_model, dilation=1, dropout=dropout),
            CausalGatedTCNBlock(d_model, dilation=2, dropout=dropout),
            CausalGatedTCNBlock(d_model, dilation=4, dropout=dropout),
            CausalGatedTCNBlock(d_model, dilation=8, dropout=dropout),
        ])
        # Bidirectional GRU over the 100-tick causal sequence representation
        self.bigru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.attn_w = nn.Linear(d_model, 1)
        # Fuse last step, attention pool, recent-10 mean, and last-minus-t90 delta -> 4*d_model -> 2*d_model
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
        )

    @staticmethod
    def _micro_features(x_can: torch.Tensor) -> torch.Tensor:
        """Compute 24 exact Z2-covariant causal per-step microstructure signals from canonicalized (B, T, 40)."""
        ap = x_can[:, :, 0::4]  # (B, T, 10)
        av = x_can[:, :, 1::4]
        bp = x_can[:, :, 2::4]
        bv = x_can[:, :, 3::4]
        eps = 1e-4

        mid = 0.5 * (ap[:, :, 0] + bp[:, :, 0])
        spr1 = ap[:, :, 0] - bp[:, :, 0]
        spr3 = ap[:, :, 2] - bp[:, :, 2]
        spr5 = ap[:, :, 4] - bp[:, :, 4]

        # Order Book Imbalances (odd under Z2!)
        obi1 = (bv[:, :, 0] - av[:, :, 0]) / (bv[:, :, 0].abs() + av[:, :, 0].abs() + eps)
        obi3 = (bv[:, :, :3].sum(-1) - av[:, :, :3].sum(-1)) / (bv[:, :, :3].abs().sum(-1) + av[:, :, :3].abs().sum(-1) + eps)
        obi5 = (bv[:, :, :5].sum(-1) - av[:, :, :5].sum(-1)) / (bv[:, :, :5].abs().sum(-1) + av[:, :, :5].abs().sum(-1) + eps)
        obi10 = (bv.sum(-1) - av.sum(-1)) / (bv.abs().sum(-1) + av.abs().sum(-1) + eps)

        # Total depth (even under Z2!)
        tot_v1 = bv[:, :, 0] + av[:, :, 0]
        tot_v5 = bv[:, :, :5].sum(-1) + av[:, :, :5].sum(-1)

        # Price-book asymmetry & microprice residual (odd under Z2!)
        asym3 = (ap[:, :, 2] + bp[:, :, 2]) - 2.0 * mid
        asym5 = (ap[:, :, 4] + bp[:, :, 4]) - 2.0 * mid
        mp1_res = (ap[:, :, 0] * bv[:, :, 0].abs() + bp[:, :, 0] * av[:, :, 0].abs()) / (bv[:, :, 0].abs() + av[:, :, 0].abs() + eps) - mid

        # Causal 1-step & 5-step mid returns, OBI shocks, spread changes & exact Z2-odd OFI
        dmid1 = torch.zeros_like(mid)
        dmid1[:, 1:] = mid[:, 1:] - mid[:, :-1]
        dmid5 = torch.zeros_like(mid)
        dmid5[:, 5:] = mid[:, 5:] - mid[:, :-5]
        dmid20 = torch.zeros_like(mid)
        dmid20[:, 20:] = mid[:, 20:] - mid[:, :-20]
        dobi1 = torch.zeros_like(obi1)
        dobi1[:, 1:] = obi1[:, 1:] - obi1[:, :-1]
        dspr1 = torch.zeros_like(spr1)
        dspr1[:, 1:] = spr1[:, 1:] - spr1[:, :-1]

        # Cont-Kukanov-Stoikov L1 OFI (strictly Z2-odd!)
        ofi1 = torch.zeros_like(mid)
        d_bp = bp[:, 1:, 0] - bp[:, :-1, 0]
        d_ap = ap[:, 1:, 0] - ap[:, :-1, 0]
        e_b = torch.where(d_bp > 1e-6, bv[:, 1:, 0], torch.where(d_bp < -1e-6, -bv[:, :-1, 0], bv[:, 1:, 0] - bv[:, :-1, 0]))
        e_a = torch.where(d_ap < -1e-6, av[:, 1:, 0], torch.where(d_ap > 1e-6, -av[:, :-1, 0], av[:, 1:, 0] - av[:, :-1, 0]))
        ofi1[:, 1:] = (e_b - e_a).clamp(-10.0, 10.0)

        # Strictly causal multi-scale moving-average residuals: mid[t] - MA_L(mid[t-L+1..t]) (strictly Z2-odd!)
        cs = torch.cumsum(mid, dim=1)
        B, T = mid.shape
        t_idx = torch.arange(1, T + 1, device=mid.device, dtype=mid.dtype).unsqueeze(0)
        ma_res_list = []
        for L in (10, 20, 50, 100):
            if L < T:
                prev = F.pad(cs[:, :-L], (L, 0), value=0.0)
                cnt = t_idx.clamp(max=float(L))
                ma = (cs - prev) / cnt
            else:
                ma = cs / t_idx
            ma_res_list.append(mid - ma)
        # Causal rolling volatility |dmid1| (strictly Z2-even!)
        cs_v = torch.cumsum(dmid1.abs(), dim=1)
        vol20 = (cs_v - F.pad(cs_v[:, :-20], (20, 0), value=0.0)) / t_idx.clamp(max=20.0)

        p_scale = 50.0
        return torch.stack(
            [
                (mid * p_scale).clamp(-20.0, 20.0),
                (spr1 * p_scale).clamp(-20.0, 20.0),
                (spr3 * p_scale).clamp(-20.0, 20.0),
                (spr5 * p_scale).clamp(-20.0, 20.0),
                obi1, obi3, obi5, obi10,
                tot_v1.clamp(-20.0, 20.0),
                tot_v5.clamp(-20.0, 20.0),
                (asym3 * p_scale).clamp(-20.0, 20.0),
                (asym5 * p_scale).clamp(-20.0, 20.0),
                (mp1_res * p_scale).clamp(-20.0, 20.0),
                (dmid1 * p_scale).clamp(-20.0, 20.0),
                (dmid5 * p_scale).clamp(-20.0, 20.0),
                (dmid20 * p_scale).clamp(-20.0, 20.0),
                dobi1.clamp(-5.0, 5.0),
                (dspr1 * p_scale).clamp(-20.0, 20.0),
                ofi1,
                (vol20 * p_scale).clamp(0.0, 20.0),
                (ma_res_list[0] * p_scale).clamp(-20.0, 20.0),
                (ma_res_list[1] * p_scale).clamp(-20.0, 20.0),
                (ma_res_list[2] * p_scale).clamp(-20.0, 20.0),
                (ma_res_list[3] * p_scale).clamp(-20.0, 20.0),
            ],
            dim=-1,
        )

    def forward(self, x_can: torch.Tensor) -> torch.Tensor:
        hs = self.sp3(self.sp2(self.sp1(x_can.unsqueeze(1)))).squeeze(-1).transpose(1, 2)  # (B, T, 64)
        hm = self.micro_proj(self._micro_features(x_can))  # (B, T, 64)
        h = self.fuse(torch.cat([hs, hm], dim=-1))  # (B, T, D)
        for blk in self.tcn:
            h = blk(h)
        h_gru, _ = self.bigru(h)
        h = self.norm_out(h + h_gru)

        aw = torch.softmax(self.attn_w(h), dim=1)
        h_att = (h * aw).sum(dim=1)
        h_last = h[:, -1, :]
        h_rec = h[:, -10:, :].mean(dim=1)
        h_diff = h[:, -1, :] - h[:, -11, :]
        return self.out_proj(torch.cat([h_last, h_att, h_rec, h_diff], dim=-1))


class BWLOBPrismNet(nn.Module):
    """BW-LOB-PRISM: Exact Z2-Equivariant Multi-Horizon LOB World-Model.

    When use_z2_irrep=True:
      Processes both x_can and Z2(x_can) in a single batched Siamese pass -> exact irreps (h_even, h_odd).
      For each of the 5 horizons (k = 10, 20, 30, 50, 100):
        z_stat = head_stat(h_even)                                           [Z2-invariant]
        z_sym  = head_sym(h_even)                                            [Z2-invariant]
        z_dir  = 0.5*(head_dir([h_odd, h_even]) - head_dir([-h_odd, h_even])) [Z2-antisymmetric]
        logits = [z_sym - z_dir, z_stat, z_sym + z_dir]  -> Down(0), Stat(1), Up(2)
      Training-Only Auxiliary World-Model predicts future t+10 (dmid, |dmid|, dspr, dobi1)
      with exact parity alignment (odd heads for dmid/dobi1, even heads for |dmid|/dspr)!
    """
    def __init__(self, d_model: int = 128, n_horizons: int = 5, dropout: float = 0.15, use_z2_irrep: bool = True):
        super().__init__()
        self.use_z2_irrep = use_z2_irrep
        self.n_horizons = n_horizons
        self.backbone = PRISMLOBBackbone(d_model=d_model, dropout=dropout)
        self.register_buffer("z2_swap", torch.tensor(Z2_SWAP_LIST, dtype=torch.long))
        df = d_model * 2

        if use_z2_irrep:
            self.head_even = nn.Sequential(
                nn.Linear(df, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(128, n_horizons * 2),  # (z_stat, z_sym) per horizon
            )
            self.head_dir = nn.Sequential(
                nn.Linear(df * 2, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(128, n_horizons),  # z_dir per horizon (antisymmetrized in forward!)
            )
            # World-model auxiliary heads (training-only!)
            self.wm_even = nn.Linear(df, 2)  # future |dmid|, dspr
            self.wm_odd = nn.Linear(df * 2, 2)  # future dmid, dobi1 (antisymmetrized!)
        else:
            # Ablation arm: unconstrained standard multi-horizon MLP head (no Z2 irrep, no world-model loss)
            self.head_plain = nn.Sequential(
                nn.Linear(df, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(128, n_horizons * 3),
            )

    def forward(self, x_raw: torch.Tensor) -> dict[str, torch.Tensor]:
        x_can = canonicalize_window_torch(x_raw)
        if self.use_z2_irrep:
            x_z2 = apply_z2_lob_torch(x_can, self.z2_swap)
            h_both = self.backbone(torch.cat([x_can, x_z2], dim=0))
            h1, h2 = h_both.chunk(2, dim=0)
            h_even = 0.5 * (h1 + h2)
            h_odd = 0.5 * (h1 - h2)

            ev = self.head_even(h_even).view(-1, self.n_horizons, 2)
            z_stat = ev[:, :, 0]
            z_sym = ev[:, :, 1]
            z_dir = 0.5 * (
                self.head_dir(torch.cat([h_odd, h_even], dim=-1))
                - self.head_dir(torch.cat([-h_odd, h_even], dim=-1))
            )
            # Class order: 0=Down, 1=Stat, 2=Up
            logits = torch.stack([z_sym - z_dir, z_stat, z_sym + z_dir], dim=-1)  # (B, H, 3)

            wm_ev = self.wm_even(h_even)  # (B, 2): |dmid|, dspr
            wm_od = 0.5 * (
                self.wm_odd(torch.cat([h_odd, h_even], dim=-1))
                - self.wm_odd(torch.cat([-h_odd, h_even], dim=-1))
            )  # (B, 2): dmid, dobi1
            return {"logits": logits, "wm_even": wm_ev, "wm_odd": wm_od}
        else:
            h = self.backbone(x_can)
            logits = self.head_plain(h).view(-1, self.n_horizons, 3)
            return {"logits": logits}
