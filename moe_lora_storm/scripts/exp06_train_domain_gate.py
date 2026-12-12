"""
EXP 06 (Step 1) - CHiME-3 Controlled DomainGate (2-Way, 1,537 params) & 3-Way DomainRouter (2,563 params).

Extracts frozen B1 bottleneck features h_14 -> pool(mean+std) (512-dim) once over whole utterances
using exact inference preprocessing, strictly verifying speaker disjointness across tr/cv/tt:

  1) Primary 2-Way DomainGate (1,537 params):
       Trained on CHiME-3 noise-matched domains:
         y=0: Libri-CHiME3 tr (1,234 utts, 30 spks, CHiME-3 noise)
         y=1: PVQD-CHiME  tr (1,234 utts, 207 spks, CHiME-3 noise)
       Early stopped on balanced cv BCE (Libri cv 10 spks vs PVQD cv 45 spks).
       Evaluated bidirectionally on ALL THREE unseen test sets:
         - Libri-CHiME3 tt (500 utts, 40 unseen spks): specificity (gamma<0.05), tau in {0.3,0.5,0.7}
         - VBD-tt          (824 utts, unseen VCTK + unseen DEMAND noise): zero-shot specificity
         - PVQD-tt         (264 utts, 44 unseen spks): sensitivity (gamma>0.95), tau, 6 CAPE-V sub_conditions

  2) 3-Way DomainRouter (2,563 params) for unified modular parallel adapters:
       class 0: Libri-CHiME3 (null adapter -> frozen B1, safe default fallback)
       class 1: VBD          (VBD-MoE adapter)
       class 2: PVQD         (EXP03 all_resblocks pathology adapter)

Usage:
    python scripts/exp06_train_domain_gate.py \
        --out_dir checkpoints/exp06_domain_gate_chime3
"""

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import torchaudio

from sgmse.model import DiscriminativeModel
from sgmse.s3_gated import DomainGate, extract_domain_gate_payload
from sgmse.util.other import pad_spec
from train_exp05_s3_gated import (
    compute_auroc,
    load_manifest_rows,
    safe_pearson,
    snr_bucket_pvqd,
    stratified_sample_rows,
)

torch.autograd.set_detect_anomaly(False)

SR = 16000
TAUS = (0.3, 0.5, 0.7)


class _StopAfterBottleneck(Exception):
    pass


class DomainRouter3Way(nn.Module):
    """Lightweight 3-way domain router on pooled h_14 (512 -> LN -> Linear(512, 3)): 2,563 params."""

    def __init__(self, in_channels: int = 256, num_classes: int = 3, eps: float = 1e-6):
        super().__init__()
        self.in_channels = int(in_channels)
        self.in_dim = 2 * self.in_channels
        self.num_classes = int(num_classes)
        self.eps = float(eps)
        self.norm = nn.LayerNorm(self.in_dim, elementwise_affine=True)
        self.fc = nn.Linear(self.in_dim, self.num_classes, bias=True)
        nn.init.normal_(self.fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def pool(self, h: torch.Tensor) -> torch.Tensor:
        mean = h.mean(dim=(2, 3))
        var = h.var(dim=(2, 3), unbiased=False)
        std = torch.sqrt(var + self.eps)
        return torch.cat([mean, std], dim=-1)

    def forward_from_pooled(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.fc(self.norm(feat))
        probs = torch.softmax(logits, dim=-1)
        return probs, logits

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_from_pooled(self.pool(h))


def parse_sub_condition(filename: str) -> str:
    """Extract CAPE-V sentence sub-condition for PVQD (away/blue/eggs/hit/lemon/peak)."""
    fn = filename.lower()
    for word in ("away", "blue", "eggs", "hit", "lemon", "peak"):
        if f"_{word}_" in fn:
            return word
    m = re.search(r"_(e?nss[^_]*)_", fn)
    if m:
        return m.group(1)
    return "other"


def assert_speaker_disjoint(name: str, tr_rows: List[Dict], cv_rows: List[Dict], tt_rows: List[Dict]):
    s_tr = {r["speaker_id"] for r in tr_rows}
    s_cv = {r["speaker_id"] for r in cv_rows}
    s_tt = {r["speaker_id"] for r in tt_rows}
    assert not (s_tr & s_cv), f"{name}: tr/cv speaker overlap!"
    assert not (s_tr & s_tt), f"{name}: tr/tt speaker overlap!"
    assert not (s_cv & s_tt), f"{name}: cv/tt speaker overlap!"
    print(f"[speakers] {name:12s}: tr={len(s_tr):3d}, cv={len(s_cv):3d}, tt={len(s_tt):3d} (0 overlap)")


@torch.no_grad()
def extract_b1_h14_features(
    model: DiscriminativeModel,
    rows: List[Dict],
    device: torch.device,
    desc: str,
) -> Tuple[torch.Tensor, List[Dict]]:
    pool_helper = DomainGate(in_channels=256).to(device)
    captured: Dict[str, torch.Tensor] = {}

    def _hook(_mod, _inp, output):
        captured["feat"] = pool_helper.pool(output).squeeze(0).float().cpu()
        raise _StopAfterBottleneck()

    handle = model.dnn.all_modules[14].register_forward_hook(_hook)
    feats: List[torch.Tensor] = []
    meta: List[Dict] = []
    t0 = time.time()
    try:
        for i, r in enumerate(rows, 1):
            noisy_p = Path(r["noisy_path"])
            if not noisy_p.is_file():
                raise SystemExit(f"Missing noisy audio: {noisy_p}")
            y, sr = torchaudio.load(str(noisy_p))
            assert sr == SR, f"{noisy_p.name}: sr={sr} != {SR}"
            if y.size(0) > 1:
                y = y.mean(0, keepdim=True)
            y = y.float()
            dur_s = y.size(1) / float(SR)

            norm_factor = max(float(y.abs().max().item()), 1e-8)
            Y = torch.unsqueeze(
                model._forward_transform(model._stft((y / norm_factor).to(device))), 0
            )
            Y = pad_spec(Y)
            captured.clear()
            try:
                model(Y)
            except _StopAfterBottleneck:
                pass
            feats.append(captured["feat"])
            meta.append(
                {
                    "filename": r["filename"],
                    "speaker_id": r["speaker_id"],
                    "noise_type": r["noise_type"],
                    "snr_db": float(r["snr_db"]),
                    "duration_s": dur_s,
                    "sub_condition": parse_sub_condition(r["filename"]) if "pvqd" in desc else r["noise_type"],
                }
            )
            if i % 500 == 0 or i == len(rows):
                print(f"[extract {desc:10s}] {i:4d}/{len(rows)} ({time.time() - t0:.1f}s)")
    finally:
        handle.remove()

    return torch.stack(feats, dim=0), meta


def summarize_2way_split(
    gammas: np.ndarray,
    logits: np.ndarray,
    meta: List[Dict],
    is_positive: bool,
) -> Dict:
    durs = np.array([m["duration_s"] for m in meta], dtype=np.float64)
    snrs = np.array([m["snr_db"] for m in meta], dtype=np.float64)

    unique_snrs = sorted(set(round(s, 2) for s in snrs))
    by_snr = defaultdict(list)
    if len(unique_snrs) <= 8:
        for s, g in zip(snrs, gammas):
            by_snr[f"{s:.1f} dB"].append(float(g))
        snr_keys = sorted(by_snr.keys(), key=lambda x: float(x.split()[0]))
    else:
        for s, g in zip(snrs, gammas):
            by_snr[snr_bucket_pvqd(s)].append(float(g))
        snr_keys = [k for k in ("<0 dB", "0-5 dB", "5-10 dB", ">=10 dB") if k in by_snr]

    by_noise = defaultdict(list)
    by_sub = defaultdict(list)
    for m, g in zip(meta, gammas):
        by_noise[m["noise_type"]].append(float(g))
        by_sub[m["sub_condition"]].append(float(g))

    tau_stats = {}
    for tau in TAUS:
        if is_positive:
            ok = float((gammas >= tau).mean())
            mis = int((gammas < tau).sum())
        else:
            ok = float((gammas < tau).mean())
            mis = int((gammas >= tau).sum())
        tau_stats[f"tau_{tau:.1f}"] = {"acc": round(ok, 4), "misrouted_n": mis}

    out = {
        "n": int(len(gammas)),
        "is_positive": bool(is_positive),
        "gamma_mean": round(float(gammas.mean()), 4),
        "gamma_std": round(float(gammas.std()), 4),
        "gamma_min": round(float(gammas.min()), 4),
        "gamma_p05": round(float(np.percentile(gammas, 5)), 4),
        "gamma_p50": round(float(np.percentile(gammas, 50)), 4),
        "gamma_p95": round(float(np.percentile(gammas, 95)), 4),
        "gamma_max": round(float(gammas.max()), 4),
        "frac_lt_005": round(float((gammas < 0.05).mean()), 4),
        "frac_gt_095": round(float((gammas > 0.95).mean()), 4),
        "tau_sweep": tau_stats,
        "corr_duration": round(safe_pearson(gammas, durs), 4),
        "corr_snr": round(safe_pearson(gammas, snrs), 4),
        "mean_gamma_by_snr": {k: round(float(np.mean(by_snr[k])), 4) for k in snr_keys},
        "mean_gamma_by_noise": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_noise.items())},
        "by_sub_condition": {
            k: {
                "n": len(v),
                "mean_gamma": round(float(np.mean(v)), 4),
                "frac_ge_05": round(float(np.mean(np.asarray(v) >= 0.5)), 4),
                "frac_gt_095": round(float(np.mean(np.asarray(v) > 0.95)), 4),
            }
            for k, v in sorted(by_sub.items())
        },
    }
    return out


def save_2way_csv(path: Path, gammas: np.ndarray, logits: np.ndarray, meta: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for m, g, lg in zip(meta, gammas, logits):
        rows.append(
            {
                "filename": m["filename"],
                "speaker_id": m["speaker_id"],
                "noise_type": m["noise_type"],
                "sub_condition": m["sub_condition"],
                "snr_db": f"{m['snr_db']:.1f}",
                "duration_s": f"{m['duration_s']:.3f}",
                "gamma": f"{float(g):.6f}",
                "logit": f"{float(lg):.5f}",
            }
        )
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def train_2way_gate(
    feats: Dict[str, torch.Tensor],
    metas: Dict[str, List[Dict]],
    out_dir: Path,
    device: torch.device,
    args,
) -> Tuple[DomainGate, Dict]:
    torch.manual_seed(args.seed)
    gate = DomainGate(in_channels=256).to(device)
    assert sum(p.numel() for p in gate.parameters()) == 1537

    x_tr = torch.cat([feats["libri_tr"], feats["pvqd_tr"]], dim=0).to(device)
    y_tr = torch.cat(
        [
            torch.zeros(len(feats["libri_tr"]), 1),
            torch.ones(len(feats["pvqd_tr"]), 1),
        ],
        dim=0,
    ).to(device)
    x_l_cv = feats["libri_cv"].to(device)
    y_l_cv = torch.zeros(len(x_l_cv), 1, device=device)
    x_p_cv = feats["pvqd_cv"].to(device)
    y_p_cv = torch.ones(len(x_p_cv), 1, device=device)

    opt = torch.optim.AdamW(gate.parameters(), lr=args.gate_lr, weight_decay=args.gate_wd)
    crit = nn.BCEWithLogitsLoss()
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    best_bce = float("inf")
    best_ep = -1
    best_sd = None
    no_imp = 0
    n_tr = x_tr.size(0)
    bs = min(args.gate_batch_size, n_tr)

    for ep in range(args.gate_epochs):
        gate.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            _, lg = gate.forward_from_pooled(x_tr[idx])
            loss = crit(lg, y_tr[idx])
            loss.backward()
            opt.step()

        gate.eval()
        with torch.no_grad():
            gl, ll = gate.forward_from_pooled(x_l_cv)
            gp, lp = gate.forward_from_pooled(x_p_cv)
            bce_l = float(crit(ll, y_l_cv).item())
            bce_p = float(crit(lp, y_p_cv).item())
            bal_bce = 0.5 * (bce_l + bce_p)
        if bal_bce < best_bce - 1e-6:
            best_bce = bal_bce
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= args.gate_patience:
            break

    gate.load_state_dict(best_sd, strict=True)
    gate.eval()

    def _eval(key: str):
        with torch.no_grad():
            g, lg = gate.forward_from_pooled(feats[key].to(device))
            return g.squeeze(-1).cpu().numpy(), lg.squeeze(-1).cpu().numpy()

    g_l_cv, l_l_cv = _eval("libri_cv")
    g_p_cv, l_p_cv = _eval("pvqd_cv")
    g_l_tt, l_l_tt = _eval("libri_tt")
    g_v_tt, l_v_tt = _eval("vbd_tt")
    g_p_tt, l_p_tt = _eval("pvqd_tt")

    save_2way_csv(out_dir / "gamma_2way_libri_tt.csv", g_l_tt, l_l_tt, metas["libri_tt"])
    save_2way_csv(out_dir / "gamma_2way_vbd_tt.csv", g_v_tt, l_v_tt, metas["vbd_tt"])
    save_2way_csv(out_dir / "gamma_2way_pvqd_tt.csv", g_p_tt, l_p_tt, metas["pvqd_tt"])

    metrics = {
        "best_epoch": int(best_ep),
        "cv_balanced_bce": round(best_bce, 6),
        "cv_auroc_libri_vs_pvqd": round(
            compute_auroc(np.concatenate([np.zeros(len(g_l_cv)), np.ones(len(g_p_cv))]), np.concatenate([g_l_cv, g_p_cv])), 6
        ),
        "tt_auroc_libri_vs_pvqd": round(
            compute_auroc(np.concatenate([np.zeros(len(g_l_tt)), np.ones(len(g_p_tt))]), np.concatenate([g_l_tt, g_p_tt])), 6
        ),
        "tt_auroc_vbd_vs_pvqd": round(
            compute_auroc(np.concatenate([np.zeros(len(g_v_tt)), np.ones(len(g_p_tt))]), np.concatenate([g_v_tt, g_p_tt])), 6
        ),
        "libri_tt": summarize_2way_split(g_l_tt, l_l_tt, metas["libri_tt"], is_positive=False),
        "vbd_tt": summarize_2way_split(g_v_tt, l_v_tt, metas["vbd_tt"], is_positive=False),
        "pvqd_tt": summarize_2way_split(g_p_tt, l_p_tt, metas["pvqd_tt"], is_positive=True),
    }

    payload = extract_domain_gate_payload(gate, metrics=metrics)
    torch.save(payload, str(out_dir / "domain_gate_2way.pt"))

    print("\n================ 2-Way DomainGate (CHiME-3 Controlled, 1,537 params) ================")
    print(
        f"  AUROC: CV(Libri/PVQD)={metrics['cv_auroc_libri_vs_pvqd']:.4f} | "
        f"TT(Libri/PVQD)={metrics['tt_auroc_libri_vs_pvqd']:.4f} | "
        f"TT(VBD/PVQD)={metrics['tt_auroc_vbd_vs_pvqd']:.4f}"
    )
    for k, lbl in (("libri_tt", "Libri-CHiME3 tt"), ("vbd_tt", "VBD-tt (OOD)   "), ("pvqd_tt", "PVQD-tt (Path) ")):
        d = metrics[k]
        print(
            f"  {lbl} (n={d['n']:3d}): mean={d['gamma_mean']:.4f} p50={d['gamma_p50']:.4f} | "
            f"γ<0.05={d['frac_lt_005']:.4f}  γ>0.95={d['frac_gt_095']:.4f} | "
            f"τ0.3/0.5/0.7 acc={d['tau_sweep']['tau_0.3']['acc']:.4f}/"
            f"{d['tau_sweep']['tau_0.5']['acc']:.4f}/{d['tau_sweep']['tau_0.7']['acc']:.4f} | "
            f"corr(dur)={d['corr_duration']:+.3f} corr(snr)={d['corr_snr']:+.3f}"
        )
    print("  PVQD-tt by CAPE-V sub_condition:")
    for sc, v in metrics["pvqd_tt"]["by_sub_condition"].items():
        print(f"    {sc:8s} (n={v['n']:2d}): mean_gamma={v['mean_gamma']:.4f}  >=0.5={v['frac_ge_05']:.4f}  >0.95={v['frac_gt_095']:.4f}")
    return gate, metrics


def train_2way_multi_healthy_gate(
    feats: Dict[str, torch.Tensor],
    metas: Dict[str, List[Dict]],
    out_dir: Path,
    device: torch.device,
    args,
) -> Tuple[DomainGate, Dict]:
    """Train 1,537-param 2-Way DomainGate on multi-healthy (Libri + VBD) vs PVQD."""
    torch.manual_seed(args.seed)
    gate = DomainGate(in_channels=256).to(device)
    assert sum(p.numel() for p in gate.parameters()) == 1537

    # Balance total healthy weight equal to PVQD by sampling half from Libri and half from VBD
    n_pvqd = len(feats["pvqd_tr"])
    n_half = n_pvqd // 2
    g_cpu = torch.Generator().manual_seed(args.seed)
    idx_l = torch.randperm(len(feats["libri_tr"]), generator=g_cpu)[:n_half]
    idx_v = torch.randperm(len(feats["vbd_tr"]), generator=g_cpu)[: n_pvqd - n_half]

    x_tr = torch.cat([feats["libri_tr"][idx_l], feats["vbd_tr"][idx_v], feats["pvqd_tr"]], dim=0).to(device)
    y_tr = torch.cat(
        [
            torch.zeros(len(idx_l) + len(idx_v), 1),
            torch.ones(n_pvqd, 1),
        ],
        dim=0,
    ).to(device)

    x_l_cv = feats["libri_cv"].to(device)
    y_l_cv = torch.zeros(len(x_l_cv), 1, device=device)
    x_v_cv = feats["vbd_cv"].to(device)
    y_v_cv = torch.zeros(len(x_v_cv), 1, device=device)
    x_p_cv = feats["pvqd_cv"].to(device)
    y_p_cv = torch.ones(len(x_p_cv), 1, device=device)

    opt = torch.optim.AdamW(gate.parameters(), lr=args.gate_lr, weight_decay=args.gate_wd)
    crit = nn.BCEWithLogitsLoss()
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    best_bce = float("inf")
    best_ep = -1
    best_sd = None
    no_imp = 0
    n_tr = x_tr.size(0)
    bs = min(args.gate_batch_size, n_tr)

    for ep in range(args.gate_epochs):
        gate.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            _, lg = gate.forward_from_pooled(x_tr[idx])
            loss = crit(lg, y_tr[idx])
            loss.backward()
            opt.step()

        gate.eval()
        with torch.no_grad():
            _, lg_l = gate.forward_from_pooled(x_l_cv)
            _, lg_v = gate.forward_from_pooled(x_v_cv)
            _, lg_p = gate.forward_from_pooled(x_p_cv)
            cv_bce = float(0.25 * crit(lg_l, y_l_cv) + 0.25 * crit(lg_v, y_v_cv) + 0.50 * crit(lg_p, y_p_cv))

        if cv_bce < best_bce - 1e-6:
            best_bce = cv_bce
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= args.gate_patience:
                break

    gate.load_state_dict(best_sd)
    gate.eval()

    def _eval(key: str):
        with torch.no_grad():
            g, lg = gate.forward_from_pooled(feats[key].to(device))
            return g.squeeze(-1).cpu().numpy(), lg.squeeze(-1).cpu().numpy()

    g_l_tt, l_l_tt = _eval("libri_tt")
    g_v_tt, l_v_tt = _eval("vbd_tt")
    g_p_tt, l_p_tt = _eval("pvqd_tt")

    save_2way_csv(out_dir / "gamma_2way_multi_healthy_libri_tt.csv", g_l_tt, l_l_tt, metas["libri_tt"])
    save_2way_csv(out_dir / "gamma_2way_multi_healthy_vbd_tt.csv", g_v_tt, l_v_tt, metas["vbd_tt"])
    save_2way_csv(out_dir / "gamma_2way_multi_healthy_pvqd_tt.csv", g_p_tt, l_p_tt, metas["pvqd_tt"])

    metrics = {
        "best_epoch": int(best_ep),
        "cv_balanced_bce": round(best_bce, 6),
        "tt_auroc_libri_vs_pvqd": round(
            compute_auroc(np.concatenate([np.zeros(len(g_l_tt)), np.ones(len(g_p_tt))]), np.concatenate([g_l_tt, g_p_tt])), 6
        ),
        "tt_auroc_vbd_vs_pvqd": round(
            compute_auroc(np.concatenate([np.zeros(len(g_v_tt)), np.ones(len(g_p_tt))]), np.concatenate([g_v_tt, g_p_tt])), 6
        ),
        "libri_tt": summarize_2way_split(g_l_tt, l_l_tt, metas["libri_tt"], is_positive=False),
        "vbd_tt": summarize_2way_split(g_v_tt, l_v_tt, metas["vbd_tt"], is_positive=False),
        "pvqd_tt": summarize_2way_split(g_p_tt, l_p_tt, metas["pvqd_tt"], is_positive=True),
    }

    payload = extract_domain_gate_payload(gate, metrics=metrics)
    torch.save(payload, str(out_dir / "domain_gate_2way_multi_healthy.pt"))
    (out_dir / "multi_healthy_2way_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n================ 2-Way Multi-Healthy DomainGate ((Libri+VBD) vs PVQD, 1,537 params) ================")
    for k, lbl in (("libri_tt", "Libri-CHiME3 tt"), ("vbd_tt", "VBD-tt         "), ("pvqd_tt", "PVQD-tt        ")):
        d = metrics[k]
        print(
            f"  {lbl} (n={d['n']:3d}): mean={d['gamma_mean']:.4f} | "
            f"γ<0.05={d['frac_lt_005']:.4f}  γ>0.95={d['frac_gt_095']:.4f} | "
            f"τ0.5 acc={d['tau_sweep']['tau_0.5']['acc']:.4f}"
        )
    return gate, metrics


def train_3way_router(
    feats: Dict[str, torch.Tensor],
    metas: Dict[str, List[Dict]],
    out_dir: Path,
    device: torch.device,
    args,
) -> Tuple[DomainRouter3Way, Dict]:
    torch.manual_seed(args.seed)
    router = DomainRouter3Way(in_channels=256, num_classes=3).to(device)
    assert sum(p.numel() for p in router.parameters()) == 2563

    # Class 0: Libri-CHiME3 (B1 null), Class 1: VBD (VBD-MoE), Class 2: PVQD (EXP03-all)
    x_tr = torch.cat([feats["libri_tr"], feats["vbd_tr"], feats["pvqd_tr"]], dim=0).to(device)
    y_tr = torch.cat(
        [
            torch.zeros(len(feats["libri_tr"]), dtype=torch.long),
            torch.ones(len(feats["vbd_tr"]), dtype=torch.long),
            torch.full((len(feats["pvqd_tr"]),), 2, dtype=torch.long),
        ],
        dim=0,
    ).to(device)

    cv_sets = [
        (0, feats["libri_cv"].to(device)),
        (1, feats["vbd_cv"].to(device)),
        (2, feats["pvqd_cv"].to(device)),
    ]

    opt = torch.optim.AdamW(router.parameters(), lr=args.gate_lr, weight_decay=args.gate_wd)
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    best_ce = float("inf")
    best_ep = -1
    best_sd = None
    no_imp = 0
    n_tr = x_tr.size(0)
    bs = min(args.gate_batch_size, n_tr)

    for ep in range(args.gate_epochs):
        router.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            _, lg = router.forward_from_pooled(x_tr[idx])
            loss = crit(lg, y_tr[idx])
            loss.backward()
            opt.step()

        router.eval()
        with torch.no_grad():
            ce_sum = 0.0
            for cls_id, xc in cv_sets:
                _, lg = router.forward_from_pooled(xc)
                yc = torch.full((len(xc),), cls_id, dtype=torch.long, device=device)
                ce_sum += float(crit(lg, yc).item())
            bal_ce = ce_sum / 3.0
        if bal_ce < best_ce - 1e-6:
            best_ce = bal_ce
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= args.gate_patience:
            break

    router.load_state_dict(best_sd, strict=True)
    router.eval()

    tt_specs = [
        ("libri_tt", 0),
        ("vbd_tt", 1),
        ("pvqd_tt", 2),
    ]
    conf_mat = {}
    for key, true_cls in tt_specs:
        with torch.no_grad():
            probs, logits = router.forward_from_pooled(feats[key].to(device))
            probs_np = probs.cpu().numpy()
            preds = np.argmax(probs_np, axis=1)
        counts = [int((preds == c).sum()) for c in range(3)]
        rates = [round(c / len(preds), 4) for c in counts]
        conf_mat[key] = {
            "true_class": true_cls,
            "n": len(preds),
            "pred_counts": counts,
            "pred_rates": rates,
            "acc": rates[true_cls],
            "mean_probs": [round(float(x), 4) for x in probs_np.mean(axis=0)],
        }
        # Save per-utterance CSV
        csv_p = out_dir / f"router_3way_{key}.csv"
        rows = []
        for m, pr, pd in zip(metas[key], probs_np, preds):
            rows.append(
                {
                    "filename": m["filename"],
                    "speaker_id": m["speaker_id"],
                    "noise_type": m["noise_type"],
                    "snr_db": f"{m['snr_db']:.1f}",
                    "duration_s": f"{m['duration_s']:.3f}",
                    "true_class": true_cls,
                    "pred_class": int(pd),
                    "p0_b1": f"{float(pr[0]):.6f}",
                    "p1_vbd_moe": f"{float(pr[1]):.6f}",
                    "p2_path": f"{float(pr[2]):.6f}",
                }
            )
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    metrics = {
        "best_epoch": int(best_ep),
        "cv_balanced_ce": round(best_ce, 6),
        "class_map": {"0": "B1_null_CHiME3", "1": "VBD_MoE_DEMAND", "2": "EXP03_all_PVQD"},
        "tt_confusion": conf_mat,
    }
    payload = {
        "in_channels": router.in_channels,
        "num_classes": router.num_classes,
        "eps": router.eps,
        "state_dict": {k: v.detach().cpu().clone() for k, v in router.state_dict().items()},
        "metrics": metrics,
    }
    torch.save(payload, str(out_dir / "domain_router_3way.pt"))

    print("\n================ 3-Way DomainRouter (2,563 params: B1 / VBD-MoE / Path) ================")
    for key, _ in tt_specs:
        c = conf_mat[key]
        print(f"  {key:10s} (n={c['n']:3d}): acc={c['acc']:.4f}  pred_counts={c['pred_counts']}  mean_probs={c['mean_probs']}")
    return router, metrics


def main():
    ap = argparse.ArgumentParser(description="EXP06 Step 1: Train CHiME-3 controlled DomainGate & 3-Way Router")
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt")
    ap.add_argument("--libri_manifest", default="datasets/libri_chime3_manifest.csv")
    ap.add_argument("--vbd_manifest", default="datasets/vbd_manifest.csv")
    ap.add_argument("--pvqd_manifest", default="datasets/pvqd_manifest.csv")
    ap.add_argument("--out_dir", default="checkpoints/exp06_domain_gate_chime3")
    ap.add_argument("--gate_lr", type=float, default=1e-2)
    ap.add_argument("--gate_wd", type=float, default=1e-2)
    ap.add_argument("--gate_batch_size", type=int, default=128)
    ap.add_argument("--gate_epochs", type=int, default=200)
    ap.add_argument("--gate_patience", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--train_multi_healthy",
        action="store_true",
        help="Also train 2-Way Multi-Healthy DomainGate ((Libri+VBD) vs PVQD).",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "No GPU visible - check --gres=gpu:1"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all manifests and strictly verify speaker disjointness
    libri_tr = load_manifest_rows(args.libri_manifest, "tr")
    libri_cv = load_manifest_rows(args.libri_manifest, "cv")
    libri_tt = load_manifest_rows(args.libri_manifest, "tt")
    assert_speaker_disjoint("Libri-CHiME3", libri_tr, libri_cv, libri_tt)

    pvqd_tr = load_manifest_rows(args.pvqd_manifest, "tr")
    pvqd_cv = load_manifest_rows(args.pvqd_manifest, "cv")
    pvqd_tt = load_manifest_rows(args.pvqd_manifest, "tt")
    assert_speaker_disjoint("PVQD-CHiME", pvqd_tr, pvqd_cv, pvqd_tt)

    vbd_tr_all = load_manifest_rows(args.vbd_manifest, "tr")
    vbd_cv = load_manifest_rows(args.vbd_manifest, "cv")
    vbd_tt = load_manifest_rows(args.vbd_manifest, "tt")
    assert_speaker_disjoint("VBD", vbd_tr_all, vbd_cv, vbd_tt)
    vbd_tr = stratified_sample_rows(vbd_tr_all, len(pvqd_tr), seed=args.seed)

    # Load frozen B1 with EMA weights materialized
    model = DiscriminativeModel.load_from_checkpoint(
        args.ckpt,
        map_location="cpu",
        base_dir=".",
        batch_size=1,
        num_workers=0,
        num_eval_files=0,
        lr=1e-4,
        strict=True,
    )
    if not model._error_loading_ema:
        with torch.no_grad():
            model.ema.copy_to(list(model.parameters()))
    model.ema.collected_params = None
    model._error_loading_ema = True
    model = model.to(device)
    model.eval(no_ema=True)

    t0 = time.time()
    feats, metas = {}, {}
    for key, rows in [
        ("libri_tr", libri_tr),
        ("libri_cv", libri_cv),
        ("libri_tt", libri_tt),
        ("pvqd_tr", pvqd_tr),
        ("pvqd_cv", pvqd_cv),
        ("pvqd_tt", pvqd_tt),
        ("vbd_tr", vbd_tr),
        ("vbd_cv", vbd_cv),
        ("vbd_tt", vbd_tt),
    ]:
        feats[key], metas[key] = extract_b1_h14_features(model, rows, device, desc=key)

    torch.save({"feats": feats, "metas": metas}, str(out_dir / "h14_features.pt"))
    print(f"[cache] saved h14_features.pt ({(time.time() - t0):.1f}s)")

    _, m2 = train_2way_gate(feats, metas, out_dir, device, args)
    m2_multi = None
    if args.train_multi_healthy:
        _, m2_multi = train_2way_multi_healthy_gate(feats, metas, out_dir, device, args)
    _, m3 = train_3way_router(feats, metas, out_dir, device, args)

    report = {"two_way_domain_gate": m2, "three_way_domain_router": m3}
    if m2_multi is not None:
        report["two_way_multi_healthy_gate"] = m2_multi
    (out_dir / "gate_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[done] saved gates & report -> {out_dir}")


if __name__ == "__main__":
    main()
