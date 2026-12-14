"""
EXP 06 (Step 2) - Zero-Retraining Parallel-Adapter Unified System Evaluator (O2 / O1-B1 / O1-3Way).

All variants share ONE single frozen B1 backbone (27,342,350 params):
  - `o2_b1`   : Frozen B1 + Decoder-only Pathology LoRA (EXP03 dec_all r=4 lr3e-4, 269k) + 2-Way DomainGate (1.5k)
  - `o1_b1`   : Frozen B1 + Full-ResBlock Pathology LoRA (EXP03 all_resblocks r=4/8, 429k/857k) + 2-Way DomainGate (1.5k)
                True two-stage execution:
                  * gamma < tau  -> seamlessly finishes frozen B1 decoder in 1.0x compute (bit-exact max|y - y_B1| == 0.0!)
                  * gamma >= tau -> short-circuits B1 immediately after all_modules[14] and runs pathology path (~1.5x compute)
  - `o1_3way` : Frozen B1 + Adapter A (VBD-MoE, 542k) + Adapter B (EXP03 all_resblocks, 429k) + 3-Way DomainRouter (2.56k)
                with confidence fallback (max_prob < conf_tau -> class 0 null adapter = pure B1).

Also provides:
  - `--verify_bit_exact`: strict deterministic check (chunk=0, allow_tf32=False) comparing O1/O2
    healthy path against raw B1 and recording exact `max|y - y_B1|`.
  - `--tau_sweep_json`: exact threshold sweep for tau in {0.1..0.9} (highlighting 0.3, 0.5, 0.7)
    combining per-utterance base & pathology metrics CSVs with exact gamma logs.

Usage:
    python scripts/exp06_eval_o1_o2.py \
        --mode o1_b1 --gate_ckpt checkpoints/exp06_domain_gate_chime3/domain_gate_2way.pt \
        --path_ckpt checkpoints/exp03_lora_all_resblocks_r4_lr3e-4/best.ckpt \
        --manifest datasets/pvqd_manifest.csv --split tt --tau 0.5 \
        --enhanced_dir outputs/exp06_step2/o1_b1_r4_pvqd_tt --verify_bit_exact
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torchaudio

from sgmse.model import DiscriminativeModel
from sgmse.s3_gated import DomainGate
from sgmse.util.other import pad_spec
from scripts.exp04_enhance_moe import build_moe_model, enhance_one as enhance_moe_one, write_csv
from scripts.exp06_train_domain_gate import DomainRouter3Way, parse_sub_condition

torch.autograd.set_detect_anomaly(False)

SR = 16000


class _SwitchToAdapter(Exception):
    def __init__(self, route_id: int):
        super().__init__(f"switch:{route_id}")
        self.route_id = int(route_id)


def load_static_model(ckpt: str, device: torch.device) -> DiscriminativeModel:
    model = DiscriminativeModel.load_from_checkpoint(
        ckpt,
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
    return model


@torch.no_grad()
def enhance_static_spec(model: DiscriminativeModel, Y: torch.Tensor, T_orig: int, norm_factor: float) -> torch.Tensor:
    X_hat = model(Y)
    x_hat = model.to_audio(X_hat.squeeze(), T_orig)
    return (x_hat * norm_factor).reshape(1, -1).float().cpu()


class ParallelAdapterSystem:
    """
    Single frozen B1 backbone with lightweight h_14 gate/router dispatching to parallel adapters.
    On healthy speech (route 0), completes in 1.0x single forward pass through frozen B1.
    On pathology (route 2 / gamma >= tau), short-circuits B1 right after all_modules[14] (~1.5x).
    """

    def __init__(
        self,
        mode: str,
        base_ckpt: str,
        gate_ckpt: str,
        path_ckpt: str,
        moe_adapter: Optional[str],
        device: torch.device,
        tau: float = 0.5,
        conf_tau: float = 0.5,
    ):
        self.mode = mode
        self.device = device
        self.tau = float(tau)
        self.conf_tau = float(conf_tau)

        self.base_model = load_static_model(base_ckpt, device)
        self.path_model = load_static_model(path_ckpt, device)
        self.moe_model = None

        gate_payload = torch.load(gate_ckpt, map_location="cpu")
        if mode in ("o1_b1", "o2_b1"):
            self.gate = DomainGate(
                in_channels=int(gate_payload.get("in_channels", 256)),
                eps=float(gate_payload.get("eps", 1e-6)),
            ).to(device)
            self.gate.load_state_dict(gate_payload["state_dict"], strict=True)
            self.gate.eval()
            self.router3 = None
        elif mode == "o1_3way":
            assert moe_adapter, "--moe_adapter is required for --mode o1_3way"
            self.moe_model, _ = build_moe_model(base_ckpt, moe_adapter, device)
            self.router3 = DomainRouter3Way(
                in_channels=int(gate_payload.get("in_channels", 256)),
                num_classes=int(gate_payload.get("num_classes", 3)),
                eps=float(gate_payload.get("eps", 1e-6)),
            ).to(device)
            self.router3.load_state_dict(gate_payload["state_dict"], strict=True)
            self.router3.eval()
            self.gate = None
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    @torch.no_grad()
    def enhance_one(
        self,
        y: torch.Tensor,
        force_path: str = "auto",
    ) -> Tuple[torch.Tensor, Dict]:
        norm_factor = max(float(y.abs().max().item()), 1e-8)
        T_orig = y.size(1)
        Y = torch.unsqueeze(
            self.base_model._forward_transform(
                self.base_model._stft((y / norm_factor).to(self.device))
            ),
            0,
        )
        Y = pad_spec(Y)

        state: Dict = {"route": 0, "gamma": float("nan"), "probs": None}

        if self.mode in ("o1_b1", "o2_b1"):
            def _hook(_mod, _inp, output):
                gam, lg = self.gate(output)
                g_val = float(gam.squeeze().item())
                state["gamma"] = g_val
                state["logit"] = float(lg.squeeze().item())
                if force_path == "base":
                    want_path = False
                elif force_path == "path":
                    want_path = True
                else:
                    want_path = g_val >= self.tau
                if want_path:
                    state["route"] = 1
                    raise _SwitchToAdapter(1)
                state["route"] = 0

            h = self.base_model.dnn.all_modules[14].register_forward_hook(_hook)
            try:
                X_hat = self.base_model(Y)
                x_hat = self.base_model.to_audio(X_hat.squeeze(), T_orig)
                x_hat = (x_hat * norm_factor).reshape(1, -1).float().cpu()
            except _SwitchToAdapter:
                x_hat = enhance_static_spec(self.path_model, Y, T_orig, norm_factor)
            finally:
                h.remove()
            return x_hat, state

        # 3-way parallel adapter mode (0=B1 null default, 1=VBD-MoE, 2=EXP03-all)
        def _hook3(_mod, _inp, output):
            probs, _ = self.router3(output)
            p_np = probs.squeeze(0).float().cpu().numpy()
            state["probs"] = p_np
            if force_path == "base":
                route = 0
            elif force_path == "moe":
                route = 1
            elif force_path == "path":
                route = 2
            else:
                best_cls = int(np.argmax(p_np))
                best_p = float(p_np[best_cls])
                route = best_cls if best_p >= self.conf_tau else 0  # safe fallback to B1
            state["route"] = route
            if route != 0:
                raise _SwitchToAdapter(route)

        h = self.base_model.dnn.all_modules[14].register_forward_hook(_hook3)
        try:
            X_hat = self.base_model(Y)
            x_hat = self.base_model.to_audio(X_hat.squeeze(), T_orig)
            x_hat = (x_hat * norm_factor).reshape(1, -1).float().cpu()
        except _SwitchToAdapter as sw:
            if sw.route_id == 1:
                x_hat, _ = enhance_moe_one(self.moe_model, y)
            else:
                x_hat = enhance_static_spec(self.path_model, Y, T_orig, norm_factor)
        finally:
            h.remove()
        return x_hat, state


@torch.no_grad()
def verify_bit_exactness(sys_obj: ParallelAdapterSystem, sample_wav: Path) -> Dict:
    """
    Deterministic check (chunk=0, allow_tf32=False) verifying exact bit-identity between:
      - O1/O2 forced to base path vs raw frozen B1 -> target max|y - y_B1| == 0.0
      - O1/O2 forced to path branch vs raw pathology ckpt -> target max|y - y_path| == 0.0
    """
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        y, sr = torchaudio.load(str(sample_wav))
        assert sr == SR
        if y.size(0) > 1:
            y = y.mean(0, keepdim=True)
        y = y.float()
        norm_factor = max(float(y.abs().max().item()), 1e-8)
        T_orig = y.size(1)
        Y = torch.unsqueeze(
            sys_obj.base_model._forward_transform(
                sys_obj.base_model._stft((y / norm_factor).to(sys_obj.device))
            ),
            0,
        )
        Y = pad_spec(Y)

        ref_b1 = enhance_static_spec(sys_obj.base_model, Y, T_orig, norm_factor)
        got_b1, _ = sys_obj.enhance_one(y, force_path="base")
        diff_b1 = float((got_b1 - ref_b1).abs().max().item())

        ref_path = enhance_static_spec(sys_obj.path_model, Y, T_orig, norm_factor)
        got_path, _ = sys_obj.enhance_one(y, force_path="path")
        diff_path = float((got_path - ref_path).abs().max().item())

        out = {
            "sample_wav": sample_wav.name,
            "max_abs_diff_vs_B1": diff_b1,
            "max_abs_diff_vs_path": diff_path,
            "bit_exact_B1": bool(diff_b1 == 0.0),
            "bit_exact_path": bool(diff_path == 0.0),
        }
        if sys_obj.moe_model is not None:
            ref_moe, _ = enhance_moe_one(sys_obj.moe_model, y)
            got_moe, _ = sys_obj.enhance_one(y, force_path="moe")
            diff_moe = float((got_moe - ref_moe).abs().max().item())
            out["max_abs_diff_vs_moe"] = diff_moe
            out["bit_exact_moe"] = bool(diff_moe == 0.0)

        print(
            f"[verify bit-exact] mode={sys_obj.mode} sample={sample_wav.name} | "
            f"max|y - y_B1|={diff_b1:.3e} (exact={out['bit_exact_B1']}) | "
            f"max|y - y_path|={diff_path:.3e} (exact={out['bit_exact_path']})"
        )
        assert diff_b1 < 1e-6, f"Base path mismatch: {diff_b1:.3e}"
        assert diff_path < 1e-6, f"Path branch mismatch: {diff_path:.3e}"
        return out
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


def run_tau_sweep_analysis(
    base_metrics_csv: str,
    path_metrics_csv: str,
    gamma_csv: str,
    is_positive: bool,
    out_json: str,
    out_csv: Optional[str] = None,
):
    """
    Exact hard-switch threshold sensitivity analysis for tau in {0.1..0.9} (incl. 0.3, 0.5, 0.7).
    Because hard switching outputs literally y_base[i] (gamma < tau) or y_path[i] (gamma >= tau),
    per-utterance metrics are exact with zero approximation.
    """
    def _load(p):
        with open(p, newline="", encoding="utf-8") as f:
            return {r["filename"]: r for r in csv.DictReader(f)}

    m_base = _load(base_metrics_csv)
    m_path = _load(path_metrics_csv)
    g_rows = _load(gamma_csv)
    fns = sorted(set(m_base) & set(m_path) & set(g_rows))
    assert len(fns) == len(g_rows), f"Filename count mismatch: {len(fns)} vs {len(g_rows)}"

    taus = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    sweep = []
    for tau in taus:
        estoi, pesq, fwssnr, sisdr = [], [], [], []
        n_to_path = 0
        for fn in fns:
            gam = float(g_rows[fn]["gamma"])
            use_path = gam >= tau
            if use_path:
                n_to_path += 1
            src = m_path[fn] if use_path else m_base[fn]
            estoi.append(float(src["estoi"]))
            pesq.append(float(src["pesq_wb"]))
            fwssnr.append(float(src["fwssnr"]))
            sisdr.append(float(src["si_sdr"]))

        n = len(fns)
        misrouted = (n - n_to_path) if is_positive else n_to_path
        row = {
            "tau": tau,
            "n": n,
            "routed_to_path_n": n_to_path,
            "routed_to_path_rate": round(n_to_path / n, 4),
            "misrouted_n": misrouted,
            "misrouted_rate": round(misrouted / n, 4),
            "estoi": round(float(np.mean(estoi)), 4),
            "pesq_wb": round(float(np.mean(pesq)), 4),
            "fwssnr": round(float(np.mean(fwssnr)), 4),
            "si_sdr": round(float(np.mean(sisdr)), 4),
        }
        sweep.append(row)

    # Also compute exact 0.0 / 1.0 oracle endpoints
    base_sisdr = float(np.mean([float(m_base[fn]["si_sdr"]) for fn in fns]))
    path_sisdr = float(np.mean([float(m_path[fn]["si_sdr"]) for fn in fns]))
    res = {
        "base_metrics_csv": base_metrics_csv,
        "path_metrics_csv": path_metrics_csv,
        "gamma_csv": gamma_csv,
        "is_positive": bool(is_positive),
        "n": len(fns),
        "pure_base_si_sdr": round(base_sisdr, 4),
        "pure_path_si_sdr": round(path_sisdr, 4),
        "sweep": sweep,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    if out_csv:
        write_csv(Path(out_csv), sweep)

    print(f"\n================ Tau Sensitivity ({Path(gamma_csv).name}, n={len(fns)}) ================")
    print(f"  Pure Base SI-SDR={base_sisdr:.4f} | Pure Path SI-SDR={path_sisdr:.4f}")
    for r in sweep:
        if r["tau"] in (0.3, 0.5, 0.7):
            print(
                f"  tau={r['tau']:.1f}: misrouted={r['misrouted_n']:3d}/{r['n']} ({100*r['misrouted_rate']:5.2f}%) | "
                f"ESTOI={r['estoi']:.4f} PESQ={r['pesq_wb']:.4f} fwSSNR={r['fwssnr']:.2f} SI-SDR={r['si_sdr']:.4f}"
            )


def main():
    ap = argparse.ArgumentParser(description="EXP06 Step 2: Parallel-Adapter Unified Evaluator (O2 / O1)")
    ap.add_argument("--tau_sweep_only", action="store_true", help="Run exact analytical tau sweep on existing CSVs")
    ap.add_argument("--base_metrics_csv", default=None)
    ap.add_argument("--path_metrics_csv", default=None)
    ap.add_argument("--gamma_csv", default=None)
    ap.add_argument("--is_positive", action="store_true")
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--out_csv", default=None)

    ap.add_argument("--mode", default="o1_b1", choices=("o2_b1", "o1_b1", "o1_3way"))
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt")
    ap.add_argument("--gate_ckpt", default=None)
    ap.add_argument("--path_ckpt", default=None)
    ap.add_argument("--moe_adapter", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", default="tt", choices=("tr", "cv", "tt"))
    ap.add_argument("--test_dir", default=None)
    ap.add_argument("--enhanced_dir", default=None)
    ap.add_argument("--routing_csv", default=None)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--conf_tau", type=float, default=0.5)
    ap.add_argument("--force_path", default="auto", choices=("auto", "base", "path", "moe"))
    ap.add_argument("--verify_bit_exact", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.tau_sweep_only:
        assert args.base_metrics_csv and args.path_metrics_csv and args.gamma_csv and args.out_json
        run_tau_sweep_analysis(
            base_metrics_csv=args.base_metrics_csv,
            path_metrics_csv=args.path_metrics_csv,
            gamma_csv=args.gamma_csv,
            is_positive=args.is_positive,
            out_json=args.out_json,
            out_csv=args.out_csv,
        )
        return

    assert args.gate_ckpt and args.path_ckpt and args.manifest and args.enhanced_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "No GPU visible - check --gres=gpu:1"

    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    rows.sort(key=lambda r: r["filename"])
    if args.limit and args.limit < len(rows):
        idx = np.linspace(0, len(rows) - 1, args.limit).round().astype(int)
        rows = [rows[i] for i in sorted(set(idx.tolist()))]

    out_dir = Path(args.enhanced_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    routing_csv = (
        Path(args.routing_csv) if args.routing_csv else out_dir.parent / f"{out_dir.name}_routing_log.csv"
    )

    sys_obj = ParallelAdapterSystem(
        mode=args.mode,
        base_ckpt=args.ckpt,
        gate_ckpt=args.gate_ckpt,
        path_ckpt=args.path_ckpt,
        moe_adapter=args.moe_adapter,
        device=device,
        tau=args.tau,
        conf_tau=args.conf_tau,
    )

    fallback_dir = Path(args.test_dir) if args.test_dir else None
    first_noisy = Path(rows[0]["noisy_path"])
    if not first_noisy.is_file() and fallback_dir is not None:
        first_noisy = fallback_dir / rows[0]["filename"]

    verify_res = None
    if args.verify_bit_exact:
        verify_res = verify_bit_exactness(sys_obj, first_noisy)

    log_rows = []
    route_counts = {0: 0, 1: 0, 2: 0}
    route_times = {0: [], 1: [], 2: []}
    t_all = time.time()

    for i, r in enumerate(rows, 1):
        noisy_p = Path(r["noisy_path"])
        if not noisy_p.is_file() and fallback_dir is not None:
            noisy_p = fallback_dir / r["filename"]
        if not noisy_p.is_file():
            raise SystemExit(f"Missing noisy audio: {noisy_p}")

        y, sr = torchaudio.load(str(noisy_p))
        assert sr == SR, f"{noisy_p.name}: sr={sr} != {SR}"
        if y.size(0) > 1:
            y = y.mean(0, keepdim=True)
        y = y.float()
        dur_s = y.size(1) / float(SR)

        t0 = time.time()
        x_hat, st = sys_obj.enhance_one(y, force_path=args.force_path)
        dt = time.time() - t0

        assert torch.isfinite(x_hat).all(), f"{noisy_p.name}: non-finite output"
        if x_hat.size(1) != y.size(1):
            pad = y.size(1) - x_hat.size(1)
            x_hat = (
                torch.nn.functional.pad(x_hat, (0, pad)) if pad > 0 else x_hat[:, : y.size(1)]
            )

        torchaudio.save(str(out_dir / r["filename"]), x_hat.clamp(-1.0, 1.0), SR)

        rt = st["route"]
        route_counts[rt] = route_counts.get(rt, 0) + 1
        route_times[rt].append(dt)

        entry = {
            "filename": r["filename"],
            "speaker_id": r["speaker_id"],
            "noise_type": r["noise_type"],
            "sub_condition": parse_sub_condition(r["filename"]) if "pvqd" in args.manifest.lower() else r["noise_type"],
            "snr_db": r["snr_db"],
            "duration_s": f"{dur_s:.3f}",
            "route": rt,
            "gamma": f"{st['gamma']:.6f}" if np.isfinite(st["gamma"]) else "",
            "seconds": f"{dt:.4f}",
        }
        if st["probs"] is not None:
            entry["p0_b1"] = f"{float(st['probs'][0]):.6f}"
            entry["p1_vbd_moe"] = f"{float(st['probs'][1]):.6f}"
            entry["p2_path"] = f"{float(st['probs'][2]):.6f}"
        log_rows.append(entry)

        if i % 100 == 0 or i == len(rows):
            print(f"[{i:4d}/{len(rows)}] mode={args.mode} route_counts={route_counts}")

    write_csv(routing_csv, log_rows)
    summary = {
        "mode": args.mode,
        "manifest": args.manifest,
        "split": args.split,
        "n": len(rows),
        "tau": args.tau,
        "conf_tau": args.conf_tau,
        "force_path": args.force_path,
        "route_counts": route_counts,
        "route_rates": {k: round(v / len(rows), 4) for k, v in route_counts.items()},
        "mean_latency_ms_by_route": {
            k: round(1000.0 * float(np.mean(v)), 2) if v else None for k, v in route_times.items()
        },
        "verify_bit_exact": verify_res,
        "wall_time_s": round(time.time() - t_all, 2),
    }
    diag_p = routing_csv.with_name(routing_csv.stem + "_summary.json")
    diag_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] {args.mode} -> {out_dir} | routes={summary['route_rates']} | lat_ms={summary['mean_latency_ms_by_route']}")


if __name__ == "__main__":
    main()
