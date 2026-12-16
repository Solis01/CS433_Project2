# Track A results (per-clip scores)

These folders were copied from our runs on the Kuma cluster. Each batch folder is named after the date it started; some names also carry a random suffix (`.kSc3D5`). Checkpoints and audio are not included (see the root README, "Checkpoints").

## What is where

| Run ID (report) | Training log | Validation and selection | PVQD test | VBD test | Libri+WHAM! (held-out) |
|---|---|---|---|---|---|
| `E0` (pretrained) | – | `p0-20261209.kSc3D5/e0-val/` | `p0-20261209.kSc3D5/e0-test/` | `vb-diagnostic-20261209.6YZFlt/e0/` | `heldout-20261210/results/e0/` |
| `E1` | `p0-20261209.kSc3D5/e1-seedS/` | `p0-20261209.kSc3D5/e1-seedS-val/` | `test-20261210/e1-seedS/` | `vb-diagnostic-…/e1/` (seed 433), `…/replication-20261210/e1-seedS/` | `heldout-20261210/results/e1-seedS/` |
| `E2` (α = 0.25) | `p0-20261209.kSc3D5/e2-seedS/` | `p0-…/e2-seedS-val/` | `test-20261210/e2-seedS/` | `vb-diagnostic-…/e2/` (seed 433), `…/replication-20261210/e2-seedS/` | `heldout-…/results/e2-seedS/` |
| `E2` (α = 0.10 / 0.50) | `p1-20261210.UmLGdU/kd010-seedS/`, `kd050-seedS/` | `p1-…/kd0X0-seedS-val/` | `test-20261210/kd0X0-seedS/` | `…/replication-20261210/kd0X0-seedS/` | `heldout-…/results/kd0X0-seedS/` |
| `E1b` (L2-SP) | `p1-20261210.UmLGdU/e1b-seedS/` | `p1-…/e1b-seedS-val/` (+ `l2sp_calibration.json`) | `test-20261210/e1b-seedS/` | `…/replication-20261210/e1b-seedS/` | `heldout-…/results/e1b-seedS/` |
| `E2b` (β = 1) | `e2b-20261210/e2b-seedS/` | `e2b-20261210/e2b-seedS-val/` | `test-20261210/e2b-seedS/` | `…/replication-20261210/e2b-seedS/` | `heldout-…/results/e2b-seedS/` |
| α = 0.10 + β = 1 | `combo-20261210/kd010e2b-seedS/` | `combo-…/kd010e2b-seedS-val/` | `test-20261210/kd010e2b-seedS/` | `…/replication-20261210/kd010e2b-seedS/` | `heldout-…/results/kd010e2b-seedS/` |
| `C1` / `C2` (curriculum) | `curriculum-20261211/c1-seedS/`, `c2-seedS/` | `curriculum-…/cX-seedS-val/` | `test-20261210/cX-seedS/` | `…/replication-20261210/cX-seedS/` | `heldout-…/results/cX-seedS/` |
| `A1` / `A2` (residual recombination) | `augment-20261211/a1-seedS/`, `a2-seedS/` | `augment-…/aX-seedS-val/` | `test-20261210/aX-seedS/` | `…/replication-20261210/aX-seedS/` | `heldout-…/results/aX-seedS/` |

`S` stands for 433, 434 or 435. The β ∈ {10, 50} runs used to choose β (`e2b10`, `e2b50`, seed 433 only) and the VBD validation scores (`*/vbdev/`) sit next to the corresponding runs.

## Files

- `run.json`: the exact `train.py` arguments of a run. These include paths on the cluster and the sha256 of the pretrained checkpoint.
- `logs/version_0/metrics.csv`: the training losses logged by Lightning.
- `*-val/{raw,ema}/epoch-00N/summary.json` and `scores.csv`: validation scores of every epoch, for raw and EMA weights.
- `*-val/selection.json`: the selected checkpoint and weights (highest patient SI-SDR with at most 0.5 dB healthy drop).
- `<test folder>/epoch-00N/scores.csv`: per-clip ESTOI, PESQ, fwSSNR and SI-SDR of the selected checkpoint. The epoch folder name tells you which epoch was selected.

### Checkpoints selected for Table 1 of the report

| Run | seed 433 | seed 434 | seed 435 |
|---|---|---|---|
| E1 | epoch 4, raw | epoch 4, EMA | epoch 3, EMA |
| E2b | epoch 4, raw | epoch 3, raw | epoch 3, EMA |
