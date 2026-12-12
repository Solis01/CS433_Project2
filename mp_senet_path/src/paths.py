"""Centralized portable dataset/eval paths and writable project paths."""

import os
from pathlib import Path
from typing import Dict

# Writable module root (`CS433_Project2/mp_senet_path` or standalone checkout)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent

EXTERNAL_MPSENET_DIR = PROJECT_ROOT / "external" / "MP-SENet"
OFFICIAL_CONFIG_PATH = EXTERNAL_MPSENET_DIR / "best_ckpt" / "config.json"
OFFICIAL_CKPTS: Dict[str, Path] = {
    "vb": EXTERNAL_MPSENET_DIR / "best_ckpt" / "g_best_vb",
    "dns": EXTERNAL_MPSENET_DIR / "best_ckpt" / "g_best_dns",
}

# Reference sibling paths (override via environment variables if datasets live elsewhere)
CS433_ROOT = Path(os.environ.get("CS433_ROOT", str(REPO_ROOT)))
STORM_ROOT = Path(os.environ.get("STORM_ROOT", str(REPO_ROOT / "moe_lora_storm")))
STORM_PYTHON = Path(os.environ.get("STORM_PYTHON", str(STORM_ROOT / ".venv" / "bin" / "python")))
STORM_EVAL_PYTHON = Path(
    os.environ.get("STORM_EVAL_PYTHON", str(STORM_ROOT / ".venv_eval" / "bin" / "python"))
)
EVAL_METRICS_SCRIPT = STORM_ROOT / "scripts" / "eval_metrics_general.py"
BOOTSTRAP_CI_SCRIPT = STORM_ROOT / "scripts" / "exp06_bootstrap_ci.py"

# CS433_Project2 (seed=433) speaker-stratified PVQD manifest (generated locally by scripts/build_cs433_manifest.py)
PVQD_CS433_MANIFEST = PROJECT_ROOT / "data_cs433" / "pvqd_manifest_cs433.csv"

CHIME3_BUILD_STATS = Path(
    os.environ.get(
        "CHIME3_BUILD_STATS",
        str(STORM_ROOT / "datasets" / "libri_chime3" / "build_stats.json"),
    )
)
CHIME3_BG_DIR = Path(
    os.environ.get(
        "CHIME3_BG_DIR",
        str(
            STORM_ROOT
            / "datasets"
            / "chime3_noise_raw"
            / "CHiME3"
            / "data"
            / "audio"
            / "16kHz"
            / "backgrounds"
        ),
    )
)

DATASET_MANIFESTS: Dict[str, Path] = {
    "pvqd": PVQD_CS433_MANIFEST,
    "libri": STORM_ROOT / "datasets" / "libri_chime3_manifest.csv",
    "vbd": STORM_ROOT / "datasets" / "vbd_manifest.csv",
}
