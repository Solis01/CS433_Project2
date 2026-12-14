#!/bin/bash

#SBATCH --job-name=cs433-w2
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/cs433-w2-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

source activate_storm.sh
nvidia-smi

# Wave 2 (single GPU, ~15-25 min):
#   A) Zero-shot / VBD models inference on CS433 PVQD-tt (264 files; Libri & VBD WAVs reused!)
#   B) Retrain CS433 2-Way / Multi-Healthy 2-Way / 3-Way DomainGate & Router on CS433 tr/cv
#   C) Evaluate O1 zero-forgetting systems (+ bit-exact check max|y - y_base| == 0.0):
#        - o1_b1_multi2way_lora (1.5k multi-healthy 2-way gate + EXP03_all_r4_cs433)
#        - o1_3way_lora         (2.56k 3-way router: B1 / VBD-MoE / EXP03_all_r4_cs433)
#        - o1_3way_da1          (2.56k 3-way router: B1 / VBD-MoE / EXP08_DA1_noise_cs433)

BASE_CKPT="checkpoints/wsj0_chime3_ncsnppm.ckpt"
PVQD_MAN="datasets/pvqd_manifest_cs433.csv"
PVQD_NOISY="datasets/pvqd_split_cs433/audio/tt/noisy"
LIBRI_MAN="datasets/libri_chime3_manifest.csv"
LIBRI_NOISY="datasets/libri_chime3/audio/tt/noisy"
VBD_MAN="datasets/vbd_manifest.csv"
VBD_NOISY="datasets/vbd_16k/audio/tt/noisy"

LORA_CKPT="checkpoints/cs433_exp03_all_r4/best.ckpt"
DA1_CKPT="checkpoints/cs433_exp08_da1_noise/best.ckpt"
VBD_SINGLE_CKPT="checkpoints/exp04_vbd_single_lora_r8/best.ckpt"
VBD_MOE_SOFT="checkpoints/exp04_vbd_moe_soft_e4_r2_lr3e-4/moe_adapter.pt"
VBD_MOE_TOP2="checkpoints/exp04_vbd_moe_top2_e4_r2_lr3e-4/moe_adapter.pt"

GATE_DIR="checkpoints/cs433_exp06_domain_gate"
OUT_ROOT="outputs/cs433"

for f in "$BASE_CKPT" "$PVQD_MAN" "$LIBRI_MAN" "$VBD_MAN" "$LORA_CKPT" "$VBD_SINGLE_CKPT" "$VBD_MOE_SOFT" "$VBD_MOE_TOP2"; do
    test -f "$f" || { echo "missing required file: $f"; exit 1; }
done

echo "================ [Wave 2-A] Zero-Shot / VBD Models on CS433 PVQD-tt (n=264) ================"
python -u scripts/exp01_enhance.py \
    --ckpt "$BASE_CKPT" \
    --manifest "$PVQD_MAN" \
    --test_dir "$PVQD_NOISY" \
    --enhanced_dir "${OUT_ROOT}/b1_pretrained/pvqd_tt" \
    --split tt

python -u scripts/exp01_enhance.py \
    --ckpt "$VBD_SINGLE_CKPT" \
    --manifest "$PVQD_MAN" \
    --test_dir "$PVQD_NOISY" \
    --enhanced_dir "${OUT_ROOT}/exp04_single_r8/pvqd_tt" \
    --split tt

python -u scripts/exp04_enhance_moe.py \
    --ckpt "$BASE_CKPT" \
    --adapter "$VBD_MOE_SOFT" \
    --manifest "$PVQD_MAN" \
    --test_dir "$PVQD_NOISY" \
    --enhanced_dir "${OUT_ROOT}/exp04_moe_soft/pvqd_tt" \
    --routing_csv "${OUT_ROOT}/exp04_moe_soft/pvqd_tt_routing_log.csv" \
    --split tt

python -u scripts/exp04_enhance_moe.py \
    --ckpt "$BASE_CKPT" \
    --adapter "$VBD_MOE_TOP2" \
    --manifest "$PVQD_MAN" \
    --test_dir "$PVQD_NOISY" \
    --enhanced_dir "${OUT_ROOT}/exp04_moe_top2/pvqd_tt" \
    --routing_csv "${OUT_ROOT}/exp04_moe_top2/pvqd_tt_routing_log.csv" \
    --split tt

echo ""
echo "================ [Wave 2-B] Train CS433 DomainGate + Multi-Healthy 2-Way + 3-Way Router ================"
python -u scripts/exp06_train_domain_gate.py \
    --ckpt "$BASE_CKPT" \
    --libri_manifest "$LIBRI_MAN" \
    --vbd_manifest "$VBD_MAN" \
    --pvqd_manifest "$PVQD_MAN" \
    --out_dir "$GATE_DIR" \
    --train_multi_healthy \
    --seed 42

GATE_MULTI="${GATE_DIR}/domain_gate_2way_multi_healthy.pt"
ROUTER_3WAY="${GATE_DIR}/domain_router_3way.pt"
test -f "$GATE_MULTI"  || { echo "missing $GATE_MULTI"; exit 1; }
test -f "$ROUTER_3WAY" || { echo "missing $ROUTER_3WAY"; exit 1; }

run_o1_split() {
    local mode="$1"
    local gate_ckpt="$2"
    local path_ckpt="$3"
    local moe_arg="$4"
    local tag="$5"
    local ds_name="$6"
    local manifest="$7"
    local test_dir="$8"
    local verify_flag="$9"

    echo ""
    echo "================ [Wave 2-C] ${tag} on ${ds_name}_tt ================"
    python -u scripts/exp06_eval_o1_o2.py \
        --mode "$mode" \
        --ckpt "$BASE_CKPT" \
        --gate_ckpt "$gate_ckpt" \
        --path_ckpt "$path_ckpt" \
        $moe_arg \
        --manifest "$manifest" \
        --split tt \
        --test_dir "$test_dir" \
        --tau 0.5 \
        --conf_tau 0.5 \
        --enhanced_dir "${OUT_ROOT}/${tag}/${ds_name}_tt" \
        --routing_csv "${OUT_ROOT}/${tag}/${ds_name}_tt_routing_log.csv" \
        $verify_flag
}

# 1) O1-B1 Multi-Healthy 2-Way Gate + EXP03_all_r4_cs433
run_o1_split "o1_b1" "$GATE_MULTI" "$LORA_CKPT" "" "o1_b1_multi2way_lora" "libri" "$LIBRI_MAN" "$LIBRI_NOISY" "--verify_bit_exact"
run_o1_split "o1_b1" "$GATE_MULTI" "$LORA_CKPT" "" "o1_b1_multi2way_lora" "vbd"   "$VBD_MAN"   "$VBD_NOISY"   ""
run_o1_split "o1_b1" "$GATE_MULTI" "$LORA_CKPT" "" "o1_b1_multi2way_lora" "pvqd"  "$PVQD_MAN"  "$PVQD_NOISY"  ""

# 2) O1-3Way Unified (B1 / VBD-MoE soft / EXP03_all_r4_cs433)
MOE_ARG="--moe_adapter ${VBD_MOE_SOFT}"
run_o1_split "o1_3way" "$ROUTER_3WAY" "$LORA_CKPT" "$MOE_ARG" "o1_3way_lora" "libri" "$LIBRI_MAN" "$LIBRI_NOISY" "--verify_bit_exact"
run_o1_split "o1_3way" "$ROUTER_3WAY" "$LORA_CKPT" "$MOE_ARG" "o1_3way_lora" "vbd"   "$VBD_MAN"   "$VBD_NOISY"   ""
run_o1_split "o1_3way" "$ROUTER_3WAY" "$LORA_CKPT" "$MOE_ARG" "o1_3way_lora" "pvqd"  "$PVQD_MAN"  "$PVQD_NOISY"  ""

# 3) Optional zero-retrain combo: O1-3Way Unified (B1 / VBD-MoE soft / EXP08_DA1_noise_cs433)
if [ -f "$DA1_CKPT" ]; then
    run_o1_split "o1_3way" "$ROUTER_3WAY" "$DA1_CKPT" "$MOE_ARG" "o1_3way_da1" "libri" "$LIBRI_MAN" "$LIBRI_NOISY" "--verify_bit_exact"
    run_o1_split "o1_3way" "$ROUTER_3WAY" "$DA1_CKPT" "$MOE_ARG" "o1_3way_da1" "vbd"   "$VBD_MAN"   "$VBD_NOISY"   ""
    run_o1_split "o1_3way" "$ROUTER_3WAY" "$DA1_CKPT" "$MOE_ARG" "o1_3way_da1" "pvqd"  "$PVQD_MAN"  "$PVQD_NOISY"  ""
else
    echo "[info] $DA1_CKPT not found -> skipping optional o1_3way_da1"
fi

echo ""
echo "[cs433-w2] all done."
