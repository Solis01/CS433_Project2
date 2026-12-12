#!/bin/bash

#SBATCH --job-name=cs433-w1
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=logs/cs433-w1-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

source activate_storm.sh
nvidia-smi

# Four core CS433 Wave 1 cards (run in parallel on up to 4 GPUs):
#   fullft    -> Card 1: EXP02 Full FT (100% params, lr=1e-5, 20 ep, patience=5)
#   lora_r4   -> Card 2: EXP03 LoRA all_resblocks r=4 alpha=8 (1.57% params, lr=3e-4, 20 ep, patience=5)
#   da1_noise -> Card 3: EXP08 DA-1 LoRA all_r4 + Dynamic CHiME-3 tr noise (p=0.85, MSE, 25 ep, patience=6)
#   exp07c    -> Card 4: EXP07-C LoRA all_r4 + WavLM-FiLM enroll + Dynamic noise + Composite loss (25 ep, patience=6)
MODE="${MODE:-lora_r4}"
SMOKE="${SMOKE:-0}"
SEED="${SEED:-42}"

BASE_CKPT="checkpoints/wsj0_chime3_ncsnppm.ckpt"
PVQD_MAN="datasets/pvqd_manifest_cs433.csv"
PVQD_SPLIT="datasets/pvqd_split_cs433/audio"
LIBRI_MAN="datasets/libri_chime3_manifest.csv"
VBD_MAN="datasets/vbd_manifest.csv"
WAVLM_CACHE="datasets/pvqd_wavlm_l1to6_cache.pt"

test -f "$BASE_CKPT"            || { echo "missing $BASE_CKPT"; exit 1; }
test -f "$PVQD_MAN"             || { echo "missing $PVQD_MAN (run scripts/prepare_pvqd_cs433.py first)"; exit 1; }
test -d "$PVQD_SPLIT/tt/noisy"  || { echo "missing $PVQD_SPLIT/tt/noisy"; exit 1; }
test -f "$LIBRI_MAN"            || { echo "missing $LIBRI_MAN"; exit 1; }
test -f "$VBD_MAN"              || { echo "missing $VBD_MAN"; exit 1; }

DRY_ARG=""
LIMIT_ARG=""
OUT_PREFIX="outputs/cs433"
if [ "$SMOKE" = "1" ]; then
    DRY_ARG="--dry_run"
    LIMIT_ARG="--limit 10"
    OUT_PREFIX="outputs/cs433_dryrun"
fi

echo "[cs433-w1] MODE=$MODE SMOKE=$SMOKE SEED=$SEED"

if [ "$MODE" = "fullft" ]; then
    TAG="cs433_exp02_fullft"
    OUT_DIR="checkpoints/${TAG}"
    ACTUAL_OUT_DIR="$OUT_DIR"
    [ "$SMOKE" = "1" ] && ACTUAL_OUT_DIR="${OUT_DIR}_dryrun"

    python -u train_finetune.py \
        --ckpt "$BASE_CKPT" \
        --base_dir "$PVQD_SPLIT" \
        --out_dir "$OUT_DIR" \
        --log_name "$TAG" \
        --lr "${LR:-1e-5}" \
        --batch_size "${BS:-2}" \
        --max_epochs "${EPOCHS:-20}" \
        --patience "${PATIENCE:-5}" \
        --num_workers 4 \
        --num_eval_files 8 \
        --precision 32 \
        --seed "$SEED" \
        $DRY_ARG

    CKPT="${ACTUAL_OUT_DIR}/best.ckpt"
    test -f "$CKPT" || { echo "missing $CKPT"; exit 1; }

    python -u scripts/exp01_enhance.py --ckpt "$CKPT" --manifest "$PVQD_MAN"  --test_dir "$PVQD_SPLIT/tt/noisy"            --enhanced_dir "${OUT_PREFIX}/exp02_fullft/pvqd_tt"  --split tt $LIMIT_ARG
    python -u scripts/exp01_enhance.py --ckpt "$CKPT" --manifest "$LIBRI_MAN" --test_dir datasets/libri_chime3/audio/tt/noisy --enhanced_dir "${OUT_PREFIX}/exp02_fullft/libri_tt" --split tt $LIMIT_ARG
    python -u scripts/exp01_enhance.py --ckpt "$CKPT" --manifest "$VBD_MAN"   --test_dir datasets/vbd_16k/audio/tt/noisy      --enhanced_dir "${OUT_PREFIX}/exp02_fullft/vbd_tt"   --split tt $LIMIT_ARG

elif [ "$MODE" = "lora_r4" ]; then
    TAG="cs433_exp03_all_r4"
    OUT_DIR="checkpoints/${TAG}"
    ACTUAL_OUT_DIR="$OUT_DIR"
    [ "$SMOKE" = "1" ] && ACTUAL_OUT_DIR="${OUT_DIR}_dryrun"

    python -u train_lora.py \
        --ckpt "$BASE_CKPT" \
        --base_dir "$PVQD_SPLIT" \
        --out_dir "$OUT_DIR" \
        --log_name "$TAG" \
        --target all_resblocks \
        --rank 4 \
        --alpha 8 \
        --lora_dropout 0.05 \
        --lr "${LR:-3e-4}" \
        --batch_size "${BS:-2}" \
        --max_epochs "${EPOCHS:-20}" \
        --patience "${PATIENCE:-5}" \
        --num_workers 4 \
        --num_eval_files 8 \
        --precision 32 \
        --seed "$SEED" \
        $DRY_ARG

    CKPT="${ACTUAL_OUT_DIR}/best.ckpt"
    test -f "$CKPT" || { echo "missing $CKPT"; exit 1; }

    python -u scripts/exp01_enhance.py --ckpt "$CKPT" --manifest "$PVQD_MAN"  --test_dir "$PVQD_SPLIT/tt/noisy"            --enhanced_dir "${OUT_PREFIX}/exp03_all_r4/pvqd_tt"  --split tt $LIMIT_ARG
    python -u scripts/exp01_enhance.py --ckpt "$CKPT" --manifest "$LIBRI_MAN" --test_dir datasets/libri_chime3/audio/tt/noisy --enhanced_dir "${OUT_PREFIX}/exp03_all_r4/libri_tt" --split tt $LIMIT_ARG
    python -u scripts/exp01_enhance.py --ckpt "$CKPT" --manifest "$VBD_MAN"   --test_dir datasets/vbd_16k/audio/tt/noisy      --enhanced_dir "${OUT_PREFIX}/exp03_all_r4/vbd_tt"   --split tt $LIMIT_ARG

elif [ "$MODE" = "da1_noise" ]; then
    TAG="cs433_exp08_da1_noise"
    OUT_DIR="checkpoints/${TAG}"
    ACTUAL_OUT_DIR="$OUT_DIR"
    [ "$SMOKE" = "1" ] && ACTUAL_OUT_DIR="${OUT_DIR}_dryrun"

    python -u train_exp08_da.py \
        --ckpt "$BASE_CKPT" \
        --manifest "$PVQD_MAN" \
        --wavlm_cache "$WAVLM_CACHE" \
        --out_dir "$OUT_DIR" \
        --log_name "$TAG" \
        --arch lora \
        --lora_target all_resblocks \
        --lora_rank 4 \
        --lora_alpha 8 \
        --noise_aug_prob 0.85 \
        --time_stretch_prob 0.0 \
        --specmix_prob 0.0 \
        --loss_mode mse \
        --lr "${LR:-3e-4}" \
        --max_epochs "${EPOCHS:-25}" \
        --patience "${PATIENCE:-6}" \
        --seed "$SEED" \
        $DRY_ARG

    CKPT="${ACTUAL_OUT_DIR}/best.ckpt"
    test -f "$CKPT" || { echo "missing $CKPT"; exit 1; }

    python -u scripts/exp01_enhance.py --ckpt "$CKPT" --manifest "$PVQD_MAN"  --test_dir "$PVQD_SPLIT/tt/noisy"            --enhanced_dir "${OUT_PREFIX}/exp08_da1_noise/pvqd_tt"  --split tt $LIMIT_ARG
    python -u scripts/exp01_enhance.py --ckpt "$CKPT" --manifest "$LIBRI_MAN" --test_dir datasets/libri_chime3/audio/tt/noisy --enhanced_dir "${OUT_PREFIX}/exp08_da1_noise/libri_tt" --split tt $LIMIT_ARG
    python -u scripts/exp01_enhance.py --ckpt "$CKPT" --manifest "$VBD_MAN"   --test_dir datasets/vbd_16k/audio/tt/noisy      --enhanced_dir "${OUT_PREFIX}/exp08_da1_noise/vbd_tt"   --split tt $LIMIT_ARG

elif [ "$MODE" = "exp07c" ]; then
    TAG="cs433_exp07c_enroll_dyn"
    OUT_DIR="checkpoints/${TAG}"
    ACTUAL_OUT_DIR="$OUT_DIR"
    [ "$SMOKE" = "1" ] && ACTUAL_OUT_DIR="${OUT_DIR}_dryrun"

    test -f "$WAVLM_CACHE" || { echo "missing $WAVLM_CACHE"; exit 1; }

    python -u train_exp07_voice_film.py \
        --ckpt "$BASE_CKPT" \
        --manifest "$PVQD_MAN" \
        --wavlm_cache "$WAVLM_CACHE" \
        --ssl_cache_dir checkpoints/ssl_cache \
        --out_dir "$OUT_DIR" \
        --log_name "$TAG" \
        --cond_mode enroll \
        --lora_target all_resblocks \
        --lora_rank 4 \
        --lora_alpha 8 \
        --film_target all_resblocks \
        --z_dim 32 \
        --loss_mode composite \
        --use_dynamic_mix \
        --lr "${LR:-3e-4}" \
        --max_epochs "${EPOCHS:-25}" \
        --patience "${PATIENCE:-6}" \
        --seed "$SEED" \
        $DRY_ARG

    ADAPTER="${ACTUAL_OUT_DIR}/voice_film_adapter.pt"
    test -f "$ADAPTER" || { echo "missing $ADAPTER"; exit 1; }

    # PVQD-CS433 tt: matched / wrong_speaker / zero_cond (with PT123 single-utterance fallback!)
    for eval_mode in matched wrong_speaker zero_cond; do
        python -u scripts/exp07_enhance_film.py \
            --ckpt "$BASE_CKPT" \
            --adapter "$ADAPTER" \
            --wavlm_cache "$WAVLM_CACHE" \
            --ssl_cache_dir checkpoints/ssl_cache \
            --manifest "$PVQD_MAN" \
            --split tt \
            --test_dir "$PVQD_SPLIT/tt/noisy" \
            --eval_mode "$eval_mode" \
            --allow_single_utt_fallback \
            --enhanced_dir "${OUT_PREFIX}/exp07c_${eval_mode}/pvqd_tt" \
            $LIMIT_ARG
    done

    # Cross-domain forgetting check (blind zero_cond on Libri-CHiME3 tt and VBD-tt)
    python -u scripts/exp07_enhance_film.py \
        --ckpt "$BASE_CKPT" \
        --adapter "$ADAPTER" \
        --wavlm_cache "$WAVLM_CACHE" \
        --ssl_cache_dir checkpoints/ssl_cache \
        --manifest "$LIBRI_MAN" \
        --split tt \
        --test_dir datasets/libri_chime3/audio/tt/noisy \
        --eval_mode zero_cond \
        --enhanced_dir "${OUT_PREFIX}/exp07c_zero_cond/libri_tt" \
        $LIMIT_ARG

    python -u scripts/exp07_enhance_film.py \
        --ckpt "$BASE_CKPT" \
        --adapter "$ADAPTER" \
        --wavlm_cache "$WAVLM_CACHE" \
        --ssl_cache_dir checkpoints/ssl_cache \
        --manifest "$VBD_MAN" \
        --split tt \
        --test_dir datasets/vbd_16k/audio/tt/noisy \
        --eval_mode zero_cond \
        --enhanced_dir "${OUT_PREFIX}/exp07c_zero_cond/vbd_tt" \
        $LIMIT_ARG

else
    echo "Unknown MODE=$MODE (use fullft|lora_r4|da1_noise|exp07c)"
    exit 1
fi

echo "[cs433-w1] MODE=$MODE finished cleanly."
