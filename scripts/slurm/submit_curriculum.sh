#!/bin/bash
# Curriculum extension (docs/curriculum_task_2026-12-11.md): E0 difficulty -> smokes -> C1/C2 x 3 seeds -> evals.
# Run on the Kuma login node. Phase "prep": difficulty table + smokes. Phase "train" (after checking smokes): C1/C2 runs.
set -euo pipefail
PHASE=${1:?usage: submit_curriculum.sh prep|train}
B=/scratch/kuwang/CS433-Project
CU=$B/curriculum-20261211
P0=$B/p0-20261209.kSc3D5
VB=$B/vb-diagnostic-20261209.6YZFlt
HO=$B/heldout-20261210
VBTR=$B/vb-train-20261210/dataset
PY=/home/kuwang/CS433-Project/storm/.venv/bin/python
E0CK=$B/checkpoints/epoch=318-pesq=0.00.ckpt
SPLITS=$P0/code/data/splits/pvqd_chime
mkdir -p $CU/logs
COMMON="--parsable --account=cs-433 --partition=mig24gb --qos=academic --kill-on-invalid-dep=yes --exclude=kh065"
EVAL="export STORM_NATIVE_OPS=1 WANDB_MODE=disabled PYTHONPATH=$P0/eval-libs-v2"
TRAIN_ARGS="--data-dir $P0/pvqd --checkpoint $E0CK --alpha 0 --epochs 5 --batch-size 4 --lr 1e-5 --ema-decay 0.99"
HEALTHY="--healthy-data-dir $VBTR --beta 1"
CURR="--curriculum $CU/difficulty_train.csv --pacing 0.4,0.6,0.8,1.0,1.0"

train() {  # name code-dir time extra-args...
  local name=$1 code=$2 time=$3; shift 3
  sbatch $COMMON ${DEP:+--dependency=afterok:$DEP} --export=ALL,P2_CODE_DIR=$code,P2_PYTHON=$PY \
    --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=$time --job-name=p2-cu-$name \
    --output=$CU/logs/$name-%j.log $code/scripts/slurm/train.sbatch $TRAIN_ARGS --run-dir $CU/$name "$@"
}

if [ "$PHASE" = prep ]; then
# 1. E0 on PVQD train (SI-SDR/eSTOI only), then the difficulty table and its statistics.
D=$(sbatch $COMMON --gres=gpu:1 --cpus-per-task=2 --mem=8G --time=00:40:00 --job-name=p2-cu-difficulty \
  --output=$CU/logs/difficulty-%j.log --wrap "set -euo pipefail; $EVAL
$PY $VB/code/scripts/evaluate.py --split test --selection-metrics --external-test-manifest $SPLITS/pvqd_chime_train.csv \
  --data-dir $P0/pvqd/tr --checkpoint $E0CK --weights ema --out-dir $CU/e0-train
python3 $CU/code/scripts/data/make_difficulty.py $SPLITS/pvqd_chime_train.csv $CU/e0-train/*/scores.csv \
  $CU/difficulty_train.csv | tee $CU/difficulty_stats.md")
echo "difficulty $D"

# 2. Smokes. Equivalence without --curriculum: old combo code vs new code (E1 config), both unchanged but run
# through record_sampler.py so the PVQD train indices drawn can be compared file by file.
for v in old:$B/combo-20261210/code new:$CU/code; do name=eq-${v%%:*}; code=${v#*:}
  echo "$name $(sbatch $COMMON --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00 --job-name=p2-cu-$name \
    --output=$CU/logs/$name-%j.log --wrap "set -euo pipefail; umask 077
export STORM_NATIVE_OPS=1 WANDB_MODE=disabled WANDB_ERROR_REPORTING=false P2_SAMPLER_LOG=$CU/$name-sampler.txt
exec $PY $CU/code/scripts/record_sampler.py $code/scripts/train.py $TRAIN_ARGS --run-dir $CU/$name --seed 433 --smoke")"
done
DEP=$D
echo "c1-smoke $(train c1-smoke $CU/code 00:20:00 --seed 433 --smoke $CURR)"
echo "c2-smoke $(train c2-smoke $CU/code 00:20:00 --seed 433 --smoke $CURR $HEALTHY)"
exit 0
fi
DEP=
ev() {  # name after-job out-dir eval-args...
  local name=$1 after=$2 sel=$3 out=$4; shift 4
  sbatch $COMMON --dependency=afterok:$after --gres=gpu:1 --cpus-per-task=2 --mem=8G --time=00:20:00 \
    --job-name=p2-cu-$name --output=$CU/logs/$name-%j.log --wrap "set -euo pipefail; $EVAL
read CK W < <(python3 -c \"import json;d=json.load(open('$sel'));print(d['selected'],d['selected_weights'])\")
exec $PY $VB/code/scripts/evaluate.py --split test --checkpoint \$CK --weights \$W --out-dir $out $*"
}

# 3-4. Training and the evaluation chain for each run.
for m in c1 c2; do
  for s in 433 434 435; do
    extra="--seed $s $CURR"; [ $m = c2 ] && extra="$extra $HEALTHY"
    T=$(train $m-seed$s $CU/code 00:50:00 $extra)
    V=$(sbatch $COMMON --dependency=afterok:$T --export=ALL,P2_CODE_DIR=$P0/code,P2_PYTHON=$PY \
      --time=00:18:00 --job-name=p2-cu-$m-seed$s-val --output=$CU/logs/$m-seed$s-val-%j.log \
      $P0/code/scripts/slurm/evaluate.sbatch --split val --data-dir $P0/pvqd --split-dir $SPLITS \
      --checkpoint-dir $CU/$m-seed$s/checkpoints --expect-checkpoints 5 --weights both --selection-metrics \
      --baseline-summary $P0/e0-val/epoch=318-pesq=0.00/summary.json --out-dir $CU/$m-seed$s-val)
    SEL=$CU/$m-seed$s-val/selection.json
    jobs="train=$T val=$V"
    jobs="$jobs vbdev=$(ev vbdev-$m-$s $V $SEL $CU/vbdev/$m-seed$s \
      --external-test-manifest $VBTR/voicebank_demand_dev.csv --data-dir $VBTR/cv)"
    jobs="$jobs vb=$(ev vb-$m-$s $V $SEL $VB/replication-20261210/$m-seed$s \
      --external-test-manifest $VB/dataset/voicebank_demand_test.csv --data-dir $VB/dataset)"
    jobs="$jobs test=$(ev test-$m-$s $V $SEL $B/test-20261210/$m-seed$s --split-dir $SPLITS --data-dir $P0/pvqd)"
    jobs="$jobs heldout=$(ev ho-$m-$s $V $SEL $HO/results/$m-seed$s \
      --external-test-manifest $HO/dataset/heldout_libri_wham_test.csv --data-dir $HO/dataset)"
    echo "$m-seed$s $jobs"
  done
done
