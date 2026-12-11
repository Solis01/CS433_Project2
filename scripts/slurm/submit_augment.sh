#!/bin/bash
# Noise augmentation extension (docs/augmentation_task_2026-12-11.md): smokes -> A1/A2 x 3 seeds -> evals.
# Run on the Kuma login node. Phase "prep": smokes. Phase "train": A1/A2 runs. Phase "long": A1-long seed 433.
set -euo pipefail
PHASE=${1:?usage: submit_augment.sh prep|train|long}
B=/scratch/kuwang/CS433-Project
CU=$B/augment-20261211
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
AUG="--data-dir $CU --train-list $CU/augment.csv --steps-per-epoch 308"

train() {  # name code-dir time extra-args...
  local name=$1 code=$2 time=$3; shift 3
  sbatch $COMMON ${DEP:+--dependency=afterok:$DEP} --export=ALL,P2_CODE_DIR=$code,P2_PYTHON=$PY \
    --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=$time --job-name=p2-au-$name \
    --output=$CU/logs/$name-%j.log $code/scripts/slurm/train.sbatch $TRAIN_ARGS --run-dir $CU/$name "$@"
}

if [ "$PHASE" = prep ]; then
# Equivalence without the new flags: curriculum code vs new code (E1 config), both run through record_sampler.py
# so the PVQD train indices drawn can be compared file by file.
for v in old:$B/curriculum-20261211/code new:$CU/code; do name=eq-${v%%:*}; code=${v#*:}
  echo "$name $(sbatch $COMMON --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00 --job-name=p2-au-$name \
    --output=$CU/logs/$name-%j.log --wrap "set -euo pipefail; umask 077
export STORM_NATIVE_OPS=1 WANDB_MODE=disabled WANDB_ERROR_REPORTING=false P2_SAMPLER_LOG=$CU/$name-sampler.txt
exec $PY $CU/code/scripts/record_sampler.py $code/scripts/train.py $TRAIN_ARGS --run-dir $CU/$name --seed 433 --smoke")"
done
echo "a1-smoke $(train a1-smoke $CU/code 00:20:00 --seed 433 --smoke $AUG)"
echo "a2-smoke $(train a2-smoke $CU/code 00:20:00 --seed 433 --smoke $AUG $HEALTHY)"
exit 0
fi
DEP=
ev() {  # name after-job out-dir eval-args...
  local name=$1 after=$2 sel=$3 out=$4; shift 4
  sbatch $COMMON --dependency=afterok:$after --gres=gpu:1 --cpus-per-task=2 --mem=8G --time=00:20:00 \
    --job-name=p2-au-$name --output=$CU/logs/$name-%j.log --wrap "set -euo pipefail; $EVAL
read CK W < <(python3 -c \"import json;d=json.load(open('$sel'));print(d['selected'],d['selected_weights'])\")
exec $PY $VB/code/scripts/evaluate.py --split test --checkpoint \$CK --weights \$W --out-dir $out $*"
}

# 3-4. Training and the evaluation chain for each run.
if [ "$PHASE" = long ]; then RUNS="a1long:433"; else RUNS="a1:433 a1:434 a1:435 a2:433 a2:434 a2:435"; fi
for r in $RUNS; do m=${r%%:*} s=${r#*:}
    extra="--seed $s $AUG"; [ $m = a2 ] && extra="$extra $HEALTHY"
    time=00:50:00; [ $m = a1long ] && { extra="--seed $s ${AUG/308/1230}"; time=03:30:00; }
    T=$(train $m-seed$s $CU/code $time $extra)
    V=$(sbatch $COMMON --dependency=afterok:$T --export=ALL,P2_CODE_DIR=$P0/code,P2_PYTHON=$PY \
      --time=00:18:00 --job-name=p2-au-$m-seed$s-val --output=$CU/logs/$m-seed$s-val-%j.log \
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
