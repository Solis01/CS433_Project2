#!/bin/bash
# Pull Kuma result files (json/csv/log/md, no checkpoints) into results/kuma/, rebuild the
# P1 validation and VoiceBank tables, and push that table back so server and local hold the same record.
# Needs an open control socket: ssh -M -S /tmp/kuma.sock -o ControlPersist=8h -fN kuwang@kuma.hpc.epfl.ch
set -euo pipefail
cd "$(dirname "$0")/../results/kuma"
HOST=kuwang@kuma.hpc.epfl.ch
REMOTE=/scratch/kuwang/CS433-Project
SSH="ssh -S /tmp/kuma.sock -o BatchMode=yes"
for batch in "$@"; do
  rsync -a -e "$SSH" --exclude=code/ --exclude=checkpoints/ --exclude=/tr/ --include="*/" \
    --include="*.json" --include="*.jsonl" --include="*.csv" --include="*.log" --include="*.md" --exclude="*" \
    "$HOST:$REMOTE/$batch/" "$batch/" || echo "skip $batch (not on server yet)"
done
mkdir -p e2b-20261210 combo-20261210 curriculum-20261211 augment-20261211
python3 ../../scripts/report_validation.py p0-20261209.kSc3D5 p1-20261210.UmLGdU e2b-20261210 combo-20261210 curriculum-20261211 augment-20261211 \
  --group "e1=E1 FT" --group "e2=E2 KD" --group "e1b=E1b L2-SP" --group "kd010=KD α=0.10" \
  --group "kd050=KD α=0.50" --group "e2b=E2b β=1" --group "e2b10=E2b β=10" --group "e2b50=E2b β=50" --group "kd010e2b=α0.10+β=1（探索）" \
  --group "c1=C1 课程 FT" --group "c2=C2 课程+β=1" \
  --group "a1=A1 FT+增强" --group "a2=A2 β=1+增强" --group "a1long=A1-long（探索）" \
  > p1-20261210.UmLGdU/validation_summary.md
python3 ../../scripts/report_voicebank.py vb-diagnostic-20261209.6YZFlt > vb-diagnostic-20261209.6YZFlt/all_methods_summary.md
if [ -d test-20261210 ] && [ "$(find test-20261210 -name scores.csv | wc -l)" -ge 18 ]; then
  python3 ../../scripts/report_test.py test-20261210 p0-20261209.kSc3D5/e0-test > test-20261210/test_summary.md
  rsync -a -e "$SSH" test-20261210/test_summary.md "$HOST:$REMOTE/test-20261210/"
fi
if [ -d heldout-20261210/results ] && [ "$(find heldout-20261210/results -name summary.json | wc -l)" -ge 22 ]; then
  python3 ../../scripts/report_voicebank.py heldout-20261210 --heldout 796 > heldout-20261210/heldout_summary.md
  rsync -a -e "$SSH" heldout-20261210/heldout_summary.md "$HOST:$REMOTE/heldout-20261210/"
fi
# C1/C2 x 3 seeds x (VB dev, VB test, PVQD test, held-out) = 24 score files
if [ "$(find curriculum-20261211/vbdev vb-diagnostic-20261209.6YZFlt/replication-20261210 test-20261210 heldout-20261210/results \
    -path '*/c[12]-seed*' -name scores.csv 2>/dev/null | wc -l)" -ge 24 ]; then
  python3 ../../scripts/report_curriculum.py > curriculum-20261211/curriculum_summary.md
  rsync -a -e "$SSH" curriculum-20261211/curriculum_summary.md "$HOST:$REMOTE/curriculum-20261211/"
fi
# A1/A2 x 3 seeds x (VB dev, VB test, PVQD test, held-out) = 24 score files
if [ "$(find augment-20261211/vbdev vb-diagnostic-20261209.6YZFlt/replication-20261210 test-20261210 heldout-20261210/results \
    -path '*/a[12]-seed*' -name scores.csv 2>/dev/null | wc -l)" -ge 24 ]; then
  python3 ../../scripts/report_augment.py > augment-20261211/augment_summary.md
  rsync -a -e "$SSH" augment-20261211/augment_summary.md "$HOST:$REMOTE/augment-20261211/"
fi
rsync -a -e "$SSH" p1-20261210.UmLGdU/validation_summary.md "$HOST:$REMOTE/p1-20261210.UmLGdU/"
rsync -a -e "$SSH" vb-diagnostic-20261209.6YZFlt/all_methods_summary.md "$HOST:$REMOTE/vb-diagnostic-20261209.6YZFlt/"
echo "synced: $* ; table: results/kuma/p1-20261210.UmLGdU/validation_summary.md"
