#!/bin/bash -l
# Positioning pilot: who distils, the recipient (A) or the owner (B)? Frozen headline configuration
# (jobs/14_headline.sh, jobs/15_own_head.sh), forecast setting, new seeds from 200.
#   A1  --probe-forecast    few-label classifier directly on the teacher's forecasts, no student
#   B1  --owner-students    students distilled on the owner's own training households
#   B2  --suppress-teacher  attribute suppressed in the teacher first (maximum entropy), then distilled
#   mlp only: --start-noise shared start mixed with an independent start in steps
# All rows of stage 15 (teacher, students, controls, untrained reference, own head) are produced as well.
#   sbatch --export=ALL,CFG=mlp,LABEL=Retired jobs/16_positioning.sh
#   options: DATASET=cer2011  TASK=next_day  SEEDS=5  FIRST_SEED=200  PROBE_K=30,300  PROBE_DRAWS=5
#            START_NOISE=0.25,0.5,0.75 (mlp)
#SBATCH --job-name=16_positioning
#SBATCH --output=logs/16_positioning/%x_%j.out
#SBATCH --error=logs/16_positioning/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=4-00:00:00
source jobs/_common.sh "${STAGE_NAME:-16_positioning}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:?set CFG=mlp|daypatch}"
LABEL="${LABEL:?set LABEL}"
TASK="${TASK:-next_day}"
extra=(); [ "$CFG" = mlp ] && extra=(--start-noise "${START_NOISE:-0.25,0.5,0.75}")
run_one "$DATASET" "$LABEL" "${CFG}_random_task-${TASK}" \
    --config configs/distill.json --config "configs/$CFG.json" \
    --resolution native --public-size 0.2 --n-noise 100000000 --noise public_load \
    --task "$TASK" --pretrain none \
    --lr 0.0003 --teacher-epochs 200 --task-weight 1 \
    --student-patience 5 --student-epochs 600 \
    --task-only-teacher \
    --probe-households "${PROBE_K:-30,300}" --probe-source public --probe-draws "${PROBE_DRAWS:-5}" \
    --probe-forecast --owner-students --suppress-teacher "${extra[@]}" \
    --seeds "${SEEDS:-5}" --first-seed "${FIRST_SEED:-200}"
python3 jobs/collect.py "$STAGE"
