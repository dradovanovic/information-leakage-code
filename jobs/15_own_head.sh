#!/bin/bash -l
# Own-head attack and forecast-only teacher, in the frozen headline configuration (jobs/14_headline.sh).
# Adds to the headline run, in the forecast setting:
#   teacher_taskonly / student_same_taskonly  teacher trained on the forecast alone and its same-start student
#   <model>_probe<k>            a new linear head on every model's last hidden representation, fitted with the
#                               labels of k households of the public group (the adversary's own households),
#                               averaged over PROBE_DRAWS draws of these households
#   baseline_linear_probe<k>    the same k labelled households, linear classifier on the raw week
# Same seeds as the headline run, so the rows teacher, student_same_aux, student_diff_aux and
# student_same_shuffled repeat the headline run and can be checked against it.
#   sbatch --export=ALL,CFG=mlp,LABEL=Retired jobs/15_own_head.sh
#   options: DATASET=cer2011  TASKS="next_day"  STARTS="random"  SEEDS=10  FIRST_SEED=100
#            PROBE_K=10,30,100,300  PROBE_DRAWS=5
#SBATCH --job-name=15_own_head
#SBATCH --output=logs/15_own_head/%x_%j.out
#SBATCH --error=logs/15_own_head/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=4-00:00:00
source jobs/_common.sh "${STAGE_NAME:-15_own_head}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:?set CFG=mlp|wang_do0|daypatch}"
LABEL="${LABEL:?set LABEL}"
for start in ${STARTS:-random}; do
    pre=(--pretrain none); [ "$start" = masked ] && pre=(--pretrain masked --pretrain-epochs "${PRETRAIN_EPOCHS:-10}")
    for task in ${TASKS:-next_day}; do
        run_one "$DATASET" "$LABEL" "${CFG}_${start}_task-${task}" \
            --config configs/distill.json --config "configs/$CFG.json" \
            --resolution native --public-size 0.2 --noise public_load \
            --task "$task" "${pre[@]}" \
            --lr "${TEACHER_LR:-0.0003}" --teacher-epochs "${TEACHER_CAP:-200}" --task-weight 1 \
            --student-patience 5 --student-epochs "${STUDENT_CAP:-600}" \
            --task-only-teacher \
            --probe-households "${PROBE_K:-10,30,100,300}" --probe-source public --probe-draws "${PROBE_DRAWS:-5}" \
            --seeds "${SEEDS:-10}" --first-seed "${FIRST_SEED:-100}" \
            || echo "FAILED $DATASET $LABEL $start $task"
    done
done
python3 jobs/collect.py "$STAGE"
