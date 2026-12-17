#!/usr/bin/env bash
# Multi-FinGAN demo: train (short schedule by default), then run the paper's simulation
# experiment (Section V-B, Table I) with test.py for the trained model and for the released
# GraspIt! grasps, and summarise the top-10 epsilon quality / interpenetration / timing.
# Environment: EPOCHS_NO_DECAY (default 10), EPOCHS_DECAY (default 5; paper 400+400),
# BATCH_SIZE (50; paper 100, which runs out of memory on a 16 GB GPU), NUM_GRASPS (110), NUM_VIEWS (1; paper 5), TEST_SETS ("egad"; also "ycb"),
# SEED (1), OUT_DIR (default: a new temporary directory), TRAIN_ARGS (extra train.py flags).
set -euo pipefail
cd "${MFG_ROOT:-/mfg}"
OUT="${OUT_DIR:-$(mktemp -d)}"
E1="${EPOCHS_NO_DECAY:-10}"
E2="${EPOCHS_DECAY:-5}"
SETS="${TEST_SETS:-egad}"
NG="${NUM_GRASPS:-110}"
mkdir -p "${OUT}/checkpoints" "${OUT}/results"
echo "[demo] training ${E1}+${E2} epochs, batch ${BATCH_SIZE:-50}, output in ${OUT}"
# shellcheck disable=SC2086
python docker/run_upstream.py train.py --pregenerate_data --manual_seed "${SEED:-1}" \
    --batch_size "${BATCH_SIZE:-50}" --nepochs_no_decay "${E1}" --nepochs_decay "${E2}" \
    --checkpoints_dir "${OUT}/checkpoints" ${TRAIN_ARGS:-}
RUN_DIR="$(find "${OUT}/checkpoints" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
echo "[demo] trained model in ${RUN_DIR}"
for s in ${SETS}; do
    echo "[demo] GraspIt! baseline grasps, ${s}"
    python docker/run_upstream.py test.py --graspit --test_set "${s}" --save_folder "${OUT}/results/"
    echo "[demo] Multi-FinGAN, ${s}: ${NUM_VIEWS:-1} viewpoints x ${NG} grasps per object"
    python docker/run_upstream.py test.py --test_set "${s}" --checkpoint_dir_load "${RUN_DIR}/" \
        --num_grasps_to_sample "${NG}" --num_viewpoints_per_object_test "${NUM_VIEWS:-1}" \
        --save_folder "${OUT}/results/" --n_threads_test 0
done
# shellcheck disable=SC2086
python docker/summarize.py "${OUT}/results" --sets ${SETS} --num_grasps "${NG}" | tee "${OUT}/summary.txt"
if grep -q "multifin_gan" "${OUT}/summary.txt" && ! grep -q "missing" "${OUT}/summary.txt" \
    && ! grep -q "multifin_gan.*avg epsilon 0.000" "${OUT}/summary.txt"; then
    echo "[demo] RESULT: PASS"
else
    echo "[demo] RESULT: FAIL"
    exit 1
fi
