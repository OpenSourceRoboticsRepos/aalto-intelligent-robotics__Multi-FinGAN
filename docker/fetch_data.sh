#!/usr/bin/env bash
# Download the Multi-FinGAN data from Google Drive (public links of data/download_*_data.sh):
#   ycb_meshes.zip (490 MB), egad_validation_meshes.zip (7 MB),
#   graspit_training_grasps.zip (4 MB), graspit_test_grasps_simulated_annealing.zip (0.4 MB).
# The upstream scripts use the old "uc?export=download" URL, which now returns an HTML
# "virus scan" page instead of the zip for large files; drive.usercontent with confirm=t works.
set -euo pipefail
DEST="${1:-data}"
fetch() {
    local id="$1" out="$2" zip
    zip="$(mktemp --suffix=.zip)"
    mkdir -p "${out}"
    curl -fsSL "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t" -o "${zip}"
    unzip -n -q "${zip}" -d "${out}"
    rm -f "${zip}"
}
fetch 1nPV-L2oG0g4h1lJ5hszsGpRCul1BcwTU "${DEST}/meshes"
fetch 1eQnMYiOJk1I26L6arWKYvINiInh3EyIe "${DEST}/meshes"
fetch 1X2jwA7wCDVb4J9r-HZWXtRBKD7fa2sOO "${DEST}/train_data"
fetch 1bqhKCOdtxqrsRjJ6bvI5E3MF6NUx00Li "${DEST}/test_data"
echo "[fetch] YCB meshes: $(find "${DEST}/meshes" -name textured_simplified.obj | wc -l)," \
     "EGAD! meshes: $(find "${DEST}/meshes" -name '*_simplified.ply' | wc -l)," \
     "training grasps: $(find "${DEST}/train_data" -name 'obj_*' | wc -l)"
