#!/usr/bin/env bash
# Build the figures of the independent-view verification experiment, one scene per dataset (quantitative curves cover all datasets).
# Usage:  bash scripts/run.sh bash scripts/run_verified_figures.sh
set -u
RUNS="${RUNS:-outputs/verified_revision_v2_20261209}"
K="$(python -c "import json; print(json.load(open('outputs/verified_revision_20261126/tune/selected.json'))['selected_k'])")"

python scripts/49_verified_revision_figures.py --runs "$RUNS" --no-3d

panel() {  # panel <dataset> <scene> <type> [extra args]
    local ds="$1" scene="$2" type="$3"; shift 3
    python scripts/49_verified_revision_figures.py --runs "$RUNS" --no-curves --adaptive-k "$K" \
        --dataset "$ds" --scene "$scene" --type "$type" "$@" || echo "[failed] $ds $scene"
}

python scripts/51_dataset_gallery.py

panel nrgbd breakfast_room stale
panel nrgbd green_room drift
panel 7scenes pumpkin stale
panel 7scenes redkitchen incorrect_depth
panel scannetpp 036bce3393 stale --stop 900
panel scannetpp 07f5b601ee drift --stop 900
panel ycb_multitrack YCBMultiTrack-Sim/env0_019_pitcher_base stale
panel tum rgbd_dataset_freiburg3_sitting_xyz stale
panel bonn rgbd_bonn_placing_obstructing_box stale
echo "[done] $RUNS/figures"
