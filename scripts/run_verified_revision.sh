#!/usr/bin/env bash
# Run the full independent-view verification experiment (48) in sequence. The adaptive coefficient k is read from the value scripts/50 selected on development scenes.
# Usage:  bash scripts/run.sh bash scripts/run_verified_revision.sh
set -u
OUT="${OUT:-outputs/verified_revision_v2_20261209}"
K="$(python -c "import json; print(json.load(open('outputs/verified_revision_20261126/tune/selected.json'))['selected_k'])")"
echo "adaptive k = $K"
mkdir -p "$OUT"

run() {  # run <dataset> <scenes> <seeds> [extra args]
    local ds="$1" scenes="$2" seeds="$3"; shift 3
    python scripts/48_verified_revision.py --dataset "$ds" --scenes "$scenes" --seeds "$seeds" \
        --adaptive-k "$K" --out "$OUT" "$@" > "$OUT/$ds.log" 2>&1 || echo "[failed] $ds (log: $OUT/$ds.log)"
    echo "[finished] $ds"
}

# static scenes
run 7scenes pumpkin,redkitchen,stairs 0,1,2
run nrgbd breakfast_room,green_room,complete_kitchen,grey_white_room,morning_apartment,thin_geometry 0,1,2
run scannetpp 036bce3393,076c822ecc,079a326597,07f5b601ee,e01b287af5,5dd2b849be 0,1 --stop 900
run ycb_multitrack YCBMultiTrack-Sim/env0_019_pitcher_base,YCBMultiTrack-Sim/env1_004_sugar_box 0,1

# scenes with moving people: real changes occur between re-observations, so URR has a different meaning
run tum rgbd_dataset_freiburg3_sitting_xyz,rgbd_dataset_freiburg3_sitting_halfsphere 0,1
run bonn rgbd_bonn_placing_obstructing_box,rgbd_bonn_removing_obstructing_box 0,1
echo "[done] $OUT"
