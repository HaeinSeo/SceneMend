#!/usr/bin/env bash
# Run the acceptance threshold coefficient sweep (53) on every dataset in turn and plot the figure.
# Usage:  bash scripts/run.sh bash scripts/run_margin_sweep.sh
set -u
OUT="${OUT:-outputs/verified_revision_v2_20261209/sweep}"
mkdir -p "$OUT"

run() {  # run <dataset> <scenes> [extra args]
    local ds="$1" scenes="$2"; shift 2
    python scripts/53_margin_sweep.py --dataset "$ds" --scenes "$scenes" --out "$OUT" "$@" > "$OUT/$ds.log" 2>&1 || echo "[failed] $ds (log: $OUT/$ds.log)"
    echo "[finished] $ds"
}

run 7scenes pumpkin,redkitchen,stairs
run scannetpp 036bce3393,076c822ecc,079a326597,07f5b601ee,e01b287af5,5dd2b849be --stop 900
run ycb_multitrack YCBMultiTrack-Sim/env0_019_pitcher_base,YCBMultiTrack-Sim/env1_004_sugar_box
run tum rgbd_dataset_freiburg3_sitting_xyz,rgbd_dataset_freiburg3_sitting_halfsphere
run bonn rgbd_bonn_placing_obstructing_box,rgbd_bonn_removing_obstructing_box
run nrgbd breakfast_room,green_room,complete_kitchen,grey_white_room,morning_apartment,thin_geometry
python scripts/53_margin_sweep.py --plot --out "$OUT"
echo "[done] $OUT"
