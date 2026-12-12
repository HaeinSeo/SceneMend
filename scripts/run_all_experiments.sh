#!/usr/bin/env bash
# Full experiment reproduction script (sequential). Usage: bash scripts/run_all_experiments.sh [stage...]
# If no stage is given, all stages run. About 3-4 hours total on 12GB VRAM.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R="bash scripts/run.sh python"
STAGES="${@:-env data recon vggt bench train baselines learned ablation multi vggtobs real gaussian report}"
for s in $STAGES; do
  echo "================ $s ================"
  case $s in
    env)       $R scripts/00_check_env.py ;;
    data)      $R scripts/01_inspect_datasets.py ;;
    recon)     $R scripts/02_reconstruct_rgbd.py --dataset 7scenes --sequence chess/seq-01
               $R scripts/02_reconstruct_rgbd.py --dataset tum --sequence rgbd_dataset_freiburg3_sitting_xyz
               $R scripts/02_reconstruct_rgbd.py --dataset nrgbd --sequence breakfast_room ;;
    vggt)      $R scripts/03_run_vggt.py --dataset 7scenes --sequence chess/seq-01 --num-frames 16
               $R scripts/03_run_vggt.py --dataset nrgbd --sequence breakfast_room --num-frames 16
               $R scripts/03_run_vggt.py --dataset tum --sequence rgbd_dataset_freiburg3_sitting_xyz --num-frames 16
               $R scripts/03_run_vggt.py --dataset kitti --sequence 00 --num-frames 12 --span 60
               $R scripts/03_run_vggt.py --dataset dl3dv --sequence "$($R -c 'from scenemend.datasets import DATASETS; from scenemend.utils.config import load_config; print(DATASETS["dl3dv"].list_sequences(load_config().data_root)[0])')" --num-frames 12 --span 120 ;;
    bench)     $R scripts/04_build_benchmark.py --dataset 7scenes --scene pumpkin
               for t in stale missing object_move drift occlusion; do $R scripts/05_demo_repair.py --dataset 7scenes --scene redkitchen --type $t; done
               $R scripts/05_demo_repair.py --dataset nrgbd --scene breakfast_room --type object_move ;;
    train)     $R scripts/06_train_networks.py ;;
    baselines) $R scripts/07_run_benchmark.py --suite baselines ;;
    learned)   $R scripts/07_run_benchmark.py --suite baselines_learned ;;
    ablation)  for a in evidence threshold preservation coherence; do $R scripts/07_run_benchmark.py --suite ablation_$a --severities 2; done ;;
    multi)     $R scripts/07_run_benchmark.py --suite multi_dataset --severities 2 ;;
    vggtobs)   $R scripts/08_vggt_observation.py --dataset nrgbd --scene breakfast_room
               $R scripts/08_vggt_observation.py --dataset 7scenes --scene pumpkin ;;
    real)      for q in rgbd_bonn_removing_obstructing_box rgbd_bonn_placing_obstructing_box rgbd_bonn_moving_obstructing_box; do $R scripts/10_real_change.py --dataset bonn --sequence $q; done
               $R scripts/10_real_change.py --dataset tum --sequence rgbd_dataset_freiburg3_walking_static --before 0.0,0.2 --after 0.8,1.0 ;;
    gaussian)  $R scripts/09_gaussian_repair.py ;;
    report)    $R scripts/11_make_report.py
               $R scripts/12_export_interactive.py --dataset 7scenes --scene redkitchen --type stale ;;
    *) echo "unknown stage: $s"; exit 1 ;;
  esac
done
