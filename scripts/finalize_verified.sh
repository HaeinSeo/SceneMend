#!/usr/bin/env bash
# Wait for the coefficient sweep experiment (run_margin_sweep.sh) to finish, then run the statistical tests and fill the sweep section of the README.
# Runs immediately if it has already finished.  Usage:  bash scripts/run.sh bash scripts/finalize_verified.sh
set -u
LOG="${LOG:-outputs/logs/chain_sweep.log}"
until grep -q "done\] outputs" "$LOG" 2>/dev/null; do sleep 60; done
python scripts/53_margin_sweep.py --plot
python scripts/54_verified_statistics.py --readme
echo "[done] README updated $(date '+%F %T')"
