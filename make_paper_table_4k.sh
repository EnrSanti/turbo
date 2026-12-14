#!/usr/bin/env bash
# Per-instance paper table for the 4k split (-subfactor 18 -> 4096 subproblems on 216 A100 blocks),
# same layout as tables/mznc2024_T2000_sub30_each.tex (8192 subproblems).
#
# usage: ./make_paper_table_4k.sh [MODE] [NORESTART_DIR]
#   MODE           restart_each (default) | restart5 | restart10
#   NORESTART_DIR  default logs/mznc2024_5514817 (the no-restart job submitted with 5514818);
#                  alternative: logs/baseline/norestart_2000s_sub18_job5552151 (baseline used in tbl_5_sec)
#
# Restart runs used (all T=2000 s, -subfactor 18):
#   restart_each  logs/mznc2024_5514818
#   restart5      logs/restart5_2000s_sub18_job5552151
#   restart10     logs/restart10_2000s_sub18_job5552151
# Output: tables/mznc2024_T2000_sub18_<mode>.{tex,csv}
set -euo pipefail
cd "$(dirname "$0")"

MODE=${1:-restart_each}
NR_DIR=${2:-logs/mznc2024_5514817}

case "$MODE" in
  restart_each) R_DIR=logs/mznc2024_5514818 ;;
  restart5)     R_DIR=logs/restart5_2000s_sub18_job5552151 ;;
  restart10)    R_DIR=logs/restart10_2000s_sub18_job5552151 ;;
  *) echo "unknown mode '$MODE' (restart_each|restart5|restart10)" >&2; exit 1 ;;
esac

for d in "$NR_DIR" "$R_DIR"; do
  [ -d "$d" ] || { echo "missing folder $d" >&2; exit 1; }
done

case "$MODE" in restart_each) TAG=each ;; *) TAG=${MODE#restart}; TAG=r$TAG ;; esac
OUT=tables/mznc2024_T2000_sub18_${TAG}
mkdir -p tables

python3 make_paper_table.py "$NR_DIR" "$R_DIR" "$OUT" --T 2000 --mode "$MODE"
echo "written $OUT.tex and $OUT.csv"
