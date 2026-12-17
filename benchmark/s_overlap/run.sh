#!/bin/bash
# Runs the s-overlap benchmark: SYgraph (count, scc, sbfs, build), the 64-thread CPU baseline (count, scc) and cuSPARSE
# SpGEMM (count) on every .hgr file of $DATA for each s, and writes dataset,s,impl,algo,result,ms rows to $OUT.
# Usage: DATA=dir [BUILD=build] [OUT=s_overlap.csv] [S="1 2 4 8"] [REPS=5] benchmark/s_overlap/run.sh
set -u
here=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD:-$here/../../build}
OUT=${OUT:-s_overlap.csv}
S=${S:-"1 2 4 8"}
REPS=${REPS:-5}
TIMEOUT=${TIMEOUT:-900}
echo "dataset,s,impl,algo,result,ms" > "$OUT"
for file in "$DATA"/*.hgr "$DATA"/*.bin; do
  [ -e "$file" ] || continue
  g=$(basename "${file%.*}")
  for s in $S; do
    for a in count scc sbfs build; do
      o=$(timeout "$TIMEOUT" "$BUILD/bin/s_line" "$file" -s "$s" --algo "$a" -r "$REPS" 2>&1)
      res=$(echo "$o" | grep -oE "(s-line edges|s-components|reached hyperedges): [0-9]+" | grep -oE "[0-9]+$")
      ms=$(echo "$o" | grep -oE "Median time: [0-9.]+" | awk '{print $3}')
      echo "$g,$s,sygraph,$a,${res:-FAIL},$ms" >> "$OUT"
    done
    for a in count scc; do
      o=$(timeout "$TIMEOUT" "$here/cpu_sline" "$file" "$s" "$a" 3 2>&1)
      res=$(echo "$o" | grep -oE 'result=[0-9]+' | cut -d= -f2)
      echo "$g,$s,cpu64,$a,${res:-FAIL},$(echo "$o" | grep -oE 'median_ms=[0-9.]+' | cut -d= -f2)" >> "$OUT"
    done
    o=$(timeout "$TIMEOUT" "$here/spgemm_sline" "$file" "$s" 3 2>&1)
    res=$(echo "$o" | grep -oE 'result=[0-9]+' | cut -d= -f2)
    echo "$g,$s,cusparse,count,${res:-FAIL},$(echo "$o" | grep -oE 'median_ms=[0-9.]+' | cut -d= -f2)" >> "$OUT"
  done
done
