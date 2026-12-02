#!/bin/bash
# ab3 的训练后评估：三组对照，同一批固定开局、各 10 局。
# 用法: bash scripts/ab_eval.sh [权重目录名，默认 ab3]
set -u
cd "$(dirname "$0")/.." || exit 1
CKPT=${1:-ab3}
export CSEARCH=1 NET=conv CONV_CH=32 CONV_BLOCKS=3
export AB_LIB=/root/xiangqi-c/libxq_ab2.so

{
  echo "== [$CKPT] 混合评估（网络内部 + 手工叶子），无将军延伸 =="
  AB_EXT=0 AB_NET=2 AB_LIMIT=100000 .venv/bin/python -u scripts/ab_bench.py runs/$CKPT/model.npz engine

  echo "== [$CKPT] 混合评估 + 将军延伸 =="
  AB_EXT=1 AB_NET=2 AB_LIMIT=100000 .venv/bin/python -u scripts/ab_bench.py runs/$CKPT/model.npz engine

  echo "== [$CKPT] 纯手工 + 将军延伸 =="
  AB_EXT=1 AB_NET=0 AB_LIMIT=100000 .venv/bin/python -u scripts/ab_bench.py runs/$CKPT/model.npz engine

  echo "== [ks2 基线] 混合评估，无将军延伸 =="
  AB_EXT=0 AB_NET=2 AB_LIMIT=100000 .venv/bin/python -u scripts/ab_bench.py runs/ks2/model.npz engine
} 2>&1 | tee "logs/ab_eval_${CKPT}.log"
