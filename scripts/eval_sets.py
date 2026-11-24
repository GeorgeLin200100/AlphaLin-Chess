"""换个更宽的尺子给 checkpoint 打分：3 套开局集 × 20 条 × 红黑各一局 = 120 局。

原来的尺子是 20 条固定开局、40 局，±0.08 的分辨率，相邻 checkpoint 能晃 0.2，
分不清是尺子窄还是棋力真变。这里把局数翻三倍，分辨率压到 ±0.045。

用法:
  POL_H1=512 POL_H2=512 .venv/bin/python scripts/eval_sets.py \
      --ckpt runs/mb1/model.npz --out reports/eval_mb1.jsonl
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from gauntlet import make_openings          # noqa: E402
from evaluate import play_game              # noqa: E402
from nn import Net                          # noqa: E402
from xiangqi import RED, BLACK              # noqa: E402

SEEDS = (2024, 8801, 19477)                  # 第一套就是现在用的那 20 条


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lines", type=int, default=20)
    ap.add_argument("--plies", type=int, default=4)
    ap.add_argument("--sims", type=int, default=240)
    ap.add_argument("--max-ply", type=int, default=160)
    ap.add_argument("--sets", type=int, default=3)
    args = ap.parse_args()

    net = Net.load(args.ckpt)
    all_rows = []
    t0 = time.time()
    for si in range(args.sets):
        lines = make_openings(n_lines=args.lines, plies=args.plies, seed=SEEDS[si])
        for oi, line in enumerate(lines):
            moves = [tuple(m) for m in line]
            for side in (RED, BLACK):
                rng = random.Random(1013 * oi + (0 if side == RED else 1) + 7)
                res = play_game(net, "greedy", args.sims, side, rng,
                                max_ply=args.max_ply, start_moves=moves, use_q=True)
                all_rows.append({"s": si, "o": oi, "side": side, "res": res})
        print(f"  第 {si + 1} 套开局跑完，累计 {len(all_rows)} 局，"
              f"{time.time() - t0:.0f}s", flush=True)

    w = sum(1 for r in all_rows if r["res"] == r["side"])
    d = sum(1 for r in all_rows if r["res"] == 0)
    n = len(all_rows)
    row = {"ckpt": args.ckpt, "t": time.strftime("%H:%M:%S"), "games": n,
           "win": w, "draw": d, "loss": n - w - d,
           "score": round((w + 0.5 * d) / n, 4), "sims": args.sims,
           "minutes": round((time.time() - t0) / 60, 1), "per_game": all_rows}
    with open(args.out, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{args.ckpt}: {w}胜 {d}和 {n - w - d}负  得分 {row['score']:.4f}  "
          f"({row['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
