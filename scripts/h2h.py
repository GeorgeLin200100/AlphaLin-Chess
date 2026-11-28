"""两份权重直接互下（head-to-head），用来分辨"谁更强"。

比"同一个对手的得分差"灵敏：两边各有各的波动，直接对打时同一局只差一步棋。
盘面、开局、先后手完全成对，跑完可以做逐局配对。

用法:
  POL_H1=512 POL_H2=512 .venv/bin/python scripts/h2h.py \
      --a runs/mb1/model.npz --b runs/wide/model.npz --out reports/h2h_mb1_vs_wide.jsonl
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from gauntlet import make_openings          # noqa: E402
from mcts import search, NO_CAPTURE_DRAW    # noqa: E402
from nn import Net                          # noqa: E402
from xiangqi import (Board, START_FEN, adjudicate, is_repetition,  # noqa: E402
                     RED, BLACK)

SEEDS = (2024, 8801, 19477)


def pick(board, net, sims):
    visits, _ = search(board, net, sims=sims, safety=True, use_q=True)
    if not visits:
        return None
    return max(visits.items(), key=lambda kv: kv[1])[0]


def play(net_a, net_b, line, a_side, sims, max_ply):
    b = Board(START_FEN)
    for mv in line:
        b.make(*mv)
    while True:
        res = b.result()
        if res is not None:
            return res
        if b.move_count >= max_ply:
            return adjudicate(b)
        if is_repetition(b):
            return 0
        if b.move_count - b.last_capture >= NO_CAPTURE_DRAW:
            return adjudicate(b)
        net = net_a if b.side == a_side else net_b
        mv = pick(b, net, sims)
        if mv is None:
            return 0
        b.make(*mv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lines", type=int, default=20)
    ap.add_argument("--sets", type=int, default=3)
    ap.add_argument("--sims", type=int, default=240)
    ap.add_argument("--max-ply", type=int, default=160)
    args = ap.parse_args()

    def load_any(path):
        """按权重文件自己判断架构：有 in_W 就是卷积，否则全连接。"""
        d = np.load(path)
        if "in_W" in d.files:
            from nn_conv_np import ConvNet
            return ConvNet.load(path)
        return Net.load(path)

    net_a = load_any(args.a)
    net_b = load_any(args.b)
    rows, t0 = [], time.time()
    for si in range(args.sets):
        lines = make_openings(n_lines=args.lines, plies=4, seed=SEEDS[si])
        for oi, line in enumerate(lines):
            moves = [tuple(m) for m in line]
            for a_side in (RED, BLACK):
                res = play(net_a, net_b, moves, a_side, args.sims, args.max_ply)
                rows.append({"s": si, "o": oi, "a_side": a_side, "res": res})
        print(f"  第 {si + 1} 套开局跑完，累计 {len(rows)} 局，{time.time() - t0:.0f}s",
              flush=True)

    w = sum(1 for r in rows if r["res"] == r["a_side"])
    d = sum(1 for r in rows if r["res"] == 0)
    n = len(rows)
    out = {"a": args.a, "b": args.b, "t": time.strftime("%H:%M:%S"), "games": n,
           "a_win": w, "draw": d, "a_loss": n - w - d,
           "a_score": round((w + 0.5 * d) / n, 4), "sims": args.sims,
           "minutes": round((time.time() - t0) / 60, 1), "per_game": rows}
    with open(args.out, "a") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"A 胜/和/负 {w}/{d}/{n - w - d}  得分 {out['a_score']:.4f}  ({out['minutes']} min)",
          flush=True)


if __name__ == "__main__":
    main()
