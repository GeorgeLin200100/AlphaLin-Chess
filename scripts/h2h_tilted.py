"""带倾斜的开局互下：让黑方少一个炮开局，每局都明确有"该赢的一方"。

均势开局下同源网络互下有六成多是和棋，分胜负的局太少，配对检验没有分辨力。
倾斜开局让每局都朝一个方向走，和棋率会明显下降；两份权重轮流执强方，
倾斜本身带来的偏差在配对里相互抵消，剩下的是真差异。

用法:
  POL_H1=512 POL_H2=512 .venv/bin/python scripts/h2h_tilted.py \
      --a runs/mb1/model.npz --b runs/wide/model.npz --out reports/h2h_tilt_mb1.jsonl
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

from mcts import search, NO_CAPTURE_DRAW    # noqa: E402
from nn import Net                          # noqa: E402
from xiangqi import (Board, START_FEN, adjudicate, is_repetition,  # noqa: E402
                     RED, BLACK)

# 黑方少一个炮（把 "1c5c1" 的右炮去掉，行宽仍是 9），红方先天多半子
TILTED = "rnbakabnr/9/1c7/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w"
N_OPENINGS = 20


def make_positions(n=N_OPENINGS, plies=2):
    """每个开局 = 倾斜起始局面 + 几手安静的随机着法，保证彼此不同。"""
    outs = []
    for i in range(n):
        rng = random.Random(4000 + i)
        b = Board(TILTED)
        for _ in range(plies):
            cand = [(f, t) for f, t in b.legal_moves() if b.sq[t] is None]
            if not cand:
                break
            b.make(*cand[rng.randrange(len(cand))])
        outs.append(b)
    return outs


def pick(board, net, sims):
    visits, _ = search(board, net, sims=sims, safety=True, use_q=True)
    if not visits:
        return None
    return max(visits.items(), key=lambda kv: kv[1])[0]


def play(net_a, net_b, start, a_side, sims, max_ply):
    b = start.copy()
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
    ap.add_argument("--sims", type=int, default=240)
    ap.add_argument("--max-ply", type=int, default=160)
    ap.add_argument("--openings-count", type=int, default=20)
    args = ap.parse_args()

    net_a = Net.load(args.a)
    net_b = Net.load(args.b)
    starts = make_positions(args.openings_count)
    rows, t0 = [], time.time()
    for oi, start in enumerate(starts):
        for a_side in (RED, BLACK):
            res = play(net_a, net_b, start, a_side, args.sims, args.max_ply)
            rows.append({"o": oi, "a_side": a_side, "res": res})
        if (oi + 1) % 5 == 0:
            print(f"  {oi + 1}/{len(starts)} 个开局，{len(rows)} 局，"
                  f"{time.time() - t0:.0f}s", flush=True)

    w = sum(1 for r in rows if r["res"] == r["a_side"])
    d = sum(1 for r in rows if r["res"] == 0)
    n = len(rows)
    out = {"a": args.a, "b": args.b, "t": time.strftime("%H:%M:%S"), "games": n,
           "a_win": w, "draw": d, "a_loss": n - w - d,
           "a_score": round((w + 0.5 * d) / n, 4), "draw_rate": round(d / n, 4),
           "minutes": round((time.time() - t0) / 60, 1), "per_game": rows}
    with open(args.out, "a") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"A 胜/和/负 {w}/{d}/{n - w - d}  得分 {out['a_score']:.4f}  "
          f"和棋 {out['draw_rate']:.1%}  ({out['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
