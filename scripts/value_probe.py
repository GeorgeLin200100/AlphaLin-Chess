"""价值头探针：把搜索叶子上的网络价值换成三行的子力函数，看棋力掉不掉。

如果换掉之后对贪心的得分没变，说明网络的价值头对搜索毫无贡献，
训练再久也白搭，问题在"教"而不在"练"。

做法：monkeypatch mcts.expand，把非终局节点的返回值替换成 tanh(子力差/10)，
其余（策略先验、安全过滤、叶子吃子修正全部不动）保持原样。

用法:
  POL_H1=512 POL_H2=512 .venv/bin/python scripts/value_probe.py --ckpt runs/wide/model.npz --games 40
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

from xiangqi import PIECE_VALUE, RED  # noqa: E402


def material_value(board):
    d = 0.0
    for p in board.sq:
        if p:
            d += PIECE_VALUE[p[0]] if p[1] == RED else -PIECE_VALUE[p[0]]
    return float(np.tanh(d / 10.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/wide/model.npz")
    ap.add_argument("--openings", default="runs/main/openings.json")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--sims", type=int, default=240)
    ap.add_argument("--mode", choices=["net", "material"], default="material")
    ap.add_argument("--out", default="reports/value_probe.jsonl")
    args = ap.parse_args()

    from nn import Net            # noqa: E402
    import mcts                   # noqa: E402
    from evaluate import play_game  # noqa: E402

    if args.mode == "material":
        orig_expand = mcts.expand

        def patched(node, board, net, use_q=False):
            v = orig_expand(node, board, net, use_q)
            if node.children:                  # 非终局节点，用子力函数顶替
                v = material_value(board)
            return v

        mcts.expand = patched

    net = Net.load(args.ckpt)
    lines = json.load(open(args.openings))["lines"]
    n_lines = min(len(lines), max(1, args.games // 2))
    w = d = l = 0
    t0 = time.time()
    for oi, line in enumerate(lines[:n_lines]):
        moves = [tuple(m) for m in line]
        for side in (RED, -RED):
            rng = random.Random(1013 * oi + (0 if side == RED else 1) + 7)
            res = play_game(net, "greedy", args.sims, side, rng,
                            start_moves=moves, use_q=True)
            if res == 0:
                d += 1
            elif res == side:
                w += 1
            else:
                l += 1
    n = w + d + l
    out = {"ckpt": args.ckpt, "mode": args.mode, "games": n, "win": w, "draw": d,
           "loss": l, "score": round((w + 0.5 * d) / n, 4),
           "minutes": round((time.time() - t0) / 60, 1),
           "t": time.strftime("%H:%M:%S")}
    with open(args.out, "a") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"[{args.mode}] {w}胜 {d}和 {l}负  得分 {out['score']:.4f}  "
          f"({out['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
