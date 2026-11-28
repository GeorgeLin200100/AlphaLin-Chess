#!/usr/bin/env python3
"""现场抽两局：用指定权重对贪心下一步，把过程和关键段落摆出来看。

和训练用的规则完全一致（含 CONTEMPT / NO_REPEAT_PLIES 等环境变量），
所以看到的棋就是它现在真实的棋。
"""
import argparse
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import numpy as np                                     # noqa: E402
from xiangqi import (Board, START_FEN, RED, BLACK, material_diff,   # noqa: E402
                     repetition_verdict, TYPE_CHARS)
from nn import Net                                     # noqa: E402
from evaluate import greedy_move, move_to_iccs         # noqa: E402
from mcts import (search, NO_CAPTURE_DRAW, MAX_PLY, RESIGN_LEAD,    # noqa: E402
                  REP_DRAW_MIN_GAP, CONTEMPT)
from gauntlet import make_openings                      # noqa: E402


def play(net, opening, net_side, sims, max_ply, rng):
    b = Board(START_FEN)
    for mv in opening:
        b.make(*mv)
    trace, iccs = [], []
    while True:
        r = b.result()
        if r is not None:
            return r, "将死", trace, iccs
        if b.move_count >= max_ply:
            return 0, f"撞上限 {max_ply}", trace, iccs
        rep = repetition_verdict(b, min_gap_for_draw=REP_DRAW_MIN_GAP)
        if rep is not None:
            return rep, ("双方重复" if rep == 0 else "单方重复判负"), trace, iccs
        if b.move_count - b.last_capture >= NO_CAPTURE_DRAW:
            return 0, f"无吃子 {NO_CAPTURE_DRAW} 手", trace, iccs
        if b.side == net_side:
            v, _ = search(b, net, sims=sims, safety=True, use_q=True)
            if not v:
                return 0, "搜索判终局", trace, iccs
            mv = max(v.items(), key=lambda kv: kv[1])[0]
            who = "我"
        else:
            mv = greedy_move(b, rng)
            who = "贪"
        cap = b.sq[mv[1]]
        b.make(*mv)
        iccs.append((move_to_iccs(*mv), who, TYPE_CHARS[b.history[-1][2][0]] if cap else ""))
        trace.append((b.move_count, material_diff(b), b.side))
    # unreachable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/conv5/model.npz")
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--sims", type=int, default=480)
    ap.add_argument("--max-ply", type=int, default=160)
    args = ap.parse_args()

    net = Net.load(args.ckpt)
    print(f"{args.ckpt}：棋盘价值参数 CONTEMPT={CONTEMPT}, RESIGN_LEAD={RESIGN_LEAD}, "
          f"REP_DRAW_MIN_GAP={REP_DRAW_MIN_GAP}\n")
    lines = make_openings(n_lines=args.games, plies=4, seed=2024)
    for gi, line in enumerate(lines):
        side = RED if gi % 2 == 0 else BLACK
        rng = random.Random(1013 * gi + 7)
        opening = [tuple(m) for m in line]
        res, why, trace, iccs = play(net, opening, side, args.sims, args.max_ply, rng)
        tag = "红" if side == RED else "黑"
        print(f"第 {gi + 1} 局（我方执{tag}）：{why}，结果 {res:+d}，共 {len(iccs)} 手")
        mv_txt = " ".join(f"{m}{'x' if c else ''}" for m, _, c in iccs)
        print("  着法：" + mv_txt)
        print("  子力差每 10 手（红方视角）：" +
              " ".join(f"{n}:{d:+.0f}" for n, d, _ in trace[::10]))
        print()


if __name__ == "__main__":
    main()
