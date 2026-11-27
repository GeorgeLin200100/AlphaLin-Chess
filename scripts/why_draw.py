#!/usr/bin/env python3
"""抽几局看和棋到底是怎么来的：终止方式、终局子力、最后一段是不是在倒腾。"""
import argparse
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import numpy as np                                    # noqa: E402
from xiangqi import (Board, START_FEN, RED, BLACK, PIECE_VALUE,   # noqa: E402
                     repetition_verdict, move_to_index, TYPE_CHARS)
from nn import Net                                    # noqa: E402
from mcts import search, NO_CAPTURE_DRAW, MAX_PLY     # noqa: E402
from evaluate import greedy_move, move_to_iccs        # noqa: E402
from gauntlet import make_openings                     # noqa: E402


def material(board):
    s = 0
    for p in board.sq:
        if p is not None and p[0] != 0:
            s += PIECE_VALUE[p[0]] * p[1]
    return s


def play(net, opening, net_side, sims, max_ply, rng):
    b = Board(START_FEN)
    for mv in opening:
        b.make(*mv)
    hist = []
    why = None
    while True:
        r = b.result()
        if r is not None:
            return r, why or "将死", len(hist), b, hist
        if b.move_count >= max_ply:
            return 0, f"封顶{max_ply}", len(hist), b, hist
        rep = repetition_verdict(b)
        if rep is not None:
            return rep, ("双方重复判和" if rep == 0 else "单方重复判负"), len(hist), b, hist
        if b.move_count - b.last_capture >= NO_CAPTURE_DRAW:
            return 0, f"无吃子{NO_CAPTURE_DRAW}手", len(hist), b, hist
        if b.side == net_side:
            visits, _ = search(b, net, sims=sims, safety=True, use_q=True)
            if not visits:
                return 0, "搜索判终局", len(hist), b, hist
            mv = max(visits.items(), key=lambda kv: kv[1])[0]
        else:
            mv = greedy_move(b, rng)
        hist.append((move_to_iccs(*mv), b.sq[mv[0]][0], b.sq[mv[1]] is not None))
        b.make(*mv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/ctrl1/model.npz")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--sims", type=int, default=240)
    ap.add_argument("--max-ply", type=int, default=160)
    args = ap.parse_args()

    net = Net.load(args.ckpt)
    openings = make_openings(n_lines=6, plies=4, seed=2024)
    rows = []
    t0 = time.time()
    gi = 0
    for oi, line in enumerate(openings):
        for side in (RED, BLACK):
            if gi >= args.games:
                break
            gi += 1
            rng = random.Random(1013 * oi + (0 if side == RED else 1) + 7)
            res, why, plies, b, hist = play(net, [tuple(m) for m in line],
                                            side, args.sims, args.max_ply, rng)
            rows.append((oi, side, res, why, plies, material(b), hist, b))
        if gi >= args.games:
            break

    print(f"盘面分析（{args.ckpt}，{args.games} 局，{args.sims} sims，上限 {args.max_ply} 手）\n")
    print(f"{'开局':>3} {'我方':>3} {'结果':>4} {'终止方式':>14} {'手数':>4} {'终局子力差':>7} {'末段无吃子':>7}")
    for oi, side, res, why, plies, mat, hist, b in rows:
        since = b.move_count - b.last_capture
        print(f"{oi:>3} {'红' if side == RED else '黑':>3} {res:>+4d} {why:>14} {plies:>4} {mat:>+7.1f} {since:>7}")

    # 挑子力优势最大却撞封顶的那局细看末段
    cand = [r for r in rows if r[2] == 0 and "封顶" in r[3]]
    pick = max(cand, key=lambda r: abs(r[5])) if cand else rows[0]
    oi, side, res, why, plies, mat, hist, b = pick
    print(f"\n细看 开局{oi}/{'红' if side == RED else '黑'}：{why}，{plies} 手，终局子力差 {mat:+.1f}")
    print("最后 16 手（着法/走子/是否吃子）：")
    for h in hist[-16:]:
        print(f"  {h[0]:>6}  子{TYPE_CHARS[h[1]]}  {'吃子' if h[2] else ''}")


if __name__ == "__main__":
    main()
