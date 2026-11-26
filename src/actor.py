"""自博弈 worker：只负责下棋并把样本写进队列目录，不做训练。

多个 worker 共用 learner 发布的权重（runs/<id>/model.npz），按 mtime 热加载。
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from nn import Net
from selfplay import play_self_game, save_game
from xiangqi import Board, START_FEN, RED, BLACK

# 倾斜开局：一方先天少一个子，tilt 为正表示红方领先（单位：子力分）
TILT_STARTS = [
    ("rnbakabnr/9/1c7/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w", 4.5),   # 黑少炮
    ("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C7/9/RNBAKABNR w", -4.5),  # 红少炮
    ("r1bakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w", 4.0),  # 黑少马
    ("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/R1BAKABNR w", -4.0), # 红少马
    ("1nbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w", 9.0),  # 黑少车
    ("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/1NBAKABNR w", -9.0), # 红少车
]


def tilt_start(rng):
    """随机挑一个倾斜局面，再补 0-2 手安静的随机着法，保证每局不重样。"""
    fen, tilt = TILT_STARTS[rng.randrange(len(TILT_STARTS))]
    b = Board(fen)
    for _ in range(rng.randrange(0, 3)):
        cand = [(f, t) for f, t in b.legal_moves() if b.sq[t] is None]
        if not cand:
            break
        b.make(*cand[rng.randrange(len(cand))])
    return b, tilt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--queue", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sims", type=int, default=160)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-q", action="store_true")
    ap.add_argument("--temp-plies", type=int, default=60)
    ap.add_argument("--dirichlet", type=float, default=0.3,
                    help="根节点探索噪声浓度，越大越尖；写进策略目标，所以也是标签噪声")
    ap.add_argument("--tilt-prob", type=float, default=0.0,
                    help="每局以该概率从倾斜局面开局（一方少一子），逼出真胜负")
    ap.add_argument("--dirichlet-mix", type=float, default=0.25,
                    help="噪声混进先验的比例")
    ap.add_argument("--max-ply", type=int, default=300,
                    help="一局最多多少手，到顶按子力裁定；评测是 160，自博弈建议对齐")
    ap.add_argument("--drop-adjudicated", action="store_true", default=False)
    args = ap.parse_args()

    os.makedirs(args.queue, exist_ok=True)
    os.makedirs(os.path.join(args.run, "games"), exist_ok=True)
    rng = random.Random(args.seed * 1000 + args.id)
    nprng = np.random.default_rng(args.seed * 1000 + args.id)

    # 等 learner 发布第一版权重
    deadline = time.time() + args.hours * 3600
    while not os.path.exists(args.model):
        if time.time() > deadline:
            return
        time.sleep(1)

    net, mtime = None, None
    games, skipped, t_start = 0, 0, time.time()
    last_games_save = 0
    while time.time() < deadline:
        mt = os.path.getmtime(args.model)
        if mt != mtime:
            try:
                net = Net.load(args.model)
                mtime = mt
            except Exception:
                time.sleep(0.5)
                continue
        start_board, tilt = None, 0.0
        if args.tilt_prob > 0 and rng.random() < args.tilt_prob:
            start_board, tilt = tilt_start(rng)
        payload, meta = play_self_game(net, args.sims, rng, nprng,
                                       use_q=not args.no_q,
                                       temp_plies=args.temp_plies,
                                       max_ply=args.max_ply,
                                       dirichlet=args.dirichlet,
                                       dirichlet_mix=args.dirichlet_mix,
                                       start_board=start_board, tilt=tilt)
        if payload is None:
            continue
        games += 1
        if meta.get("adjudicated"):
            skipped += 1          # 只统计，不再丢弃
        gid = f"a{args.id}_{int(time.time()*1000)}_{games}"
        save_game(args.queue, gid, payload, meta)

        # 每 40 局存一份可回放的对局
        if games - last_games_save >= 40:
            last_games_save = games
            try:
                path = os.path.join(args.run, "games", f"{gid}.json")
                with open(path, "w") as f:
                    json.dump({"moves": meta["moves"], "result": meta["result"],
                               "tag": "selfplay", "iter": 0, "games": games}, f,
                              ensure_ascii=False)
            except Exception:
                pass

        elapsed = max(time.time() - t_start, 1)
        with open(os.path.join(args.queue, f"status_a{args.id}.json"), "w") as f:
            json.dump({"id": args.id, "games": games, "skipped": skipped,
                       "games_per_hour": round(games / elapsed * 3600, 1),
                       "elapsed_min": round(elapsed / 60, 1),
                       "pid": os.getpid()}, f)

    with open(os.path.join(args.queue, f"status_a{args.id}.json"), "w") as f:
        json.dump({"id": args.id, "games": games, "done": True, "pid": os.getpid()}, f)


if __name__ == "__main__":
    main()
