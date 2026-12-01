#!/usr/bin/env python3
"""固定开局尺子（40 局 = 20 开局 × 红黑各一），对一步贪心，用 C 搜索。

用法：
  CSEARCH=1 python scripts/measure_c.py runs/xxx/model.npz [games_per_open] [sims]

输出一行：MEASURE score=... draw=... win=... loss=... median_plies=...
和历史 gauntlet 同一批开局（make_openings(20, 4, 2024)），口径一致。
"""
import sys, random, statistics
sys.path.insert(0, "src")
import numpy as np
from nn import Net
from evaluate import play_game
from gauntlet import make_openings
from xiangqi import RED


def main():
    ckpt = sys.argv[1]
    per = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    sims = int(sys.argv[3]) if len(sys.argv) > 3 else 240
    net = Net.load(ckpt)
    # C 搜索用的是 xq_weights.bin，不是这个 net 对象；不显式同步的话，
    # 三个权重会拿同一份 bin 去测，结果当然一模一样（刚踩过）
    import os as _os
    if _os.environ.get("CSEARCH") == "1":
        import mcts_c
        mcts_c.reload_from_checkpoint(ckpt, "/root/xiangqi-c/xq_weights.bin")
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    oseed = int(sys.argv[5]) if len(sys.argv) > 5 else 2024
    openings = make_openings(20, 4, oseed)[:limit]
    rng = random.Random(2024)
    score = w = d = l = 0
    plies = []
    for moves in openings:
        for rep in range(per):
            for side in (RED, -RED):
                res, n = play_game(net, "greedy", sims, side, rng, max_ply=240,
                                   start_moves=moves, use_q=True, return_details=True)
                r = res if side == RED else -res
                plies.append(n)
                if r == 0:
                    d += 1
                    score += 0.5
                elif r > 0:
                    w += 1
                    score += 1.0
                else:
                    l += 1
    total = w + d + l
    print(f"MEASURE score={score/total:.4f} draw={d/total:.3f} win={w} loss={l} "
          f"games={total} median_plies={statistics.median(plies):.0f}")


if __name__ == "__main__":
    main()
