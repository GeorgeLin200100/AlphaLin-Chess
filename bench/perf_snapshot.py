#!/usr/bin/env python3
"""性能快照：给"优化前后"留可对比的基线。

用法:
    ./.venv/bin/python bench/perf_snapshot.py            # 打印 + 写 bench/perf_baseline.json
    ./.venv/bin/python bench/perf_snapshot.py --tag after --out bench/perf_after.json

指标（每项取多次最好值，降低别的进程抢 CPU 带来的噪声）：
  copy_us            Board.copy() 单次耗时（重点：修 P0-2 要复制 history，这会给搜索加热开销）
  encode_us          encode_planes 单次耗时
  legal_nps          legal_moves 每秒调用次数
  pseudo_nps         gen_pseudo 每秒调用次数
  search_nps         带桩网络的 MCTS 每秒节点数（隔离搜索本身开销）
  search_nps_real    带真实卷积网络的 MCTS 每秒节点数
注意：机器上若有训练在跑，绝对值会偏低；对比时用同负载下的相对值。
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from xiangqi import Board, START_FEN, encode_planes, encode_sparse
import mcts


class StubNet:
    """均匀先验 + 0 价值，用来测搜索本身的速度。"""

    def evaluate_sparse(self, feats, idx):
        n = len(idx)
        return [1.0 / n] * n, 0.0


def timeit(fn, repeat=5, inner=200):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        best = min(best, (time.perf_counter() - t0) / inner)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    b = Board(START_FEN)
    for _ in range(8):                      # 走到中局，避免开局特殊分支
        mvs = b.legal_moves()
        if not mvs:
            break
        b.make(*mvs[0])

    out = {"tag": a.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    out["copy_us"] = round(timeit(lambda: b.copy()) * 1e6, 1)
    out["encode_us"] = round(timeit(lambda: encode_planes(b)) * 1e6, 1)
    out["legal_nps"] = int(1 / timeit(lambda: b.legal_moves(), repeat=3, inner=100))
    out["pseudo_nps"] = int(1 / timeit(lambda: list(b.gen_pseudo()), repeat=3, inner=100))

    stub = StubNet()
    t0 = time.perf_counter()
    mcts.search(b, stub, sims=120)
    out["search_nps"] = int(120 / (time.perf_counter() - t0))

    # 真实网络（若可用）
    try:
        from nn import Net
        net = Net(0)
        t0 = time.perf_counter()
        mcts.search(b, net, sims=60)
        out["search_nps_real"] = int(60 / (time.perf_counter() - t0))
    except Exception as exc:  # noqa: BLE001
        out["search_nps_real"] = None
        out["real_net_error"] = f"{type(exc).__name__}: {exc}"

    print(json.dumps(out, ensure_ascii=False, indent=1))
    path = a.out or os.path.join(ROOT, "bench", f"perf_{a.tag}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
