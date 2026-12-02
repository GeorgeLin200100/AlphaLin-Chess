"""把自家深搜的评估蒸馏到网络里。

思路：我们的自我对弈标签是"弱手打下去的结果"，带着双方的共同弱点；
而深度搜索（10 万节点的 alpha-beta）才是我们真正最强的判断。
用深搜的根节点分数当价值目标，让网络学会"一眼看出深搜会怎么看这个局面"，
网络才有机会在浅搜索里替代深搜。

用法: python scripts/distill_search.py --pool runs/vpool/queue --out runs/distill \
        --samples 8000 --nodes 50000
"""
import argparse
import ctypes
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from xiangqi import Board, START_FEN, encode_planes  # noqa: E402

LIB = os.environ.get("AB_LIB", "/root/xiangqi-c/libxq_ab2.so")


def load_positions(pool, samples, seed=3):
    files = sorted(glob.glob(os.path.join(pool, "*.npz")))
    rng = np.random.default_rng(seed)
    Xs = []
    for f in files:
        d = np.load(f)
        Xs.append(d["X"])
    X = np.concatenate(Xs)
    idx = rng.choice(len(X), size=min(samples, len(X)), replace=False)
    idx.sort()
    return X[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="runs/vpool/queue")
    ap.add_argument("--out", default="runs/distill")
    ap.add_argument("--samples", type=int, default=8000)
    ap.add_argument("--nodes", type=int, default=50000)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--play-nodes", type=int, default=15000, help="走棋用的节点数（产生局面）")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 局面从"自己下"来：ab3 的存档是倾斜开局（起点不是标准局面），回放不了，
    # 所以自己用浅搜索走棋产生局面，再在每个局面上跑深搜拿目标。

    L = ctypes.CDLL(LIB)
    L.xq_load.argtypes = [ctypes.c_char_p]
    L.xq_load(b"/root/xiangqi-c/xq_weights.bin")
    L.xq_ab_root.restype = ctypes.c_int
    L.xq_ab_root.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_long,
                             ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int]

    rows = []
    seen = 0
    rng = np.random.default_rng(args.seed)
    while seen < args.samples:
        b = Board(START_FEN)
        # 开局几个随机着法制造多样性，然后改用浅搜索走棋，保证局面像真棋
        for _ in range(int(rng.integers(2, 6))):
            lm = b.legal_moves()
            if not lm:
                break
            b.make(*lm[int(rng.integers(0, len(lm)))])
        plies = int(rng.integers(10, 70))
        for k in range(plies):
            if b.result() is not None:
                break
            mv_out = (ctypes.c_int * 256)()
            sc = (ctypes.c_int * 256)()
            n = L.xq_ab_root(b.fen().encode(), args.depth, args.play_nodes, mv_out, sc, 256)
            if n <= 0:
                break
            b.make(mv_out[0] // 100, mv_out[0] % 100)
            # 每隔一手记一次会让"走子方"永远是同一边（目标全负），所以每手都记
            # 目标：同一个局面用深搜再算一次
            n2 = L.xq_ab_root(b.fen().encode(), args.depth, args.nodes, mv_out, sc, 256)
            if n2 <= 0:
                continue
            rows.append((np.array(encode_planes(b), dtype=np.uint8), float(np.tanh(sc[0] / 300.0))))
            seen += 1
            if seen >= args.samples:
                break
        if seen and seen % 500 == 0:
            print(f"已采 {seen}", flush=True)

    if not rows:
        print("没采到样本")
        return
    X = np.stack([r[0] for r in rows])
    y = np.array([r[1] for r in rows], dtype=np.float32)
    np.savez_compressed(os.path.join(args.out, "data.npz"), X=X, Y=y)
    print(f"采集 {len(y)} 个局面（{args.nodes} 节点深搜），目标均值 {y.mean():+.3f}，"
          f"写入 {args.out}/data.npz", flush=True)


if __name__ == "__main__":
    main()
