#!/usr/bin/env python3
"""训练过程探针：在一批固定的局面上量化“有没有在学”。

三个指标都算在同一份探针集上，所以能跨轮、跨检查点比较：
  1) 价值校准：Brier（越小越好，要和“永远猜 0”的基线比）、z=+1 与 z=−1 的估值差
  2) 子力单调性：按子力差分五档的估值均值
  3) 策略一致率：网络直接取最优手与搜索最优手的一致比例（要跑搜索，最贵）

用法：
  python scripts/probe.py --ckpt runs/conv9/model.npz --probe reports/probe.npz --search 20
首次需要先建探针集：
  python scripts/probe.py --build --src runs/conv8 --probe reports/probe.npz
"""
import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np                                  # noqa: E402

from xiangqi import PIECE_VALUE, move_to_index       # noqa: E402

VALS = [PIECE_VALUE[t] for t in range(7)]


def build(src, out, per_class=110, seed=2024):
    """从某一轮的回放里抽固定探针集：胜负/和棋各取一批局面。"""
    rng = np.random.default_rng(seed)
    buckets = {1: [], -1: [], 0: []}
    for f in sorted(glob.glob(os.path.join(src, "queue", "*.npz"))):
        d = np.load(f)
        X, Z = d["X"], d["Z"]
        # 每局最多取 3 个局面，避免单局主导
        idx = rng.choice(len(X), min(3, len(X)), replace=False)
        for i in idx:
            z = int(round(float(Z[i])))
            if len(buckets[z]) < per_class:
                buckets[z].append((X[i], z))
    X = np.asarray([b[0] for k in buckets for b in buckets[k]], dtype=np.uint8)
    Z = np.asarray([b[1] for k in buckets for b in buckets[k]], dtype=np.float32)
    np.savez_compressed(out, X=X, Z=Z)
    print(f"探针集写入 {out}：{len(X)} 个局面（z=+1 {int((Z>0).sum())}、"
          f"z=0 {int((Z==0).sum())}、z=-1 {int((Z<0).sum())}）")


def material(X):
    Xf = X.astype(np.float32)
    out = np.empty(len(Xf), np.float32)
    for i, r in enumerate(Xf):
        out[i] = sum(VALS[t] * (r[t * 90:(t + 1) * 90].sum() - r[(7 + t) * 90:(8 + t) * 90].sum())
                     for t in range(7))
    return out


def load_net(ckpt, tries=8):
    """把权重先快照到临时文件再读：learner 每轮都会原子替换 model.npz，
    直接按路径惰性读 zip 成员偶尔会撞上半写状态（BadZipFile）。"""
    import shutil
    import tempfile
    snap = os.path.join(tempfile.gettempdir(), f"probe_ckpt_{os.getpid()}.npz")
    last = None
    for k in range(tries):
        try:
            shutil.copyfile(ckpt, snap)
            d = np.load(snap)
            _ = d.files                      # 触发中央目录解析，尽早暴露坏文件
            if "in_W" in d.files:
                from nn_conv_np import ConvNet
                net = ConvNet.load(snap)
            else:
                from nn import Net
                net = Net.load(snap)
            return net
        except Exception as e:               # 撞上替换瞬间就退后重试
            last = e
            time.sleep(3)
    raise last


def _unused_load_net(ckpt):
    d = np.load(ckpt)
    if "in_W" in d.files:
        from nn_conv_np import ConvNet
        return ConvNet.load(ckpt)
    from nn import Net
    return Net.load(ckpt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="reports/probe.npz")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--src", default="runs/conv8")
    ap.add_argument("--search", type=int, default=0, help="抽多少个局面跑搜索算策略一致率")
    ap.add_argument("--log", default="reports/probe_log.jsonl")
    args = ap.parse_args()

    if args.build:
        build(args.src, args.probe)
        return

    d = np.load(args.probe)
    X, Z = d["X"], d["Z"]
    net = load_net(args.ckpt)

    t0 = time.time()
    v = np.empty(len(X), np.float32)
    for i in range(0, len(X), 512):
        _, vv = net.forward(X[i:i + 512])
        v[i:i + len(X[i:i + 512])] = vv[:, 0]

    m = Z != 0
    brier = float(np.mean((v[m] - Z[m]) ** 2))
    base = float(np.mean(Z[m] ** 2))
    spread = float(v[Z > 0].mean() - v[Z < 0].mean())
    up, dn = float(v[Z > 0].mean()), float(v[Z < 0].mean())

    mat = material(X)
    ladder = []
    for lo, hi in ((-99, -6), (-6, -2), (-2, 2), (2, 6), (6, 99)):
        s = (mat > lo) & (mat <= hi)
        ladder.append(round(float(v[s].mean()), 3) if s.sum() > 10 else None)

    # 策略一致率需要棋盘（要跑搜索），探针集只存了特征，暂时不算这一项。
    # 要补的话得把探针局面存成 FEN，属于下一步的工作。
    agree = None
    dt = time.time() - t0

    print(f"价值校准：Brier {brier:.3f}（常数基线 {base:.3f}，好 {(1 - brier / base) * 100:.0f}%），"
          f"z=+1 均值 {up:+.3f}、z=−1 均值 {dn:+.3f}、差 {spread:+.3f}")
    print("子力分档估值（−6 以下 / −6~−2 / −2~2 / 2~6 / 6 以上）：" + "  ".join(
        "—" if x is None else f"{x:+.2f}" for x in ladder))
    if agree is not None:
        print(f"策略一致率（对搜索）：{agree:.2f}")
    print(f"探针耗时 {dt:.1f}s（{len(X)} 个局面）")

    if args.log:
        rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "ckpt": args.ckpt,
               "brier": round(brier, 4), "base": round(base, 4), "spread": round(spread, 4),
               "up": round(up, 4), "down": round(dn, 4), "ladder": ladder,
               "seconds": round(dt, 1)}
        with open(args.log, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
