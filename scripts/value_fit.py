"""直接在样本池上做价值头训练实验，绕开训练主循环（主循环一轮只跑 1 iteration）。

目的：回答"数据量是不是价值头的限制"。做法：从 ks2 出发，在 237k 样本池上
只训价值头，每 100 步测一次固定探针集的 Brier，画出学习曲线。

用法: python scripts/value_fit.py --pool runs/vpool/queue --start runs/ks2/model.npz \
        --steps 3000 --lr 3e-5 --batch 64
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

os.environ.setdefault("NET", "conv")

from nn_conv_np import ConvNet, N_IN  # noqa: E402


def load_pool(path, limit=None):
    Xs, Zs, VWs = [], [], []
    files = sorted(glob.glob(os.path.join(path, "*.npz")))
    if limit:
        files = files[:limit]
    for f in files:
        d = np.load(f)
        X = d["X"]
        if X.shape[1] < N_IN:
            X = np.pad(X, ((0, 0), (0, N_IN - X.shape[1])))
        Xs.append(X)
        Zs.append(d["Z"])
        VWs.append(d["VW"])
    X = np.concatenate(Xs)
    Z = np.concatenate(Zs).astype(np.float32)
    VW = np.concatenate(VWs).astype(np.float32)
    return X, Z, VW


def probe_brier(net, probe):
    d = np.load(probe)
    X, Z = d["X"], d["Z"]
    _, v = net.forward(X)
    m = Z != 0
    return float(np.mean((v[m, 0] - Z[m]) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="runs/vpool/queue")
    ap.add_argument("--data", default="", help="直接用 npz(X,Y) 训练（蒸馏深搜用）")
    ap.add_argument("--start", default="runs/ks2/model.npz")
    ap.add_argument("--probe", default="reports/probe.npz")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--out", default="runs/vfit")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.data:
        d = np.load(args.data)
        X, Z = d["X"], d["Y"].astype(np.float32)
        VW = np.ones(len(Z), np.float32)
        print(f"蒸馏数据：{len(Z)} 个局面，目标均值 {Z.mean():+.3f}", flush=True)
    else:
        X, Z, VW = load_pool(args.pool)
        m = VW > 0                      # 只用有分胜负标签的样本（和默认口径一致）
        X, Z = X[m], Z[m]
        print(f"池子：总样本 {len(m)}，可用（分胜负）{len(X)}", flush=True)

    net = ConvNet.load(args.start)
    best = probe_brier(net, args.probe)
    print(f"起点 Brier {best:.4f}", flush=True)
    rng = np.random.default_rng(11)
    curve = []
    best_model = None
    for s in range(1, args.steps + 1):
        idx = rng.integers(0, len(X), args.batch)
        net.train_value(X[idx].astype(np.float32), Z[idx], lr=args.lr)
        if s % args.every == 0:
            b = probe_brier(net, args.probe)
            curve.append((s, round(b, 4)))
            print(f"第 {s} 步：探针 Brier {b:.4f}", flush=True)
            if b < best:
                best = b
                best_model = {k: v.copy() for k, v in net.p.items()}
    if best_model is not None:
        net.p = best_model
    net.save(os.path.join(args.out, "model.npz"))
    print(f"结束：最好 Brier {best:.4f}，权重存到 {args.out}/model.npz", flush=True)
    json.dump({"best": best, "curve": curve}, open(os.path.join(args.out, "curve.json"), "w"))


if __name__ == "__main__":
    main()
