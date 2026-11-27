#!/usr/bin/env python3
"""纯监督对照：同一批回放、同一批目标，一个全连接网络和一个卷积网络各自拟合。

比三个数：留出集的策略交叉熵、首选着法一致率、价值 Brier。
数据一样、目标一样，只有结构不同，所以差异只能归给结构。

用法：
  .venv/bin/python scripts/conv_vs_mlp.py --run runs/ctrl1 --steps 400 --batch 256
"""
import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np                                   # noqa: E402

from xiangqi import N_PLANES                         # noqa: E402

N_IN = N_PLANES * 90
N_POL = 90 * 90


def load_run(run, max_files=None):
    """把队列里的回放读成 (X, PI稀疏, Z, VW) 四组，按文件切分。"""
    files = sorted(glob.glob(os.path.join(run, "queue", "*.npz")))
    if max_files:
        files = files[-max_files:]
    samples, file_ids = [], []
    for fi, f in enumerate(files):
        d = np.load(f)
        X, pi_idx, pi_p, Z = d["X"], d["pi_idx"], d["pi_p"], d["Z"]
        VW = d["VW"] if "VW" in d else np.ones(len(X), np.float32)
        for i in range(len(X)):
            pis = [(int(m), float(p)) for m, p in zip(pi_idx[i], pi_p[i]) if m >= 0]
            samples.append((X[i], pis, float(Z[i]), float(VW[i])))
            file_ids.append(fi)
    return samples, np.asarray(file_ids), len(files)


def batchify(samples):
    B = len(samples)
    X = np.zeros((B, N_IN), np.float32)
    PI = np.zeros((B, N_POL), np.float32)
    Z = np.zeros((B, 1), np.float32)
    VW = np.zeros((B, 1), np.float32)
    for j, (x, pis, z, vw) in enumerate(samples):
        X[j] = x
        for mi, p in pis:
            PI[j, mi] = p
        Z[j, 0] = z
        VW[j, 0] = vw
    s = PI.sum(axis=1, keepdims=True)
    PI = PI / np.maximum(s, 1e-9)
    return X, PI, Z, VW


def evaluate(net, X, PI, Z, VW, tag):
    """留出集：策略交叉熵、首选一致率、价值 Brier。分段算，省内存。"""
    ce, hit, n, brier, nv = 0.0, 0, 0, 0.0, 0
    step = 512
    for i in range(0, len(X), step):
        xb = X[i:i + step]
        logits, val = net.forward(xb)
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        prob = e / e.sum(axis=1, keepdims=True)
        pib = PI[i:i + step]
        ce += float(-(pib * np.log(prob + 1e-9)).sum(axis=1).sum())
        hit += int((prob.argmax(1) == pib.argmax(1)).sum())
        n += len(xb)
        vb = VW[i:i + step, 0]
        zb = Z[i:i + step, 0]
        m = vb > 0
        if m.any():
            brier += float(((val[:, 0][m] - zb[m]) ** 2).sum())
            nv += int(m.sum())
    return {"tag": tag, "ce": round(ce / n, 4), "top1": round(hit / n, 4),
            "brier": round(brier / max(nv, 1), 4), "n": n, "n_val": nv}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/ctrl1")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--out", default="reports/conv_vs_mlp.json")
    args = ap.parse_args()

    samples, file_ids, n_files = load_run(args.run, args.max_files or None)
    cut = int(n_files * (1 - args.holdout))
    train = [s for s, f in zip(samples, file_ids) if f < cut]
    hold = [s for s, f in zip(samples, file_ids) if f >= cut]
    print(f"回放 {n_files} 个文件、{len(samples)} 条；训练 {len(train)}，留出 {len(hold)}",
          flush=True)

    Xh, PIh, Zh, VWh = batchify(hold)
    Xt, PIt, Zt, VWt = batchify(train)

    results = []
    # ---- 全连接：起点权重
    from nn import Net as MLPNet
    mlp = MLPNet(0)
    results.append(evaluate(mlp, Xh, PIh, Zh, VWh, "全连接 未训练"))
    t0 = time.time()
    rng = np.random.default_rng(7)
    for it in range(args.steps):
        idx = rng.integers(0, len(Xt), args.batch)
        mlp.train_step(Xt[idx], PIt[idx], Zt[idx], lr=args.lr, vmask=VWt[idx])
        if (it + 1) % 100 == 0:
            print(f"  全连接 {it + 1}/{args.steps}  {time.time() - t0:.0f}s", flush=True)
    results.append(evaluate(mlp, Xh, PIh, Zh, VWh, "全连接"))

    # ---- 卷积：从零开始
    from nn_conv_np import ConvNet
    conv = ConvNet(0)
    results.append(evaluate(conv, Xh, PIh, Zh, VWh, "卷积 未训练"))
    t0 = time.time()
    for it in range(args.steps):
        idx = rng.integers(0, len(Xt), args.batch)
        conv.train_step(Xt[idx], PIt[idx], Zt[idx], lr=args.lr, vmask=VWt[idx])
        if (it + 1) % 100 == 0:
            print(f"  卷积 {it + 1}/{args.steps}  {time.time() - t0:.0f}s", flush=True)
    results.append(evaluate(conv, Xh, PIh, Zh, VWh, "卷积"))
    print(f"\n参数量：全连接 {sum(v.size for v in mlp.p.values()) / 1e6:.2f}M，"
          f"卷积 {sum(v.size for v in conv.p.values()) / 1e6:.2f}M")

    print(f"\n{'模型':<14}{'策略交叉熵':>10}{'首选一致':>10}{'价值Brier':>11}")
    for r in results:
        print(f"{r['tag']:<14}{r['ce']:>10.4f}{r['top1']:>10.3f}{r['brier']:>11.4f}")
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M"), "run": args.run,
                                "steps": args.steps, "batch": args.batch,
                                "lr": args.lr, "results": results},
                               ensure_ascii=False) + "\n")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
