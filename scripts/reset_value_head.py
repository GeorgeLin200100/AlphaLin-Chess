#!/usr/bin/env python3
"""把卷积权重里的价值头重置，策略部分保留。

之前卷积的价值头饱和在 +1（最后一层没有归一化把 tanh 打死了），策略部分是好的，
所以续训时没必要连策略一起丢。这个脚本只重置价值头的五个参数。

用法： python scripts/reset_value_head.py runs/conv4/model.npz runs/conv7/model.npz
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np                          # noqa: E402
from nn_conv_np import ConvNet              # noqa: E402

VAL_KEYS = ("vc_W", "v1_W", "v1_b", "v2_W", "v2_b")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    src, dst = sys.argv[1], sys.argv[2]
    net = ConvNet.load(src)
    fresh = ConvNet(0)
    for k in VAL_KEYS:
        net.p[k] = fresh.p[k].copy()
        net.m[k] = np.zeros_like(net.p[k])
        net.v[k] = np.zeros_like(net.p[k])
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    net.save(dst)
    print(f"{src} -> {dst}：价值头 {len(VAL_KEYS)} 个参数已重置，策略保留")

    # 验收：新权重在真实局面上估值应该有方差、不饱和
    import glob
    files = sorted(glob.glob("runs/conv4/queue/*.npz"))[-5:]
    if files:
        X = np.concatenate([np.load(f)["X"] for f in files]).astype(np.float32)
        vs = []
        for i in range(0, len(X), 512):
            _, v = net.forward(X[i:i + 512])
            vs.append(v[:, 0])
        v = np.concatenate(vs)
        print(f"   估值检查：均值 {v.mean():+.3f} 标准差 {v.std():.3f} "
              f"|v|>0.95 占 {(np.abs(v) > 0.95).mean():.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
