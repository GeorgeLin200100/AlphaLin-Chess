#!/usr/bin/env python3
"""统一读数：一轮自博弈的和棋率、终止原因分布、倾斜局兑现率、平均手数。

口径固定在这里，避免每次临时拼脚本读错字段。
meta 目前是 [结果, 手数, 倾斜量, 终止原因]；老回放只有前三项，
终止原因未知的单独列一栏，不猜。

终止原因编码：0 将死 / 1 撞手数上限 / 2 长时间无吃子 / 3 双方重复判和 / 4 单方重复判负
"""
import argparse
import collections
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from xiangqi import PIECE_VALUE                     # noqa: E402

VALS = [PIECE_VALUE[t] for t in range(7)]
REASONS = {0: "将死", 1: "撞手数上限", 2: "无吃子", 3: "双方重复", 4: "单方重复"}


def material(row):
    """特征向量里走子方的子力差（正 = 走子方多子）。"""
    row = row.astype(np.float32)                 # uint8 相减会溢出，先转浮点
    return float(sum(VALS[t] * (row[t * 90:(t + 1) * 90].sum() - row[(7 + t) * 90:(8 + t) * 90].sum())
                     for t in range(7)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/conv1")
    ap.add_argument("--limit", type=int, default=0, help="只看最近 N 局，0 = 全部")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.run, "queue", "*.npz")))
    if args.limit:
        files = files[-args.limit:]
    if not files:
        print(f"{args.run}: 没有回放")
        return

    res_c = collections.Counter()
    why_c = collections.Counter()
    plies = []
    tilt_n = 0
    tilt_dec = 0
    tilt_ahead_win = 0
    even_n = 0
    even_dec = 0

    for f in files:
        d = np.load(f)
        m = d["meta"]
        res = float(m[0])
        plies.append(float(m[1]))
        tilt = float(m[2]) if len(m) > 2 else 0.0
        reason = int(m[3]) if len(m) > 3 else -1

        res_c["和棋" if res == 0 else ("红胜" if res > 0 else "黑胜")] += 1
        why_c[REASONS.get(reason, "未记录")] += 1

        row = d["X"][0]
        mat = material(row)
        if abs(tilt) > 1e-6:
            tilt_n += 1
            if res != 0 and abs(mat) > 1e-6:
                tilt_dec += 1
                tilt_ahead_win += 1 if ((mat > 0) == (res > 0)) else 0
        else:
            even_n += 1
            if res != 0:
                even_dec += 1

    n = len(files)
    print(f"{args.run}：{n} 局，平均 {np.mean(plies):.0f} 手（中位 {int(np.median(plies))}）\n")
    print("结果分布：", dict(res_c))
    print(f"和棋率：{res_c['和棋'] / n:.1%}   分出胜负：{(n - res_c['和棋']) / n:.1%}\n")
    print("终止原因：")
    for k, v in why_c.most_common():
        print(f"  {k:<8}{v:>5}  {v / n:6.1%}")
    print()
    print(f"倾斜局 {tilt_n} 局，其中决出胜负 {tilt_dec} 局；"
          f"子力领先方赢 {tilt_ahead_win}/{tilt_dec}"
          + (f"（{tilt_ahead_win / tilt_dec:.0%}）" if tilt_dec else ""))
    print(f"均势局 {even_n} 局，其中决出胜负 {even_dec}"
          + (f"（{even_dec / even_n:.0%}）" if even_n else ""))


if __name__ == "__main__":
    main()
