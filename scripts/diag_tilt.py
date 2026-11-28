#!/usr/bin/env python3
"""诊断倾斜局：子力领先的一方为什么赢不下来。

不需要重放走法——回放里每个局面的特征都在，直接从特征平面算子力差就行。
按"领先方"的视角把每一局的子力曲线拉出来，分成三类：
  1) 一路领先到底却只是和棋 → 收不了线
  2) 中途被子力追平/反超 → 优势走丢了
  3) 赢下来 → 正常
用法： python scripts/diag_tilt.py --run runs/conv1 --games 40
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from xiangqi import PIECE_VALUE                     # noqa: E402

VALS = [PIECE_VALUE[t] for t in range(7)]


def series(X):
    """返回红方视角的子力差序列（第 0 行是红方走，之后交替）。"""
    Xf = X.astype(np.float32)
    out = []
    for i in range(len(Xf)):
        row = Xf[i]
        m = sum(VALS[t] * (row[t * 90:(t + 1) * 90].sum() - row[(7 + t) * 90:(8 + t) * 90].sum())
                for t in range(7))
        out.append(m * (1 if i % 2 == 0 else -1))
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/conv1")
    ap.add_argument("--games", type=int, default=40)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.run, "queue", "*.npz")))
    picked = []
    for f in files:
        d = np.load(f)
        m = d["meta"]
        if len(m) < 3 or abs(float(m[2])) < 1e-6:
            continue                        # 只看倾斜局
        picked.append((f, d))
    picked = picked[-args.games:] if args.games else picked
    print(f"{args.run}: 抽 {len(picked)} 局倾斜局\n")

    cat = {"一路领先仍和": 0, "领先被追平/反超": 0, "赢下": 0, "输掉": 0, "其它": 0}
    plies = []
    max_lead = []
    for f, d in picked:
        m = d["meta"]
        res = float(m[0])
        n = int(m[1])
        s = series(d["X"])                  # 红方视角子力差
        s = s if res != 0 else s            # 结果正负和子力同用"红方为正"
        lead0 = s[2] if len(s) > 2 else s[0]     # 开局后两手的子力差
        if abs(lead0) < 1e-6:
            cat["其它"] += 1
            continue
        # 统一成"领先方视角"
        sign = 1.0 if lead0 > 0 else -1.0
        ls = s * sign
        leader = 1 if lead0 > 0 else -1
        won = (res * sign) > 0
        peaked = float(ls.max())
        end_lead = float(ls[-1])
        drew = res == 0
        lost = (res * sign) < 0
        plies.append(n)
        max_lead.append(peaked)
        if won:
            cat["赢下"] += 1
        elif lost:
            cat["输掉"] += 1
        elif drew and end_lead > 1.0:
            cat["一路领先仍和"] += 1
        else:
            cat["领先被追平/反超"] += 1

    tot = sum(cat.values())
    print(f"平均手数 {np.mean(plies):.0f}，领先方开局最大子力优势平均 {np.mean(max_lead):.1f}")
    for k, v in cat.items():
        if v:
            print(f"  {k:<12}{v:>4}  {v / tot:5.0%}")
    print("\n（靠 160 手上限收局的比例）",
          f"{sum(1 for p in plies if p >= 158) / len(plies):.0%}")


if __name__ == "__main__":
    main()
