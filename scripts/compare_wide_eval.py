"""把三份权重的宽尺子成绩排在一起，并做逐局配对检验。

用法: .venv/bin/python scripts/compare_wide_eval.py
"""
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PREFIX = "runs/"


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows[-1] if rows else None


def sc(r):
    return 0.5 if r["res"] == 0 else (1.0 if r["res"] == r["side"] else 0.0)


def paired(a, b):
    A = {(r["s"], r["o"], r["side"]): sc(r) for r in a["per_game"]}
    B = {(r["s"], r["o"], r["side"]): sc(r) for r in b["per_game"]}
    keys = set(A) & set(B)
    better = sum(1 for k in keys if B[k] > A[k])
    worse = sum(1 for k in keys if B[k] < A[k])
    same = len(keys) - better - worse
    n = better + worse
    p = 1.0
    if n:
        k = max(better, worse)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)
    return better, worse, same, len(keys), p


def main():
    paths = [("起点 wide (0.5875 基准)", os.path.join(ROOT, "reports/eval_wide.jsonl")),
             ("noise1（目标降噪）", os.path.join(ROOT, "reports/eval_noise1.jsonl")),
             ("mb1（缓存门槛 6000）", os.path.join(ROOT, "reports/eval_mb1.jsonl"))]
    data = {}
    print("| checkpoint | 局数 | 胜/和/负 | 得分 | 单点误差 |")
    print("|---|---|---|---|---|")
    for name, path in paths:
        if not os.path.exists(path):
            print(f"| {name} | 缺数据 | | | |")
            continue
        r = load(path)
        se = math.sqrt(0.25 / r["games"])
        data[name] = r
        print(f"| {name} | {r['games']} | {r['win']}/{r['draw']}/{r['loss']} | "
              f"{r['score']:.4f} | ±{1.96 * se:.3f} |")

    names = list(data)
    if len(names) >= 2:
        print("\n逐局配对（同一套开局、同一先后手）")
        print("| 对比 | 好/坏/平 | 差值 | 符号检验 p |")
        print("|---|---|---|---|")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = data[names[i]], data[names[j]]
                better, worse, same, n, p = paired(a, b)
                print(f"| {names[j]} 对 {names[i]} | {better}/{worse}/{same} | "
                      f"{b['score'] - a['score']:+.4f} | {p:.3f} |")


if __name__ == "__main__":
    main()
