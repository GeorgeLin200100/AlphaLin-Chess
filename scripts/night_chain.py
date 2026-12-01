#!/usr/bin/env python3
"""夜里自动跑 20 分钟一轮的自博弈，每轮结束用"对一步贪心"当尺子记分。

规则（写在代码里，不靠临场判断）：
  - 每轮 20 分钟自博弈，从上一轮保留的权重重启；
  - 每轮结束跑 20 局对贪心（120 模拟，C 搜索），得分 = 胜 + 0.5*和 / 局数；
  - 新权重得分 >= 当前最好 - 0.05 就保留，否则回退到最好权重并把学习率砍半；
  - 每轮记一行到 ledger.tsv（轮次、lr、得分、和棋率、相对上一轮的策略 KL）。
"""
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "runs/night_chain")
STATE = os.path.join(BASE, "state.json")
LEDGER = os.path.join(BASE, "ledger.tsv")
INCUMBENT = os.path.join(BASE, "incumbent.npz")

EVAL_CODE = """
import sys, random
sys.path.insert(0, "src")
from nn import Net
from evaluate import play_game
from xiangqi import RED
net = Net.load({weight!r})
rng = random.Random(1234)
sc = dr = 0.0
for i in range({games}):
    side = RED if i % 2 == 0 else -RED
    res = play_game(net, "greedy", {sims}, side, rng, max_ply=240, use_q=True)
    r = res if side == RED else -res          # 换成"网络视角"
    sc += 0.5 if r == 0 else (1.0 if r > 0 else 0.0)
    dr += 1.0 if r == 0 else 0.0
print("SCORE", sc / {games}, "DRAW", dr / {games})
"""

KL_CODE = """
import sys, random
sys.path.insert(0, "src")
import numpy as np
from nn import Net
from xiangqi import Board, START_FEN, encode_sparse, move_to_index
a = Net.load({a!r}); b = Net.load({b!r})
rng = random.Random(3); bd = Board(START_FEN); kls = []
for k in range({n}):
    legal = bd.legal_moves()
    if not legal:
        break
    idx = np.array([move_to_index(f, t) for f, t in legal])
    x = encode_sparse(bd)
    p1, _ = a.evaluate_sparse(x, idx)
    p2, _ = b.evaluate_sparse(x, idx)
    kls.append(float(np.sum(p1 * np.log((p1 + 1e-12) / (p2 + 1e-12)))))
    bd.make(*legal[rng.randrange(len(legal))])
print("KL", float(np.mean(kls)) if kls else 0.0)
"""


def run_py(code, env=None, timeout=1800):
    e = dict(os.environ)
    e.update({"NET": "conv", "CONV_CH": "32", "CONV_BLOCKS": "3"})
    e.update(env or {})
    return subprocess.run([".venv/bin/python", "-u", "-c", code], cwd=ROOT, env=e,
                          timeout=timeout, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)


def sh(cmd, env=None, timeout=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run(cmd, shell=True, cwd=ROOT, env=e, timeout=timeout,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"round": 0, "lr": 1e-4, "best": None, "best_score": -1.0}


def save_state(s):
    json.dump(s, open(STATE, "w"), ensure_ascii=False, indent=1)


def eval_greedy(weight, games=20, sims=120):
    r = run_py(EVAL_CODE.format(weight=weight, games=games, sims=sims),
               env={"CSEARCH": "1", "XQ_SEARCH_WEIGHTS": "/root/xiangqi-c/xq_weights.bin"},
               timeout=2400)
    score = draw = None
    for line in r.stdout.splitlines():
        if line.startswith("SCORE"):
            p = line.split()
            score, draw = float(p[1]), float(p[3])
    return score, draw, r.stdout


def measure(weight, sims=240, openings=20):
    """固定开局 40 局对贪心（C 搜索），返回 (得分, 和棋率, 原始输出)。"""
    env = {"CSEARCH": "1", "XQ_SEARCH_WEIGHTS": "/root/xiangqi-c/xq_weights.bin",
           "NET": "conv", "CONV_CH": "32", "CONV_BLOCKS": "3"}
    r = sh(f"nice -n 10 .venv/bin/python scripts/measure_c.py {weight} 1 {sims} {openings}",
           env=env, timeout=3600)
    score = draw = None
    for line in r.stdout.splitlines():
        if line.startswith("MEASURE"):
            p = dict(kv.split("=") for kv in line.split()[1:])
            score = float(p["score"])
            draw = float(p["draw"])
    return score, draw, r.stdout


def kl_vs(a, b, n=12):
    r = run_py(KL_CODE.format(a=a, b=b, n=n), timeout=600)
    for line in r.stdout.splitlines():
        if line.startswith("KL"):
            return float(line.split()[1])
    return None


def main(max_rounds=30, minutes=20):
    os.makedirs(BASE, exist_ok=True)
    st = load_state()
    if not os.path.exists(INCUMBENT):
        shutil.copy(os.path.join(ROOT, "runs/conv12/model.npz"), INCUMBENT)
    if st["best"] is None:
        st["best"] = INCUMBENT
    if not os.path.exists(LEDGER):
        with open(LEDGER, "w") as fh:
            fh.write("round\tlr\tscore\tdraw\tkl\tkeep\tseconds\n")

    for _ in range(max_rounds):
        st["round"] += 1
        r = st["round"]
        run = os.path.join(ROOT, f"runs/n{r}")
        os.makedirs(os.path.join(run, "games"), exist_ok=True)
        os.makedirs(os.path.join(run, "queue"), exist_ok=True)
        shutil.copy(st["best"], os.path.join(run, "model.npz"))
        shutil.copy(st["best"], os.path.join(run, "best.npz"))

        t0 = time.time()
        env = {
            "RUN": f"runs/n{r}", "CSEARCH": "1", "LR": str(st["lr"]),
            "NET": "conv", "CONV_CH": "32", "CONV_BLOCKS": "3",
            "STEPS": "8", "MINBUF": "3000", "DIRI": "0.1", "MIX": "0.1",
            "TILT": "0.5", "POLW": "0.1", "ANCHOR": "0.3", "Q": "1",
            "EVAL_EVERY": "999999", "GATE_EVERY": "999999",
        }
        sh(f"bash scripts/run_deep8.sh {minutes / 60.0} 240 9999 240 3",
           env=env, timeout=minutes * 60 + 900)

        # 尺子：20 个固定开局 × 红黑各一 = 40 局，对一步贪心，C 搜索（与 Python 逐着法等价）
        kl = kl_vs(os.path.join(run, "model.npz"), st["best"])
        score, draw, out = measure(os.path.join(run, "model.npz"))
        if score is None:
            score, draw = -1.0, -1.0
        keep = st["best_score"] < 0 or score >= st["best_score"] - 0.02
        if keep:
            st["best_score"] = max(st["best_score"], score)
            shutil.copy(os.path.join(run, "model.npz"), INCUMBENT)
            shutil.copy(os.path.join(run, "model.npz"),
                        os.path.join(BASE, f"best_r{r}.npz"))
            st["best"] = INCUMBENT
        else:
            st["lr"] = max(st["lr"] / 2, 2e-5)
        save_state(st)
        with open(LEDGER, "a") as fh:
            fh.write(f"{r}\t{st['lr']:.2e}\t{score:.3f}\t{draw:.3f}\t"
                     f"{(kl if kl is not None else -1):.3f}\t{int(keep)}\t"
                     f"{time.time() - t0:.0f}\n")
        print(f"[第{r}轮] 得分 {score:.3f} 和棋 {draw:.2f} KL {kl} 保留={keep} "
              f"lr={st['lr']:.1e}", flush=True)

    print("夜间链路结束", flush=True)


if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    mins = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    main(rounds, mins)
