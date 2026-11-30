#!/usr/bin/env python3
"""规则引擎对拍：拿 Pikafish 当标准答案，逐个局面对比合法着法集合。

两种模式：
  python scripts/rule_audit.py --random 30 --plies 40     # 随机对局，每步对比
  python scripts/rule_audit.py --cases                    # 手写边界局面

对比的是"合法着法集合"，不是数量——数量碰巧相同会漏 bug。
"""
import argparse
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from xiangqi import Board, START_FEN, RED, BLACK   # noqa: E402
from evaluate import move_to_iccs, iccs_to_move     # noqa: E402

PIKA = "/root/engines/pikafish/Pikafish-Linux-x86-64-universal"


class Pika:
    """只要 perft 1 的着法集合，用 FEN 定位局面。"""

    def __init__(self, path=PIKA):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                  cwd=os.path.dirname(os.path.abspath(path)))
        self._send("uci")
        self._send("isready")

    def _send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def moveset(self, fen):
        self._send(f"position fen {fen}")
        self._send("go perft 1")
        s = set()
        while True:
            line = self.p.stdout.readline()
            if not line:
                self.close()
                self.__init__()          # 引擎拒收这个局面就重启，别让整轮挂掉
                return None
            line = line.strip()
            if line.startswith("Nodes searched"):
                return s
            if line[:1].isalpha() and ":" in line:
                mv = line.split(":")[0].strip()
                if iccs_to_move(mv, base=0):
                    s.add(mv)

    def close(self):
        try:
            self._send("quit")
        except Exception:
            pass
        self.p.kill()


def our_moveset(board):
    return {move_to_iccs(f, t, base=0) for (f, t) in board.legal_moves()}


def check_position(pika, board, tag, verbose=False):
    """返回 (是否一致, 我方独有, 皮卡鱼独有)。"""
    fen = board.fen()
    theirs = pika.moveset(fen)
    if theirs is None:
        return None, set(), set()
    ours = our_moveset(board)
    if ours == theirs:
        if verbose:
            print(f"  {tag}: {len(ours)} 个着法 一致")
        return True, set(), set()
    return False, ours - theirs, theirs - ours


def report(tag, board, only_ours, only_theirs):
    print(f"\n### 不一致：{tag}")
    print(f"  FEN {board.fen()}")
    print(f"  轮 {('红' if board.side == RED else '黑')}走")
    if only_ours:
        print(f"  我方多出 {len(only_ours)} 个: {sorted(only_ours)[:8]}")
    if only_theirs:
        print(f"  我方缺少 {len(only_theirs)} 个: {sorted(only_theirs)[:8]}")


def random_play(pika, n_games, plies, seed=1):
    rng = random.Random(seed)
    bad = 0
    checked = 0
    for g in range(n_games):
        b = Board(START_FEN)
        for ply in range(plies):
            ok, o, t = check_position(pika, b, f"对局{g+1} 第{ply}手前")
            if ok is None:
                print(f"  皮卡鱼拒收局面，跳过：{b.fen()}")
                break
            checked += 1
            if not ok:
                report(f"对局{g+1} 第{ply}手前", b, o, t)
                bad += 1
                break
            legal = list(b.legal_moves())
            if not legal:
                break
            b.make(*rng.choice(legal))
        print(f"对局 {g+1}/{n_games} 完成（累计核对 {checked} 个局面，异常 {bad}）", flush=True)
    print(f"\n合计核对 {checked} 个局面，不一致 {bad} 个")


CASES = [
    ("起始局面", START_FEN),
    ("卒将军：黑卒 d3 对红帅 d2", "4k4/9/9/9/9/9/3p5/3K5/9/9 w"),
    ("兵将军：红兵 d8 对黑将 d9", "3k5/3P5/9/9/9/9/9/9/9/4K4 b"),
    ("黑卒未过河不能横吃", "4k4/9/9/9/3Rp4/9/9/9/9/4K4 b"),
    ("红兵未过河不能横吃", "4k4/9/9/9/9/3rP4/9/9/9/4K4 w"),
    ("红兵过河可横吃黑车", "4k4/9/9/9/3rP4/9/9/9/9/4K4 w"),
    ("马腿被塞", "3k5/9/9/3P5/3N5/9/9/9/9/4K4 w"),
    ("马腿未塞", "3k5/9/9/9/3N5/9/9/9/9/4K4 w"),
    ("象眼被塞", "3k5/9/9/9/9/2B6/1R7/9/9/4K4 w"),
    ("士在 d0 只能走 e1", "3k5/9/9/9/9/9/9/9/9/3AK4 w"),
    ("帅不能出九宫", "3k5/9/9/9/9/9/9/9/9/4K4 w"),
    ("炮有架将军（黑被将军，必须应将）", "4k4/9/9/9/4P4/9/9/9/4C4/4K4 b"),
    ("炮无架不能吃", "3k5/9/9/9/9/9/9/9/4C4/4K4 w"),
    ("兵让开导致将帅照面（应禁止）", "4k4/9/9/9/4P4/9/9/9/9/4K4 w"),
]


def run_cases(pika):
    bad = 0
    for name, fen in CASES:
        try:
            b = Board(fen)
        except Exception as e:
            print(f"{name}: 我们的 FEN 解析失败 {e!r}")
            bad += 1
            continue
        ok, o, t = check_position(pika, b, name)
        if ok is None:
            print(f"跳过  {name}: 皮卡鱼拒收该局面（本方 FEN {b.fen()}）")
            bad += 1
            continue
        if ok:
            print(f"一致  {name}: {len(our_moveset(b))} 个着法")
        else:
            report(name, b, o, t)
            bad += 1
    print(f"\n边界用例 {len(CASES)} 个，不一致 {bad} 个")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--plies", type=int, default=30)
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    pika = Pika()
    try:
        if args.cases:
            run_cases(pika)
        if args.random:
            random_play(pika, args.random, args.plies, args.seed)
    finally:
        pika.close()


if __name__ == "__main__":
    main()
