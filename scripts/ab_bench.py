"""alpha-beta 的对外口径：对一步贪心 40 局 + 对皮卡鱼 300 节点（看中位存活手数）。

两边都用同一份权重、同样的评估（网络 + 显式子力 + 王安全）。
"""
import sys, ctypes, random, statistics
import numpy as np
sys.path.insert(0, "src")
from xiangqi import Board, START_FEN, RED, resign_verdict
from evaluate import greedy_move, UciEngine
import random as _rnd
from gauntlet import make_openings
from opening_book import book_move

rng_book = _rnd.Random(9)
import mcts_c

import os
LIB = os.environ.get("AB_LIB", "/root/xiangqi-c/libxq_ab.so")
ENG = os.environ.get("AB_ENG", "/root/engines/pikafish/Pikafish-Linux-x86-64-universal")
ENG_ELO = int(os.environ.get("AB_ENG_ELO", "0"))


def load_ab():
    L = ctypes.CDLL(LIB)
    L.xq_load.argtypes = [ctypes.c_char_p]
    assert L.xq_load(b"/root/xiangqi-c/xq_weights.bin")
    L.xq_ab.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_long,
                        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    L.xq_ab.restype = ctypes.c_int
    return L


# 开局多给预算：诊断显示我们最早的失子出现在第 5-11 手，深一层比什么都值
OPEN_PLIES = int(os.environ.get("AB_OPEN_PLIES", "0"))
OPEN_LIMIT = int(os.environ.get("AB_OPEN_LIMIT", "0"))


AB_TEMP = float(os.environ.get("AB_TEMP", "0"))     # >0 时在根候选里按分数抽样（制造多样性）


def ab_move_sampled(L, board, limit):
    """根候选按 exp(Δscore/T) 抽样：标准开局下两盘棋才不会完全一样。"""
    mv = (ctypes.c_int * 256)()
    sc = (ctypes.c_int * 256)()
    n = L.xq_ab_root(board.fen().encode(), 12, limit, mv, sc, 256)
    if n <= 0:
        return None
    best = sc[0]
    ws = []
    for i in range(n):
        d = sc[i] - best
        ws.append(0.0 if d < -200 else float(np.exp(d / AB_TEMP)))
    tot = sum(ws)
    if tot <= 0:
        return (mv[0] // 100, mv[0] % 100)
    r = rng_book.random() * tot
    acc = 0.0
    for i, w in enumerate(ws):
        acc += w
        if acc >= r:
            return (mv[i] // 100, mv[i] % 100)
    return (mv[n - 1] // 100, mv[n - 1] % 100)


AB_THREADS = int(os.environ.get("AB_THREADS", "1"))


def ab_move(L, board, depth=12, limit=int(os.environ.get("AB_LIMIT", "1500"))):
    if OPEN_PLIES and OPEN_LIMIT and board.move_count < OPEN_PLIES:
        limit = OPEN_LIMIT
    b, s = ctypes.c_int(), ctypes.c_int()
    if AB_THREADS > 1:
        L.xq_ab_lazy.restype = ctypes.c_int
        L.xq_ab_lazy.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_long, ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        L.xq_ab_lazy(board.fen().encode(), depth, limit, AB_THREADS,
                     ctypes.byref(b), ctypes.byref(s))
    else:
        L.xq_ab(board.fen().encode(), depth, limit, ctypes.byref(b), ctypes.byref(s))
    return None if b.value < 0 else (b.value // 100, b.value % 100)


def vs_greedy(L, games=40, max_ply=240):
    rng = random.Random(1234)
    openings = make_openings(20, 4, 777)
    sc = w = d = l = 0
    plies = []
    for i, start in enumerate(openings):
        for ab_red in (True, False):
            side = RED if ab_red else -RED
            b = Board(START_FEN)
            for mv in start:
                b.make(*mv)
            while b.result() is None and b.move_count < max_ply:
                mv = ab_move(L, b) if b.side == side else greedy_move(b, rng)
                if mv is None:
                    break
                b.make(*mv)
            res = b.result()
            if res is None:
                res = resign_verdict(b, 0.0) or 0
            r = 0 if res == 0 else (res if side == RED else -res)
            plies.append(b.move_count)
            if r > 0:
                w += 1; sc += 1
            elif r == 0:
                d += 1; sc += 0.5
            else:
                l += 1
    print(f"AB 对贪心：{w}胜 {d}和 {l}负，得分 {sc/(w+d+l):.4f}，中位 {statistics.median(plies):.0f} 手", flush=True)


def vs_engine(L, nodes=300, games=int(os.environ.get("AB_GAMES", "10")), max_ply=240):
    """固定开局（和 measure_c 同一批），否则所有对局都是同一盘棋，没有分辨力。"""
    rows = []
    res_list = []
    std = os.environ.get("AB_START", "rand") == "std"     # std = 从标准开局起手
    openings = ([[ ] for _ in range(max(1, games // 2))] if std else
                make_openings(max(10, games // 2), 4, 777)[: max(1, games // 2)])
    use_book = os.environ.get("AB_BOOK_ON", "0") == "1"
    exit_p = float(os.environ.get("AB_BOOK_EXIT", "0.25"))
    # 用"书走到第几手就退出"制造差异：第 g 局退出的手数在 4/6/8/10 之间循环
    exit_plies = int(os.environ.get("AB_BOOK_EXIT_PLIES", "0"))
    use_temp = AB_TEMP > 0
    for g in range(games):
        side = RED if g % 2 == 0 else -RED
        eng = UciEngine(path=ENG, nodes=nodes, rank_base=0 if "pikafish" in ENG.lower() else 1,
                        elo=ENG_ELO, skill=(int(os.environ["AB_ENG_SKILL"])
                                            if os.environ.get("AB_ENG_SKILL") else None))
        b = Board(START_FEN)
        moves = []
        for mv in openings[g // 2]:
            b.make(*mv)
            moves.append(mv)
        while b.result() is None and b.move_count < max_ply:
            bm = None
            depth_ok = True
            if exit_plies:
                depth_ok = b.move_count < (4 + 2 * (g % 4))
            elif b.move_count < 4:
                depth_ok = False
            # 只在轮到我们走的时候查书，不能把对手也按在书上
            if use_book and depth_ok and b.side == side:
                bm = book_move(b, rng_book)
            if bm is not None and bm in b.legal_moves():
                mv = bm
            elif b.side == side:
                mv = (ab_move_sampled(L, b, int(os.environ.get("AB_LIMIT", "100000")))
                      if AB_TEMP > 0 else ab_move(L, b))
            else:
                mv = eng.parse(eng.bestmove([eng.fmt(f, t) for f, t in moves]))
            if mv is None:
                break
            moves.append(mv)
            b.make(*mv)
        res = b.result()
        if res is None:                      # 到点按子力裁定，不能一律当和棋
            res = resign_verdict(b, 5.0) or 0
        rows.append((res, b.move_count))
        res_list.append(res if side == RED else -res)
        eng.close()
    pl = [n for _, n in rows]
    score = sum(0.5 if r == 0 or r is None else (1.0 if r > 0 else 0.0) for r in res_list) / games
    tag = (f"skill{os.environ['AB_ENG_SKILL']}" if os.environ.get("AB_ENG_SKILL")
           else (f"Elo{ENG_ELO}" if ENG_ELO else f"{nodes}节点"))
    print(f"AB 对 {tag}：得分 {score:.3f}，中位 {statistics.median(pl):.0f} 手，逐局 {rows}", flush=True)


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/conv12/model.npz"
    what = sys.argv[2] if len(sys.argv) > 2 else "both"
    mcts_c.reload_from_checkpoint(ckpt, "/root/xiangqi-c/xq_weights.bin")
    L = load_ab()
    if what in ("both", "greedy"):
        vs_greedy(L)
    if what in ("both", "engine"):
        vs_engine(L)
