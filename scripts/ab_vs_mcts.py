"""alpha-beta（C）对 MCTS（C），同一批开局、红黑交替，比棋力。

两边都用 conv12 的权重、同样的评估（网络 + 王安全 0.05）。
AB 用"网络评估次数上限"当预算，MCTS 用模拟数当预算，尽量对齐算力。
"""
import sys, ctypes, random, statistics
sys.path.insert(0, "src")
from xiangqi import Board, START_FEN, RED, resign_verdict, material
from gauntlet import make_openings
import mcts_c

LIB_AB = "/root/xiangqi-c/libxq_ab.so"
CKPT = sys.argv[1] if len(sys.argv) > 1 else "runs/conv12/model.npz"


def load_ab():
    L = ctypes.CDLL(LIB_AB)
    L.xq_load.argtypes = [ctypes.c_char_p]
    assert L.xq_load(b"/root/xiangqi-c/xq_weights.bin")
    L.xq_ab.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_long,
                        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    L.xq_ab.restype = ctypes.c_int
    return L


def ab_move(L, board, depth=6, limit=1500):
    b = ctypes.c_int()
    s = ctypes.c_int()
    L.xq_ab(board.fen().encode(), depth, limit, ctypes.byref(b), ctypes.byref(s))
    if b.value < 0:
        return None
    return (b.value // 100, b.value % 100)


def play(L, ab_side, start_moves, sims=1440, limit=1500, max_ply=160):
    b = Board(START_FEN)
    for mv in start_moves:
        b.make(*mv)
    while b.result() is None and b.move_count < max_ply:
        if b.side == ab_side:
            mv = ab_move(L, b, 6, limit)
        else:
            visits, _ = mcts_c.search(b, sims=sims, safety=True, use_q=True)
            mv = max(visits.items(), key=lambda kv: kv[1])[0] if visits else None
        if mv is None:
            break
        b.make(*mv)
    res = b.result()
    if res is None:
        res = resign_verdict(b, 0.0)      # 到点：按子力判和/胜
        res = 0 if res is None else res
    return res, b.move_count


if __name__ == "__main__":
    import mcts_c as mc
    mc.reload_from_checkpoint(CKPT, "/root/xiangqi-c/xq_weights.bin")
    L = load_ab()
    n_open = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    openings = make_openings(20, 4, 777)[:n_open]
    score = w = d = l = 0
    plies = []
    for i, mv in enumerate(openings):
        for k, ab_red in enumerate((True, False)):
            ab_side = RED if ab_red else -RED
            res, n = play(L, ab_side, mv)
            r = 0 if res == 0 else (res if ab_side == RED else -res)
            plies.append(n)
            if r > 0:
                w += 1; score += 1
            elif r == 0:
                d += 1; score += 0.5
            else:
                l += 1
            print(f"第{i+1}局 AB执{'红' if ab_red else '黑'}: {res:+d} {n} 手", flush=True)
    tot = w + d + l
    print(f"AB 对 MCTS: {w}胜 {d}和 {l}负，得分 {score/tot:.3f}，中位 {statistics.median(plies):.0f} 手")
