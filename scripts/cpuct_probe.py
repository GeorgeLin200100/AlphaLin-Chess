"""同一份权重，只改 PUCT 的探索常数，看"棋力差"是不是因为价值变尖、搜索过早收敛。"""
import sys, statistics, os
sys.path.insert(0, "src")
from nn import Net
from xiangqi import Board, START_FEN, RED, BLACK
from evaluate import UciEngine
from mcts import search

ENG = "/root/engines/pikafish/Pikafish-Linux-x86-64-universal"


def one_game(net, sims, cp, our_side, nodes=300):
    eng = UciEngine(path=ENG, nodes=nodes, rank_base=0)
    b = Board(START_FEN)
    iccs = []
    while b.result() is None and b.move_count < 240:
        if b.side == our_side:
            v, _ = search(b, net, sims=sims, c_puct=cp, use_q=True, safety=True)
            if not v:
                break
            mv = max(v.items(), key=lambda kv: kv[1])[0]
        else:
            mv = eng.parse(eng.bestmove(iccs))
            if mv is None:
                break
        iccs.append(eng.fmt(*mv))
        b.make(*mv)
    res = b.result()
    plies = b.move_count
    eng.close()
    return res, plies


if __name__ == "__main__":
    ckpt = sys.argv[1]
    sims = int(sys.argv[2])
    for cp in [float(x) for x in sys.argv[3].split(",")]:
        net = Net.load(ckpt)
        pl, res = [], []
        for g in range(6):
            side = RED if g % 2 == 0 else BLACK
            r, n = one_game(net, sims, cp, side)
            pl.append(n)
            res.append(r if side == RED else -r)
        print(f"c_puct={cp}: 中位 {statistics.median(pl):.0f} 手，结果 {res}", flush=True)
