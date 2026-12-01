"""看我们怎么输给皮卡鱼：逐手记子力，并检验"输的原因是不是送子"。

对每一次我们的走子，记录：
  before_worst: 走之前，对手有没有一步能净吃我们 2 分以上的子（=我们正被威胁）
  after_drop:   走完之后，子力差相对上一手掉了多少（>=2 说明这一手亏了子）
这样能把"自己送出去"和"被慢慢压死"分开统计。
"""
import sys, random
sys.path.insert(0, "src")
from nn import Net
from xiangqi import Board, START_FEN, RED, BLACK, material, PIECE_VALUE
from evaluate import UciEngine
from mcts import search

ENG = "/root/engines/pikafish/Pikafish-Linux-x86-64-universal"
VAL = PIECE_VALUE          # 键是棋子类型整数（1..7），不是字母


def worst_capture_for_opponent(b):
    """对手（走完这步之后轮到的一方）能净赚多少子力。"""
    me = b.side
    best = 0.0
    for f, t in b.legal_moves():
        if b.sq[t] is None or b.sq[t][1] == me:
            continue
        g = VAL[b.sq[t][0]]
        b.make(f, t)
        if b.attacked(t, -me):
            g -= VAL[b.sq[t][0]]
        b.unmake()
        best = max(best, g)
    return best


def play(net, nodes=300, sims=1440, our_side=RED, max_ply=240, seed=0):
    rng = random.Random(seed)
    eng = UciEngine(path=ENG, nodes=nodes, rank_base=0)
    b = Board(START_FEN)
    iccs, rows = [], []
    prev_d = material(b, RED) - material(b, BLACK)
    while b.result() is None and b.move_count < max_ply:
        if b.side == our_side:
            expos = worst_capture_for_opponent(b)
            v, _ = search(b, net, sims=sims, use_q=True, safety=True)
            if not v:
                break
            mv = max(v.items(), key=lambda kv: kv[1])[0]
            b.make(*mv)
            d = material(b, RED) - material(b, BLACK)
            drop = (prev_d - d) if our_side == RED else (d - prev_d)
            rows.append((b.move_count, expos, drop))
            prev_d = d
        else:
            best = eng.bestmove(iccs)
            mv = eng.parse(best)
            if mv is None:
                break
            b.make(*mv)
            prev_d = material(b, RED) - material(b, BLACK)
        iccs.append(eng.fmt(*mv))
    res = b.result()
    plies = b.move_count
    eng.close()
    return res, plies, rows


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/conv12/model.npz"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    sims = int(sys.argv[3]) if len(sys.argv) > 3 else 1440
    net = Net.load(ckpt)
    for g in range(n):
        side = RED if g % 2 == 0 else BLACK
        res, plies, rows = play(net, sims=sims, our_side=side, seed=g)
        blunders = [r for r in rows if r[2] >= 2]
        exposed = [r for r in rows if r[1] >= 2]
        print(f"第{g+1}局 我们执{'红' if side==RED else '黑'}: {plies} 手 结果 {res}")
        print(f"   送子手数（走完掉 2 分以上）: {len(blunders)} 次 "
              f"{[(p, round(dr,1)) for p, _, dr in blunders][:6]}")
        print(f"   走之前就已被威胁 ≥2 分的局面: {len(exposed)} 次")
        if blunders:
            print(f"   第一次送子在第 {blunders[0][0]} 手，掉 {blunders[0][2]:.1f} 分")
