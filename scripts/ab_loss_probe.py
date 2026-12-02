"""对引擎的失败方式诊断：逐手记录子力差，看我们是"送子输"还是"被磨死"。
用法: AB_ENG=/usr/games/fairy-stockfish AB_ENG_ELO=1350 AB_LIMIT=100000 \
      .venv/bin/python scripts/ab_loss_probe.py runs/conv12/model.npz 4
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from evaluate import UciEngine
from gauntlet import make_openings
from xiangqi import PIECE_VALUE, RED, Board, START_FEN, material, material_diff

ENG = os.environ.get("AB_ENG", "/usr/games/fairy-stockfish")
ENG_ELO = int(os.environ.get("AB_ENG_ELO", "1350"))


def load_ab():
    import ctypes

    lib = ctypes.CDLL(os.environ.get("AB_LIB", "/root/xiangqi-c/libxq_ab2.so"))
    lib.xq_ab_root.restype = ctypes.c_int
    lib.xq_ab_root.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_long,
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    return lib


def ab_move(L, b, nodes):
    import ctypes

    mv = (ctypes.c_int * 256)()
    sc = (ctypes.c_int * 256)()
    n = L.xq_ab_root(b.fen().encode(), 12, nodes, mv, sc, 256)
    if n <= 0:
        return None
    return (mv[0] // 100, mv[0] % 100)


def main(ckpt, games=4):
    from mcts_c import reload_from_checkpoint

    reload_from_checkpoint(ckpt, "/root/xiangqi-c/xq_weights.bin")
    L = load_ab()
    nodes = int(os.environ.get("AB_LIMIT", "100000"))
    openings = make_openings(max(2, games // 2), 4, 777)
    for g in range(games):
        side = RED if g % 2 == 0 else -RED
        eng = UciEngine(path=ENG, nodes=300, rank_base=0 if "pikafish" in ENG.lower() else 1,
                        elo=ENG_ELO)
        b = Board(START_FEN)
        moves = []
        for m in openings[g // 2]:
            b.make(*m)
            moves.append(m)
        drops, gifts = [], []
        while b.result() is None and b.move_count < 240:
            if b.side == side:
                before = material_diff(b)
                mv = ab_move(L, b, nodes)
                if mv is None:
                    break
                moves.append(mv)
                b.make(*mv)
                # 真正的"送子"判据：我们走完之后，是否有 ≥2 分的子处于"被吃且没等价保护"
                hang = []
                for sq, pc in enumerate(b.sq):
                    if pc is None or pc[1] != side:
                        continue
                    if PIECE_VALUE[pc[0]] < 2.0:
                        continue
                    if b.attacked(sq, -side) and not b.attacked(sq, side):
                        hang.append((pc[0], PIECE_VALUE[pc[0]]))
                if hang:
                    drops.append((b.move_count, hang))
            else:
                mv = eng.parse(eng.bestmove([eng.fmt(f, t) for f, t in moves]))
                if mv is None:
                    break
                before = material_diff(b)
                victim = b.sq[mv[1]]
                moves.append(mv)
                b.make(*mv)
                d = material_diff(b) - before
                if victim is not None and abs(d) >= 2.0:
                    gifts.append((b.move_count, round(d, 1)))

        ours = material(b, side) - material(b, -side)
        print(f"第{g+1}局 {'红' if side == RED else '黑'}方: {b.move_count} 手，终局子力差 {ours:+.1f}，"
              f"我们让出≥2分 {len(drops)} 次 {drops[:5]}，对方吃≥2分 {len(gifts)} 次 {gifts[:5]}")
        eng.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/conv12/model.npz",
         int(sys.argv[2]) if len(sys.argv) > 2 else 4)
