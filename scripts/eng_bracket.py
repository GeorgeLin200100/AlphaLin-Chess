"""引擎对引擎：把皮卡鱼 N 节点夹到 Fairy-Stockfish 的 UCI_Elo 标尺上。

注意两个引擎的坐标基不同（皮卡鱼 a0..i9，Fairy a1..i10），
所以内部只存 (from,to)，喂给谁就用谁的 fmt 重新拼历史。
"""
import sys
sys.path.insert(0, "src")
from xiangqi import Board, START_FEN, RED
from evaluate import UciEngine

PIKA = "/root/engines/pikafish/Pikafish-Linux-x86-64-universal"
FAIRY = "/usr/games/fairy-stockfish"


def game(pika_nodes, fairy_elo, pika_is_red, max_ply=240):
    pika = UciEngine(path=PIKA, nodes=pika_nodes, rank_base=0)
    fairy = UciEngine(path=FAIRY, elo=fairy_elo, rank_base=1)
    board = Board(START_FEN)
    moves = []
    while board.result() is None and board.move_count < max_ply:
        eng = pika if (board.side == RED) == pika_is_red else fairy
        hist = [eng.fmt(f, t) for f, t in moves]
        mv = eng.parse(eng.bestmove(hist))
        if mv is None:
            break
        moves.append(mv)
        board.make(*mv)
    res, plies = board.result(), board.move_count
    pika.close(); fairy.close()
    return res, plies


if __name__ == "__main__":
    nodes = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    elos = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1350,1800").split(",")]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    for elo in elos:
        score, rows = 0.0, []
        for i in range(n):
            pika_red = (i % 2 == 0)
            res, plies = game(nodes, elo, pika_red)
            if res is None:            # 240 手未分胜负：按和棋算
                r = 0
            else:
                r = res if pika_red else -res
            score += 0.5 if r == 0 else (1.0 if r > 0 else 0.0)
            rows.append((r, plies))
        print(f"皮卡鱼{nodes}节点 vs Fairy(Elo {elo}): 得分 {score/n:.2f} 逐局 {rows}", flush=True)
