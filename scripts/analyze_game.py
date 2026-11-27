"""把一局回放摊开看：每步的子力变化、被白吃的位置、结尾在干什么。

用法: .venv/bin/python scripts/analyze_game.py runs/tilt1/games/xxx.json [--tail 12]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from xiangqi import Board, START_FEN, PIECE_VALUE, TYPE_CHARS, RED  # noqa: E402

CN = {"R": "车", "N": "马", "B": "象", "A": "士", "K": "帅", "C": "炮", "P": "兵"}
CN_B = {"R": "车", "N": "马", "B": "象", "A": "士", "K": "将", "C": "炮", "P": "卒"}


def name(p):
    t, side = p
    return (CN if side == RED else CN_B)[TYPE_CHARS[t]]


def sq(i):
    return f"{chr(97 + i % 9)}{i // 9 + 1}"


def mat(b):
    d = 0.0
    for p in b.sq:
        if p:
            d += PIECE_VALUE[p[0]] if p[1] == RED else -PIECE_VALUE[p[0]]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--tail", type=int, default=10)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    d = json.load(open(args.path))
    moves = [(m["frm"], m["to"]) for m in d["moves"]]
    b = Board(START_FEN)
    rows = []
    for i, (frm, to) in enumerate(moves, 1):
        piece = b.sq[frm]
        victim = b.sq[to]
        before = mat(b)
        b.make(frm, to)
        after = mat(b)
        rows.append({"ply": i, "side": "红" if piece[1] == RED else "黑",
                     "move": f"{name(piece)} {sq(frm)}→{sq(to)}",
                     "cap": name(victim) if victim else "",
                     "delta": round(after - before, 1), "mat": round(after, 1)})

    print(f"对局 {os.path.basename(args.path)}  共 {len(rows)} 手  "
          f"结果 {d.get('result')}  最后子力差 {rows[-1]['mat']:+.1f}")
    print("\n子力差轨迹（每 10 手一个采样）:")
    for r in rows:
        if r["ply"] % 10 == 0:
            print(f"  第{r['ply']:3d}手 {r['side']} {r['move']:16s} 子力差 {r['mat']:+6.1f}")

    big = [r for r in rows if abs(r["delta"]) >= 3]
    print(f"\n单步子力跳变 ≥3 的着法（{len(big)} 处）:")
    for r in big:
        print(f"  第{r['ply']:3d}手 {r['side']} {r['move']:16s} "
              f"吃{r['cap'] or '-':2s} 变化 {r['delta']:+.1f} → 子力差 {r['mat']:+.1f}")

    print(f"\n最后 {args.tail} 手:")
    for r in rows[-args.tail:]:
        print(f"  第{r['ply']:3d}手 {r['side']} {r['move']:16s} 吃{r['cap'] or '-':2s} "
              f"子力差 {r['mat']:+6.1f}")

    if args.full:
        print("\n完整着法:")
        for r in rows:
            print(f"  {r['ply']:3d} {r['side']} {r['move']}")


if __name__ == "__main__":
    main()
