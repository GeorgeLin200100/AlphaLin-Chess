"""用自家深搜把开局库扩密：不只覆盖"对手也走理论"的情况。

对书里每个局面（轮到我们走），先按书走出我们的着法，得到对手应走的局面；
在那个局面上跑我们的根搜索，取对手评分最高的 K 种应手，再对每个应手后的局面
用搜索给出我们的着法，写回书里。逐层重复。

全程只用自家引擎，不碰外部引擎。

用法: python scripts/expand_book.py --book book.json --levels 2 --topk 3 --nodes 200000
"""
import argparse
import ctypes
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from xiangqi import Board  # noqa: E402

LIB = os.environ.get("AB_LIB", "/root/xiangqi-c/libxq_ab2.so")


def load_lib():
    L = ctypes.CDLL(LIB)
    L.xq_load.argtypes = [ctypes.c_char_p]
    L.xq_load(b"/root/xiangqi-c/xq_weights.bin")
    L.xq_ab_root.restype = ctypes.c_int
    L.xq_ab_root.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_long,
                             ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    return L


def root_candidates(L, board, nodes, depth=12):
    mv = (ctypes.c_int * 256)()
    sc = (ctypes.c_int * 256)()
    n = L.xq_ab_root(board.fen().encode(), depth, nodes, mv, sc, 256)
    out = []
    for i in range(max(0, n)):
        out.append(((mv[i] // 100, mv[i] % 100), sc[i]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default="book.json")
    ap.add_argument("--levels", type=int, default=2)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--nodes", type=int, default=200000)
    args = ap.parse_args()

    L = load_lib()
    book = json.load(open(args.book))
    frontier = list(book.keys())
    print(f"起始 {len(frontier)} 个局面，扩 {args.levels} 层", flush=True)
    added = 0
    for lvl in range(args.levels):
        nxt = []
        for fen in frontier:
            ent = book.get(fen)
            if not ent or not ent.get("moves"):
                continue
            our = tuple(ent["moves"][0])
            b = Board(fen)
            if our not in b.legal_moves():
                continue
            b.make(*our)                      # 现在轮到对手
            for (reply, _s) in root_candidates(L, b, args.nodes)[: args.topk]:
                b2 = Board(b.fen())
                if reply not in b2.legal_moves():
                    continue
                b2.make(*reply)               # 又轮到我们
                key = b2.fen()
                if key in book and book[key].get("moves"):
                    continue
                cands = root_candidates(L, b2, args.nodes)
                if not cands:
                    continue
                book[key] = {"moves": [list(cands[0][0])], "line": f"expand-L{lvl+1}"}
                nxt.append(key)
                added += 1
        print(f"第 {lvl+1} 层：新增 {len(nxt)} 个局面，累计 {len(book)}", flush=True)
        frontier = nxt
        if not frontier:
            break
    json.dump(book, open(args.book, "w"), ensure_ascii=False, indent=1)
    print(f"完成：书里共 {len(book)} 个局面（新增 {added}）", flush=True)


if __name__ == "__main__":
    main()
