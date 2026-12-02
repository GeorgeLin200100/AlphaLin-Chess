"""用自家深搜做开局书：对前 N 层、每种可能的局面，跑高节点搜索取最佳着法。

不借外部引擎，只把我们自己的搜索深度换成分支覆盖——用它消掉开局阶段的低级失子。
用法: AB_LIMIT=2000000 python scripts/mk_book.py 8 book.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import ctypes

from xiangqi import START_FEN, Board

NODES = int(os.environ.get("AB_LIMIT", "2000000"))


def load_lib():
    L = ctypes.CDLL(os.environ.get("AB_LIB", "/root/xiangqi-c/libxq_ab2.so"))
    L.xq_ab_root.restype = ctypes.c_int
    L.xq_ab_root.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_long,
                             ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    return L


def best(L, board, depth=14):
    mv = (ctypes.c_int * 256)()
    sc = (ctypes.c_int * 256)()
    n = L.xq_ab_root(board.fen().encode(), depth, NODES, mv, sc, 256)
    if n <= 0:
        return None, 0
    return (mv[0] // 100, mv[0] % 100), sc[0]


def main(plies=8, out="book.json"):
    L = load_lib()
    book = {}
    frontier = [Board(START_FEN)]
    for ply in range(plies):
        nxt = []
        for b in frontier:
            mv, sc = best(L, b)
            if mv is None:
                continue
            book[b.fen()] = {"mv": list(mv), "score": sc, "ply": ply}
            nb = Board(b.fen())
            nb.make(*mv)
            nxt.append(nb)          # 主线：每种开局只沿最佳着法往下走
        frontier = nxt
        print(f"第 {ply+1} 层：{len(nxt)} 个局面，累计 {len(book)} 条", flush=True)
        if not frontier:
            break
    json.dump(book, open(out, "w"), ensure_ascii=False)
    print("写入", out, len(book))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8,
         sys.argv[2] if len(sys.argv) > 2 else "book.json")
