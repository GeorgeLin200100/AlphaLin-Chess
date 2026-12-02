"""生成象棋开局库：把几大经典体系写成着法序列，验证合法性后存成 JSON。

坐标约定（本仓库）：sq = y*9 + x，y=0 是红方底线，y=9 是黑方底线，x=0..8 从红方左侧数。
红方：车(0,0)(8,0) 马(1,0)(7,0) 象(2,0)(6,0) 士(3,0)(5,0) 帅(4,0) 炮(1,2)(7,2) 兵 y=3
黑方：同上镜像在 y=9 / y=7 / y=6

用法: python scripts/make_opening_book.py [out.json]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from xiangqi import Board, START_FEN  # noqa: E402


def sq(x, y):
    return y * 9 + x


def mv(fx, fy, tx, ty):
    return (sq(fx, fy), sq(tx, ty))


# 红方常用着法
P5 = mv(7, 2, 4, 2)      # 炮二平五
P5_8 = mv(1, 2, 4, 2)    # 炮八平五
N2_3 = mv(7, 0, 6, 2)    # 马二进三
N8_7 = mv(1, 0, 2, 2)    # 马八进七
R1_2 = mv(8, 0, 7, 0)    # 车一平二
R9_8 = mv(0, 0, 1, 0)    # 车九平八
B3_5 = mv(6, 0, 4, 2)    # 相三进五
P7_1 = mv(2, 3, 2, 4)    # 兵七进一
P3_1 = mv(6, 3, 6, 4)    # 兵三进一
C2_4 = mv(7, 2, 3, 2)    # 炮二平四（士角炮）
C2_6 = mv(7, 2, 5, 2)    # 炮二平六（过宫炮）
C8_9 = mv(1, 2, 0, 2)    # 炮八平九

# 黑方常用着法
n8_7 = mv(7, 9, 6, 7)    # 马8进7
n2_3 = mv(1, 9, 2, 7)    # 马2进3
r9_8 = mv(8, 9, 7, 9)    # 车9平8
r1_2 = mv(0, 9, 1, 9)    # 车1平2
c8_5 = mv(7, 7, 4, 7)    # 炮8平5（顺手炮）
c2_5 = mv(1, 7, 4, 7)    # 炮2平5（列手炮）
p7_1 = mv(2, 6, 2, 5)    # 卒7进1
p3_1 = mv(6, 6, 6, 5)    # 卒3进1
b3_5 = mv(6, 9, 4, 7)    # 象3进5
b7_5 = mv(2, 9, 4, 7)    # 象7进5
a4_5 = mv(3, 9, 4, 8)    # 士4进5

LINES = [
    # 中炮对屏风马（最常见的主线）
    ["中炮对屏风马", [P5, n8_7, N2_3, r9_8, R1_2, n2_3, P7_1, p7_1, N8_7]],
    # 中炮对屏风马（黑先补中象）
    ["中炮对屏风马·补象", [P5, n8_7, N2_3, b3_5, R1_2, r9_8, P7_1, p3_1]],
    # 中炮对顺炮
    ["中炮对顺炮", [P5, c8_5, N2_3, n8_7, R1_2, n2_3, P7_1]],
    # 中炮对列炮（车要等马先动，否则被自己的马挡住）
    ["中炮对列炮", [P5, c2_5, N2_3, n2_3, R1_2, r1_2]],
    # 仙人指路
    ["仙人指路", [P7_1, n8_7, N8_7, p3_1, B3_5, b3_5]],
    # 飞相局
    ["飞相局", [B3_5, n8_7, N2_3, r9_8, R1_2, n2_3]],
    # 起马局
    ["起马局", [N2_3, p7_1, B3_5, n8_7, R1_2]],
    # 过宫炮
    ["过宫炮", [C2_6, n8_7, N2_3, r9_8, R1_2]],
    # 士角炮
    ["士角炮", [C2_4, n8_7, N2_3, r9_8, R1_2]],
    # 中炮对单提马（士4进5 是这套的典型补法）
    ["中炮对单提马", [P5, n8_7, N2_3, r9_8, R1_2, a4_5]],
    # 中炮三兵（红先挺七兵再上马，很常见的现代下法）
    ["中炮三兵", [P5, n8_7, P7_1, p3_1, N8_7, n2_3]],
]


def main(out="book.json"):
    book = {}
    bad = 0
    for name, moves in LINES:
        b = Board(START_FEN)
        path = []
        ok = True
        for i, m in enumerate(moves):
            legal = b.legal_moves()
            if m not in legal:
                print(f"[非法] {name} 第 {i+1} 手 {m} 不在合法着法里")
                ok = False
                bad += 1
                break
            b.make(*m)
            path.append(list(m))
            key = b.fen()
            # 同一局面若有多种书内选择，保留第一种；后续可人工扩展
            book.setdefault(key, {"moves": [], "line": name})
            if i + 1 < len(moves):
                nxt = moves[i + 1]
                nb = Board(b.fen())
                if nxt in nb.legal_moves():
                    if list(nxt) not in book[key]["moves"]:
                        book[key]["moves"].append(list(nxt))
        if ok:
            print(f"[OK] {name}: {len(moves)} 手")
    json.dump(book, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"写入 {out}：{len(book)} 个局面，非法线 {bad} 条")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "book.json")
