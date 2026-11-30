#!/usr/bin/env python3
"""正确性检查：钉住审计发现的两个 P0，外加几条已被验证的关键不变量。

用法:
    ./.venv/bin/python tests/test_correctness.py          # 全部（perft 只到 3）
    ./.venv/bin/python tests/test_correctness.py --perft4 # 加上 perft 4（慢，约数分钟）

退出码：全过 0，有失败 1。Daisy 修完后应先跑这个。
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from xiangqi import (Board, START_FEN, repetition_verdict, encode_planes,
                     mirror_move_index, RED, BLACK, perft as xq_perft)

FAILED = []
PASSED = []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail and not cond else ""))


# ---------------------------------------------------------------- P0-1
def test_first_mover_parity():
    """走子方奇偶：n 手之后 len(h_list)=n+1，故第一步走子方 = side*(-1)**(len-1)。"""
    b = Board(START_FEN)
    ok = True
    for step in range(6):
        n = len(b.h_list)
        derived = b.side * (-1) ** (n - 1)
        if derived != RED:
            ok = False
            print(f"      第 {step} 步: len(h_list)={n} side={b.side} → 推出首手为 {derived}，应为 RED")
        mvs = b.legal_moves()
        if not mvs:
            break
        b.make(*mvs[0])
    check("P0-1 首手走子方奇偶推导", ok)


def test_repetition_blames_repeater():
    """单方重复：红方两段同一着法、黑方两段不同 → 应判红负。

    h_list 放 3 次同一局面，history 放 [红,黑_a,红,黑_b]：
    seg1=[红,黑_a]、seg2=[红,黑_b] → 红复读、黑变招 → 返回 -RED。
    """
    b = Board(START_FEN)
    b.h = 7
    b.h_list = [7, 3, 7, 4, 7]
    r = (10, 11)
    b1, b2 = (20, 21), (30, 31)
    b.history = [r, b1, r, b2]
    v = repetition_verdict(b)
    check("P0-1 单方重复判负方 = 复读者", v == -RED,
          f"repetition_verdict 返回 {v}，正确应为 {-RED}（红方复读 → 红负）")


# ---------------------------------------------------------------- P0-2
def test_copy_preserves_history_and_features():
    b = Board(START_FEN)
    for _ in range(4):
        mvs = b.legal_moves()
        if not mvs:
            break
        b.make(*mvs[0])
    c = b.copy()
    check("P0-2 copy 保留 history", len(c.history) == len(b.history),
          f"原盘 {len(b.history)} 条，copy {len(c.history)} 条")
    x0, x1 = encode_planes(b), encode_planes(c)
    check("P0-2 copy 后特征一致", int(x0.sum()) == int(x1.sum()),
          f"原盘非零 {int(x0.sum())}，copy {int(x1.sum())}（差值=平面 16/17）")
    check("P0-2 copy 后局面哈希一致", b.h == c.h)


# ---------------------------------------------------------------- 不变量
def test_mirror_involution():
    bad = [i for i in range(90 * 90) if mirror_move_index(mirror_move_index(i)) != i]
    check("镜像索引自逆（8100 全覆盖）", not bad, f"{len(bad)} 个不自逆，如 {bad[:5]}")


def test_perft(depth4=False):
    expect = {1: 44, 2: 1920, 3: 79666, 4: 3290240}
    for d in ([1, 2, 3, 4] if depth4 else [1, 2, 3]):
        got = xq_perft(Board(START_FEN), d)
        check(f"perft({d}) = {expect[d]}", got == expect[d], f"实得 {got}")


def test_make_unmake_roundtrip():
    b = Board(START_FEN)
    mvs = b.legal_moves()[:12]
    ok = True
    for mv in mvs:
        before = (b.fen(), b.h, len(b.h_list), len(b.history))
        cap = b.make(*mv)
        b.unmake()
        after = (b.fen(), b.h, len(b.h_list), len(b.history))
        if before != after:
            ok = False
            print(f"      着法 {mv} make/unmake 不可逆")
    check("make/unmake 可逆", ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perft4", action="store_true")
    a = ap.parse_args()

    print("=" * 60)
    print("P0-1 重复判定")
    test_first_mover_parity()
    test_repetition_blames_repeater()
    print("P0-2 copy 语义")
    test_copy_preserves_history_and_features()
    print("不变量")
    test_mirror_involution()
    test_make_unmake_roundtrip()
    print("规则引擎")
    test_perft(a.perft4)

    print("=" * 60)
    print(f"通过 {len(PASSED)}，失败 {len(FAILED)}")
    for n in FAILED:
        print("  FAIL:", n)
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
