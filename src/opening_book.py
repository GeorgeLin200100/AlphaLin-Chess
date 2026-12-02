"""开局库：按 FEN 查经典体系的下一手。

库由 scripts/make_opening_book.py 生成，内容是人工整理的经典开局路线（中炮对屏风马、
顺炮、列炮、仙人指路、飞相局、起马局、过宫炮、士角炮、单提马、中炮三兵）。
不是引擎输出，属于人类棋谱知识。

用法:
    from opening_book import book_move
    mv = book_move(board)          # 返回 (frm,to) 或 None
"""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "..", "book.json")

_BOOK = None
_PATH = None


def load(path=None):
    global _BOOK, _PATH
    p = path or os.environ.get("AB_BOOK") or DEFAULT_PATH
    if _BOOK is not None and _PATH == p:
        return _BOOK
    try:
        _BOOK = json.load(open(p))
        _PATH = p
    except Exception:
        _BOOK = {}
        _PATH = p
    return _BOOK


def book_move(board, rng=None):
    """棋盘在库内就返回一个库着法，否则 None。"""
    book = load()
    if not book:
        return None
    ent = book.get(board.fen())
    if not ent or not ent.get("moves"):
        return None
    moves = ent["moves"]
    if len(moves) == 1:
        return tuple(moves[0])
    r = rng or random
    return tuple(moves[r.randrange(len(moves))])


def in_book(board):
    ent = load().get(board.fen())
    return bool(ent and ent.get("moves"))
