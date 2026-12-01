"""用 alpha-beta（C）当自博弈的搜索器，产出与 MCTS 兼容的访问分布。

为什么要换：MCTS 生成的策略目标来自一个平庸的搜索，网络一直在模仿它，
四次实验里"数据更多、损失更低、棋力更差"。AB 现在明显更强（对 Fairy 1350
能赢、对皮卡鱼 300 节点能撑 100 手以上），用它当老师，标签质量会高一档。

接口与 mcts.search 对齐：返回 (visits: {(frm,to): 权重}, root_value∈[-1,1])。
"""
import ctypes
import os

import numpy as np

LIB = os.environ.get("AB_LIB", "/root/xiangqi-c/libxq_ab2.so")
NODES = int(os.environ.get("AB_NODES", "100000"))
TEMP_CP = float(os.environ.get("AB_TEMP_CP", "40"))     # 分数差的温度（百分制）
DEPTH = int(os.environ.get("AB_DEPTH", "12"))

_lib = None


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(LIB)
        L.xq_load.argtypes = [ctypes.c_char_p]
        L.xq_load.restype = ctypes.c_int
        L.xq_ab_root.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_long,
                                 ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                 ctypes.c_int]
        L.xq_ab_root.restype = ctypes.c_int
        _lib = L
    return _lib


def load_weights(path="/root/xiangqi-c/xq_weights.bin"):
    if not lib().xq_load(path.encode()):
        raise RuntimeError(f"AB 载入权重失败：{path}")


def search(board, nodes=None, temp_cp=None):
    """返回 (visits, root_value)。visits 是"权重"，与 MCTS 的访问次数同用途。"""
    nodes = NODES if nodes is None else nodes
    temp_cp = TEMP_CP if temp_cp is None else temp_cp
    L = lib()
    mvs = (ctypes.c_int * 128)()
    scs = (ctypes.c_int * 128)()
    n = L.xq_ab_root(board.fen().encode(), DEPTH, nodes, mvs, scs, 128)
    if n <= 0:
        return {}, 0.0
    best = max(scs[i] for i in range(n))
    pairs = {}
    for i in range(n):
        w = float(np.exp((scs[i] - best) / max(temp_cp, 1.0)))
        pairs[(mvs[i] // 100, mvs[i] % 100)] = w
    val = float(np.tanh(best / 600.0))
    return pairs, val
