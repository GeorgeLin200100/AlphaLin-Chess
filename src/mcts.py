"""PUCT MCTS：懒拷贝棋盘（只在下降时 make/unmake）+ 只对合法着法取网络 logits。

单线程；每节点成本 ≈ 合法着法生成(~150us) + 网络(~10us)。
"""
import math
import os

import numpy as np

from xiangqi import (Board, encode_planes, encode_sparse, move_to_index,
                     adjudicate, repetition_verdict, resign_verdict, RED)
import quiescence

MAX_PLY = 300
# 连续 50 手无吃子就收：这类长段里双方一兵未动，纯倒腾
NO_CAPTURE_DRAW = 50
# 悬殊局面被规则收掉时判领先方胜（相当于认输）；0 = 关闭
RESIGN_LEAD = float(os.environ.get("RESIGN_LEAD", 0))
# 子力差距达到这个值时不判"双方倒腾和棋"，棋继续下；0 = 关闭
REP_DRAW_MIN_GAP = float(os.environ.get("REP_DRAW_MIN_GAP", 0))
# 和棋的"轻视分"：终局判和时按 −CONTEMPT 记（双方对称），逼搜索别轻易收和
CONTEMPT = float(os.environ.get("CONTEMPT", 0))
MATE_EPS = 0.02                # 将死价值随“离根多远”递减：越早杀越值钱，搜索会更愿意收线


class Node:
    __slots__ = ("parent", "move", "children", "P", "N", "W",
                 "expanded", "terminal", "tv", "depth")

    def __init__(self, parent=None, move=None, prior=1.0, depth=0):
        self.parent = parent
        self.move = move
        self.children = []
        self.P = prior
        self.N = 0
        self.W = 0.0
        self.expanded = False
        self.terminal = False
        self.tv = 0.0
        self.depth = depth

    def q(self):
        return self.W / self.N if self.N else 0.0


def expand(node, board, net, use_q=False):
    """在 board（就是 node 所在局面）上展开。返回该节点走子方视角的价值。"""
    moves = board.legal_moves()
    if not moves:
        # 将死/困毙：离根越远，负得越轻，于是“早点杀”在上层折算成更大的正值
        tv = -(1.0 - MATE_EPS * min(node.depth, 25))
        node.terminal, node.tv = True, tv
        return tv
    rep = repetition_verdict(board, min_gap_for_draw=REP_DRAW_MIN_GAP)
    if rep is not None:
        # 0 = 双方都在变招判和；±1 = 单方重复，复读的一方判负
        node.terminal = True
        node.tv = -CONTEMPT if rep == 0 else (1.0 if rep == board.side else -1.0)
        return node.tv
    if board.move_count >= MAX_PLY or board.move_count - board.last_capture >= NO_CAPTURE_DRAW:
        # 封顶和长时间无吃子：默认判和；开了 RESIGN_LEAD 时，悬殊局面判领先方胜
        res = resign_verdict(board, RESIGN_LEAD)
        node.terminal = True
        node.tv = (-CONTEMPT if res == 0 else (1.0 if res == board.side else -1.0))
        return node.tv

    idx = np.fromiter((move_to_index(f, t) for f, t in moves),
                      dtype=np.int64, count=len(moves))
    probs, value = net.evaluate_sparse(encode_sparse(board), idx)
    if use_q:
        value = quiescence.adjust(board, value)
    node.children = [Node(node, mv, float(p), node.depth + 1)
                     for mv, p in zip(moves, probs)]
    node.expanded = True
    return value


def select(node, c_puct):
    best, best_score = None, -1e9
    sqrt_total = math.sqrt(node.N + 1)
    for ch in node.children:
        score = -ch.q() + c_puct * ch.P * sqrt_total / (1 + ch.N)
        if score > best_score:
            best, best_score = ch, score
    return best


_CSEARCH = os.environ.get("CSEARCH", "0") == "1"


def search(board, net, sims=100, c_puct=1.6, dirichlet=0.0, rng=None, use_q=False,
           root_topk=0, force_boost=1.0, safety=False, safety_margin=1.0,
           dirichlet_mix=0.25):
    """返回 (visits: {(frm,to): n}, root_value)。不会修改传入的 board。"""
    if _CSEARCH:
        import mcts_c
        return mcts_c.search(board, sims=sims, c_puct=c_puct, dirichlet=dirichlet,
                             dirichlet_mix=dirichlet_mix, safety=safety,
                             use_q=use_q, max_ply=MAX_PLY,
                             no_cap_draw=NO_CAPTURE_DRAW, contempt=CONTEMPT,
                             resign_lead=RESIGN_LEAD)
    b = board.copy()
    root = Node()
    root_val = expand(root, b, net, use_q)
    if root.terminal:
        return {}, root_val

    if safety:
        # 硬规则过滤器：先算每个候选走完之后“对方能吃到的全部悬子”，
        # 能白赚 margin 以上的直接剔除；如果全都不合格，就保留损失最小的几个，
        # 不再像以前那样直接放弃过滤
        scored = sorted(((quiescence.forced_loss(b, c.move, safety_margin), c)
                         for c in root.children), key=lambda t: t[0])
        keep = [c for loss, c in scored if loss < safety_margin]
        if len(keep) < 3:
            keep = [c for _, c in scored[:3]]
        if len(keep) < len(root.children):
            root.children = keep
            tot = sum(c.P for c in root.children) or 1.0
            for c in root.children:
                c.P /= tot

    if force_boost > 1.0:
        for ch in root.children:
            if b.sq[ch.move[1]] is not None:      # 吃子着法先验放大
                ch.P *= force_boost

    if root_topk and len(root.children) > root_topk:
        # 不平均用力：只保留先验最高的 k 个候选，整体重归一化
        root.children.sort(key=lambda c: -c.P)
        root.children = root.children[:root_topk]
        tot = sum(c.P for c in root.children) or 1.0
        for c in root.children:
            c.P /= tot

    if dirichlet > 0:
        noise = (rng or np.random.default_rng()).dirichlet([dirichlet] * len(root.children))
        keep = 1.0 - dirichlet_mix
        for ch, n in zip(root.children, noise):
            ch.P = keep * ch.P + dirichlet_mix * n

    for _ in range(sims):
        node, path = root, []
        while node.expanded and not node.terminal:
            node = select(node, c_puct)
            b.make(*node.move)
            path.append(node)
        v = expand(node, b, net, use_q) if not node.expanded else node.tv
        for nd in reversed(path):
            nd.N += 1
            nd.W += v
            v = -v
        root.N += 1
        root.W += v
        for _ in path:
            b.unmake()

    return {(ch.move[0], ch.move[1]): ch.N for ch in root.children}, root.q()
