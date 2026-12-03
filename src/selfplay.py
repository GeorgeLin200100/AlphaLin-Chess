"""自博弈一局的公共实现，供 actor 进程调用。

产出：每局一个 npz（X / 策略前 16 / 价值目标），写进队列目录，
由 learner 进程消费。设计目标是"无锁"：actor 只写新文件，learner 只读不删。
"""
import os
import time

import numpy as np

from xiangqi import (Board, START_FEN, encode_planes, move_to_index,
                     mirror_move_index, adjudicate, repetition_verdict, resign_verdict,
                     RED, BLACK)
from mcts import search as mcts_search, RESIGN_LEAD, REP_DRAW_MIN_GAP, CONTEMPT

# USE_AB=1 时用 alpha-beta（C）当搜索器：标签质量比 MCTS 高一档
USE_AB = os.environ.get("USE_AB", "0") == "1"

TOP_K = 16
# 自博弈落子时，不许把棋局带回最近 N 手里出现过的局面（0 = 关闭）。
# 这是探索约束，不是规则：只限制"怎么产生样本"，不改变"什么算赢"。
NO_REPEAT_PLIES = int(os.environ.get("NO_REPEAT_PLIES", 0))
# 和棋样本的价值权重：0 = 不进价值训练（旧口径），1 = 照常计入（z 记 −CONTEMPT）
DRAW_VW = float(os.environ.get("DRAW_VW", 0))
# 同一着法在最近 N 手内不许重复（0 = 关闭）。局面禁令抓不到"子来回摆"
# 这种倒腾——中间夹着对方走子，每次局面都不同，所以需要着法级的禁令。
NO_MOVE_REPEAT_PLIES = int(os.environ.get("NO_MOVE_REPEAT_PLIES", 0))
MAX_PLY = 300
MIRROR_TABLE = np.array([mirror_move_index(i) for i in range(90 * 90)], dtype=np.int32)


def play_self_game(net, sims, rng, nprng, noise=True, use_q=False,
                   temp_plies=60, max_ply=MAX_PLY, dirichlet=0.3, dirichlet_mix=0.25,
                   start_board=None, tilt=0.0):
    """返回 (X, PI_idx, PI_p, Z)，以及一局的元信息 dict。

    start_board 给定时从该局面开局（用于倾斜开局：一方先天少一个子，
    逼出真胜负而不是靠子力裁定收尾）。tilt 只作记录，正数表示红方先天多子。
    """
    board = start_board.copy() if start_board is not None else Board(START_FEN)
    xs, pi_idx, pi_p, z_root = [], [], [], []
    moves_log = []
    adjudicated = False
    # 终止原因单独记下来（0 将死 / 1 封顶 / 2 无吃子 / 3 双方重复和 / 4 单方重复负）
    # 之前只存了 (结果, 手数, 倾斜量)，查"真将死比例"时把倾斜量当成了裁定标志，读数全错
    reason = 1
    while board.move_count < max_ply:
        res = board.result()
        if res is not None:
            reason = 0
            break
        rep = repetition_verdict(board, min_gap_for_draw=REP_DRAW_MIN_GAP)
        if rep is not None:
            res, adjudicated = rep, True
            reason = 3 if rep == 0 else 4
            break
        if USE_AB:
            import ab_policy
            visits, root_value = ab_policy.search(board)
        else:
            visits, root_value = mcts_search(board, net, sims=sims,
                                             dirichlet=dirichlet if noise else 0.0,
                                             rng=nprng, use_q=use_q, safety=True,
                                             dirichlet_mix=dirichlet_mix)
        if not visits:
            # 搜索判成终局（封顶 / 长时间无吃子）：默认判和，悬殊时判领先方胜
            res, adjudicated = resign_verdict(board, RESIGN_LEAD), True
            reason = 2
            break
        temp = 1.0 if board.move_count < temp_plies else 0.05
        moves = list(visits.keys())
        if NO_REPEAT_PLIES and len(moves) > 1:
            seen = set(board.h_list[-NO_REPEAT_PLIES:])
            keep = []
            for m in moves:
                board.make(*m)
                hh = board.h
                board.unmake()
                if hh not in seen:
                    keep.append(m)
            if NO_MOVE_REPEAT_PLIES and len(keep) > 1:
                recent = {(h[0], h[1]) for h in board.history[-NO_MOVE_REPEAT_PLIES:]}
                fresh = [m for m in keep if m not in recent]
                if fresh:                                  # 全都被禁就作罢
                    keep = fresh
            keep = [m for m in keep if visits[m] > 0]     # 只保留真有访问数的
            if keep and len(keep) < len(moves):
                for m in moves:
                    if m not in keep:
                        visits[m] = 0.0        # 目标里也置零，别教网络去走回头路
                moves = keep
        total = sum(visits[m] for m in moves)
        counts = np.array([visits[m] for m in moves], dtype=np.float64)
        if temp <= 1e-3 or not np.isfinite(counts).all():
            mv = moves[int(counts.argmax())] if np.isfinite(counts).all() else moves[int(nprng.integers(0, len(moves)))]
        else:
            w = counts ** (1.0 / temp)
            sw = float(w.sum())
            if not np.isfinite(sw) or sw <= 0:
                # 残局里根候选可能被过滤干净、访问数全 0：退化成均匀抽样，不能让进程崩
                mv = moves[int(nprng.integers(0, len(moves)))]
            else:
                mv = moves[int(nprng.choice(len(moves), p=w / sw))]

        top = sorted(visits.items(), key=lambda kv: -kv[1])[:TOP_K]
        xs.append(encode_planes(board).astype(np.uint8))
        ids = [move_to_index(f, t) for (f, t), _ in top]
        prs = [(n / total) if total > 0 else (1.0 / max(len(top), 1)) for _, n in top]
        while len(ids) < TOP_K:            # 合法着法不足 16 个时补齐，保持矩形
            ids.append(-1)
            prs.append(0.0)
        pi_idx.append(ids)
        pi_p.append(prs)
        z_root.append(root_value)          # 搜索给出的价值，用来降方差
        moves_log.append({"frm": mv[0], "to": mv[1],
                          "p": {f"{f},{t}": round(n / total, 3) for (f, t), n in top[:5]}})
        board.make(*mv)
    else:
        res, adjudicated = resign_verdict(board, RESIGN_LEAD), True   # 撞上限：默认和，悬殊判胜
        reason = 1

    if not xs:
        return None

    # 和棋在价值目标里记 −CONTEMPT（双方对称），等于"和棋略差于继续下"
    z = -CONTEMPT if res == 0 else (1.0 if res == RED else -1.0)
    X = np.stack(xs)                                    # (n, 1260) uint8
    pi_idx = np.asarray(pi_idx, dtype=np.int32)
    pi_p = np.asarray(pi_p, dtype=np.float32)

    # 每步的走子方，用来把胜负翻到"该步视角"
    # 回放要用真实的起始局面：倾斜开局不是从 START_FEN 摆起的
    sides, b2 = [], (start_board.copy() if start_board is not None else Board(START_FEN))
    for m in moves_log:
        sides.append(b2.side)
        b2.make(m["frm"], m["to"])
    z_signed = np.array([0.0 if res == 0 else (z if s == RED else -z)
                         for s in sides], dtype=np.float32)
    # 价值目标就是最终胜负（不做自指混合：搜索价值由网络自己给出，
    # 掺进去等于让网络拟合自己的判断，实测会让棋力缓慢下滑）
    z_final = z_signed

    # 左右镜像增强：同一局的另一份数据
    n_pl = X.shape[1] // 90
    Xm = X.reshape(-1, n_pl, 10, 9)[:, :, :, ::-1].reshape(len(X), -1).copy()
    pim = MIRROR_TABLE[pi_idx]

    # 判和（双方重复 / 封顶）不给价值梯度；单方重复判负是真胜负，照常计入
    if adjudicated and res == 0:
        VW = np.full(len(xs), DRAW_VW, dtype=np.float32)     # 和棋：按 DRAW_VW 决定是否进价值
    else:
        VW = np.ones(len(xs), dtype=np.float32)
    meta = {"result": res, "plies": len(xs), "moves": moves_log,
            "adjudicated": adjudicated, "tilt": float(tilt), "reason": reason}
    return (X, pi_idx, pi_p, z_final, Xm, pim, VW), meta


def save_game(path_dir, gid, payload, meta):
    X, pi_idx, pi_p, z, Xm, pim, vw = payload
    tmp = os.path.join(path_dir, f".tmp_{gid}.npz")
    final = os.path.join(path_dir, f"{gid}.npz")
    np.savez_compressed(tmp, X=X, pi_idx=pi_idx, pi_p=pi_p, Z=z, VW=vw,
                        Xm=Xm, pim=pim,
                        meta=np.array([meta["result"], meta["plies"],
                                       meta.get("tilt", 0.0), meta.get("reason", -1)]))
    os.replace(tmp, final)
    return final
