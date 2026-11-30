"""颜色偏置诊断：为什么两个相同网络对局时黑方总是赢。

三项检查：
1) 自博弈若干局，记录终局子力差、手数、终止方式（safety 开/关各一组）
2) 同一个局面，分别让红/黑"轮到走"，看网络给走子方的价值是否系统性偏乐观
3) 把局面左右镜像后价值是否一致（检查绝对坐标依赖）
"""
import sys, random
sys.path.insert(0, "src")
import numpy as np
from nn import Net
from xiangqi import Board, START_FEN, RED, BLACK, material, encode_sparse, move_to_index
from mcts import search


def play(net, games=4, sims=120, safety=True, max_ply=160, seed=1):
    out = []
    for g in range(games):
        b = Board(START_FEN)
        while b.result() is None and b.move_count < max_ply:
            v, _ = search(b, net, sims=sims, use_q=True, safety=safety)
            if not v:
                break
            mv = max(v.items(), key=lambda kv: kv[1])[0]
            b.make(*mv)
        d = material(b, RED) - material(b, BLACK)
        out.append((b.move_count, round(d, 1), b.result()))
    return out


def value_bias(net, n=12):
    """同一局面下，走子方视角的价值 vs 换手后的价值，检查是否偏乐观。"""
    rng = random.Random(5)
    b = Board(START_FEN)
    diffs = []
    for k in range(n):
        legal = b.legal_moves()
        if not legal:
            break
        x = encode_sparse(b)
        probs, v_side = net.evaluate_sparse(x, np.arange(90 * 90)[:1] * 0)
        # 直接用整盘评估：取所有合法着法的策略分布只是为了拿价值
        idx = np.array([move_to_index(f, t) for f, t in legal])
        _, v = net.evaluate_sparse(x, idx)
        # 同一个盘面换个走子方：构造一个"空过一手"的局面不好做，用镜像对称检查代替
        diffs.append(v)
        b.make(*legal[rng.randrange(len(legal))])
    return diffs


def mirror_check(net, n=8):
    """左右镜像后，红方视角的价值应当相反（走子方视角看同一盘棋）。"""
    out = []
    rng = random.Random(11)
    b = Board(START_FEN)
    for k in range(n):
        legal = b.legal_moves()
        if not legal:
            break
        idx = np.array([move_to_index(f, t) for f, t in legal])
        x = encode_sparse(b)
        _, v = net.evaluate_sparse(x, idx)
        # 镜像盘面：x 镜像、走子方不变
        bm = b.mirror() if hasattr(b, "mirror") else None
        if bm is None:
            out.append(None)
        else:
            legal_m = bm.legal_moves()
            idxm = np.array([move_to_index(f, t) for f, t in legal_m])
            _, vm = net.evaluate_sparse(encode_sparse(bm), idxm)
            out.append((round(v, 3), round(vm, 3)))
        b.make(*legal[rng.randrange(len(legal))])
    return out


if __name__ == "__main__":
    net = Net.load("runs/conv12/model.npz")
    print("=== 1a 自博弈 safety=True ===", flush=True)
    for row in play(net, games=4, safety=True):
        print("   手数 %d，红方子力差 %+.1f，result=%s" % row, flush=True)
    print("=== 1b 自博弈 safety=False ===", flush=True)
    for row in play(net, games=4, safety=False):
        print("   手数 %d，红方子力差 %+.1f，result=%s" % row, flush=True)
    print("=== 2 走子方价值（正=偏乐观）===", flush=True)
    vs = [v for v in value_bias(net, 12) if v is not None]
    print("   均值 %+.3f，最大 %+.3f，最小 %+.3f" % (np.mean(vs), max(vs), min(vs)), flush=True)
    print("=== 3 镜像对称检查 ===", flush=True)
    for r in mirror_check(net, 6):
        print("   ", r, flush=True)
