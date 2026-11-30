#!/usr/bin/env python3
"""标准验证：同一份权重同时对「一步贪心」和「象棋引擎」各下一组，给出一张表。

两个对手固定不变，每次验证都跑这两项，避免只对贪心得到偏乐观的结论。

引擎用 Fairy-Stockfish（variant=xiangqi）。它支持 UCI_Elo / Skill Level，
所以强度可以用 --elo 或 --skill 定档；满强度会是一条 0 分的墙，测不出东西。

用法：
  POL_H1=512 POL_H2=512 .venv/bin/python scripts/validate.py \
      --ckpt runs/ctrl1/model.npz --label ctrl1 --games 40 --sims 240 \
      --elo 1600 --movetime 50 --out reports/validate_ctrl1.jsonl
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from xiangqi import RED, BLACK                                   # noqa: E402
from nn import Net                                               # noqa: E402
from evaluate import play_game                                   # noqa: E402
from gauntlet import make_openings                               # noqa: E402

SEED = 2024


def run_match(net, opponent, args, eng_cfg=None):
    """对指定对手跑一批对局：每套开局每条线红黑各一局。"""
    rows = []
    t0 = time.time()
    per_set = max(1, args.games // (2 * args.sets))
    for si in range(args.sets):
        lines = make_openings(n_lines=per_set, plies=args.plies, seed=SEED + si)
        for oi, line in enumerate(lines):
            moves = [tuple(m) for m in line]
            for side in (RED, BLACK):
                rng = random.Random(1013 * oi + (0 if side == RED else 1) + 7)
                res, plies = play_game(net, opponent, args.sims, side, rng,
                                       max_ply=args.max_ply, start_moves=moves, use_q=True,
                                       eng_cfg=eng_cfg if opponent == "sf" else None,
                                       return_details=True)
                rows.append({"set": si, "o": oi, "side": side, "res": res, "plies": plies})
    w = sum(1 for r in rows if r["res"] == r["side"])
    d = sum(1 for r in rows if r["res"] == 0)
    n = len(rows)
    plies = sorted(r["plies"] for r in rows)
    return {"opponent": opponent, "games": n, "win": w, "draw": d,
            "loss": n - w - d, "score": round((w + 0.5 * d) / n, 4),
            "plies_median": plies[len(plies) // 2],
            "plies_mean": round(sum(plies) / n, 1),
            "minutes": round((time.time() - t0) / 60, 1), "per_game": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--games", type=int, default=40, help="每个对手的局数")
    ap.add_argument("--sets", type=int, default=1)
    ap.add_argument("--plies", type=int, default=4)
    ap.add_argument("--sims", type=int, default=240)
    ap.add_argument("--max-ply", type=int, default=160)
    ap.add_argument("--elo", type=int, default=0, help=">0 时用 UCI_LimitStrength + UCI_Elo")
    ap.add_argument("--skills", default="0,-20",
                    help="Fairy-Stockfish 的 Skill Level，逗号分隔；默认跑硬档 0 和软档 -20")
    ap.add_argument("--movetime", type=int, default=50, help="引擎每步最多多少毫秒（nodes=0 时生效）")
    ap.add_argument("--nodes", type=int, default=0,
                    help=">0 时按固定节点数走；可复现，建议用它替代 movetime")
    ap.add_argument("--skip-greedy", action="store_true", help="只跑引擎（贪心已经单独跑过时用）")
    ap.add_argument("--eng", default="", help="引擎路径（默认 Fairy-Stockfish）")
    ap.add_argument("--variant", default="xiangqi", help="UCI 变体名（皮卡鱼用 xiangqi）")
    args = ap.parse_args()

    net = Net.load(args.ckpt)
    label = args.label or os.path.basename(os.path.dirname(args.ckpt))

    skills = [int(s) for s in str(args.skills).split(",") if str(s).strip() != ""]
    eng_cfg = {"movetime": args.movetime, "nodes": args.nodes, "skill": skills[0],
               "variant": args.variant}
    if args.eng:
        eng_cfg["path"] = args.eng
        # 皮卡鱼的 rank 是 0..9，Fairy-Stockfish 是 1..10
        eng_cfg["rank_base"] = 0 if "pikafish" in args.eng.lower() else 1
    if args.elo:
        eng_cfg["elo"] = args.elo

    ename = ("Pikafish" if "pikafish" in args.eng.lower() else "Fairy-Stockfish") if args.eng else "Fairy-Stockfish"
    out = {"label": label, "ckpt": args.ckpt, "engine": ename, "t": time.strftime("%Y-%m-%d %H:%M:%S"),
           "sims": args.sims, "max_ply": args.max_ply, "elo": args.elo,
           "skills": skills, "movetime": args.movetime, "matches": []}

    plan = ([] if args.skip_greedy else [("greedy", None)]) + [("sf", s) for s in skills]
    for opp, sk in plan:
        cfg = None if opp == "greedy" else dict(eng_cfg, skill=sk)
        r = run_match(net, opp, args, cfg)
        r["desc"] = ("一步贪心" if opp == "greedy"
                     else (f"{ename}(elo={args.elo})" if args.elo
                           else (f"{ename}(skill={sk}, {args.nodes} nodes)"
                                 if args.nodes else f"{ename}(skill={sk}, {args.movetime}ms)")))
        out["matches"].append(r)
        print(f"  {r['desc']}: {r['win']}胜 {r['draw']}和 {r['loss']}负  "
              f"得分 {r['score']:.4f}  中位 {r['plies_median']} 手  "
              f"({r['minutes']} min)", flush=True)

    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
