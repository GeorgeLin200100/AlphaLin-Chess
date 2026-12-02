"""只训价值头的分段循环，用探针 Brier 当闸门。

每轮：从当前最好权重出发，在固定的样本池上训 N 分钟 → 测探针 Brier →
比上一轮好就保留，否则回退并停。避免"训着训着变差还被当成进步"。

用法: python scripts/value_loop.py --start runs/ks2/model.npz --queue runs/vpool/queue \
        --minutes 12 --rounds 8 --lr 3e-5
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable


def probe_brier(ckpt):
    env = dict(os.environ, NET="conv", CONV_CH="32", CONV_BLOCKS="3")
    out = subprocess.run([PY, os.path.join(HERE, "probe.py"), "--probe",
                          os.path.join(ROOT, "reports", "probe.npz"), "--ckpt", ckpt],
                         capture_output=True, text=True, env=env)
    m = re.search(r"Brier ([0-9.]+)", out.stdout)
    if not m:
        print(out.stdout[-400:], out.stderr[-400:])
        raise RuntimeError("探针没给出 Brier")
    return float(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="runs/ks2/model.npz")
    ap.add_argument("--queue", default="runs/vpool/queue")
    ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2, help="连续几轮没进步就停")
    args = ap.parse_args()

    cur = os.path.join(ROOT, "runs", "vloop", "cur.npz")
    os.makedirs(os.path.dirname(cur), exist_ok=True)
    shutil.copyfile(os.path.join(ROOT, args.start), cur)
    best = probe_brier(cur)
    print(f"[起点] {args.start} Brier {best:.4f}", flush=True)
    ledger = os.path.join(ROOT, "runs", "vloop", "ledger.tsv")
    with open(ledger, "a") as f:
        f.write(f"0\t{best:.4f}\tstart\n")
    bad = 0
    for r in range(1, args.rounds + 1):
        run = os.path.join(ROOT, "runs", f"vloop/r{r}")
        shutil.rmtree(run, ignore_errors=True)
        os.makedirs(os.path.join(run, "queue"), exist_ok=True)
        os.makedirs(os.path.join(run, "games"), exist_ok=True)
        shutil.copyfile(cur, os.path.join(run, "model.npz"))
        shutil.copyfile(cur, os.path.join(run, "best.npz"))
        env = dict(os.environ, NET="conv", CONV_CH="32", CONV_BLOCKS="3")
        cmd = [PY, "-u", os.path.join(ROOT, "src", "learner.py"),
               "--run", run, "--queue", os.path.join(ROOT, args.queue),
               "--model", os.path.join(run, "model.npz"),
               "--hours", str(args.minutes / 60.0), "--batch", str(args.batch),
               "--steps", str(args.steps), "--lr", str(args.lr),
               "--policy-weight", "0", "--anchor-prob", "0.3",
               "--buffer", "400000", "--train-every", "5",
               "--eval-every", "99999", "--gate-every", "99999",
               "--min-buffer", "0", "--no-preload", "--seed", str(7 + r)]
        subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        b = probe_brier(os.path.join(run, "model.npz"))
        keep = b < best - 0.005
        print(f"[第{r}轮] Brier {b:.4f} （最好 {best:.4f}）{'保留' if keep else '回退'}", flush=True)
        with open(ledger, "a") as f:
            f.write(f"{r}\t{b:.4f}\t{'keep' if keep else 'revert'}\n")
        if keep:
            best = b
            shutil.copyfile(os.path.join(run, "model.npz"), cur)
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"连续 {bad} 轮没进步，停。", flush=True)
                break
    print(f"[结束] 最好 Brier {best:.4f}，权重在 {cur}", flush=True)
    json.dump({"best_brier": best, "ckpt": cur}, open(os.path.join(ROOT, "runs", "vloop", "state.json"), "w"))


if __name__ == "__main__":
    main()
