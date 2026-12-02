"""learner：消费 actor 写下的样本，训练网络，发布权重。

与 actor 通过目录解耦：actor 写 queue/*.npz（先写 .tmp 再 rename），
learner 只读新文件，不删。
"""
import argparse
import glob
import json
import os
import random
import shutil
import signal
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from nn import Net, N_POL, N_IN
from xiangqi import (Board, START_FEN, encode_planes, material,
                     adjudicate, RED, BLACK)
from mcts import search
from train import gen_material_samples, material_warmstart, play_vs_random, play_vs_model


def load_queue_file(path):
    d = np.load(path)
    X, pi_idx, pi_p, Z = d["X"], d["pi_idx"], d["pi_p"], d["Z"]
    VW = d["VW"] if "VW" in d else np.ones(len(X), dtype=np.float32)
    Xm, pim = d["Xm"], d["pim"]
    if X.shape[1] < N_IN:                 # 老回放没有新增的控制平面，补零（等于当成没有控制信息）
        X = np.pad(X, ((0, 0), (0, N_IN - X.shape[1])))
    if Xm.size and Xm.shape[1] < N_IN:
        Xm = np.pad(Xm, ((0, 0), (0, N_IN - Xm.shape[1])))
    # INCLUDE_DRAWS=1：把和棋（Z=0）也当成价值标签（默认和棋不进价值训练，
    # 导致网络学不到"这是和棋"这类局面，占比三成以上）
    inc_draws = os.environ.get("INCLUDE_DRAWS", "0") == "1"
    out = []
    for i in range(len(X)):
        pi = [(m, p) for m, p in zip(pi_idx[i].tolist(), pi_p[i].tolist()) if m >= 0]
        vw = float(VW[i])
        if inc_draws and float(Z[i]) == 0.0 and vw == 0.0:
            vw = float(os.environ.get("DRAW_W", "0.5"))
        out.append((X[i], pi, float(Z[i]), vw))
        if len(Xm):
            pi_m = [(m, p) for m, p in zip(pim[i].tolist(), pi_p[i].tolist()) if m >= 0]
            out.append((Xm[i], pi_m, float(Z[i]), float(VW[i])))
    return out


class Learner:
    def __init__(self, args):
        self.a = args
        self.rng = random.Random(args.seed)
        self.nprng = np.random.default_rng(args.seed)
        self.net = Net(args.seed)
        self.best = Net(args.seed)
        self.buffer = deque(maxlen=args.buffer)
        self.seen = set()
        self.games = 0
        self.counts = {"red": 0, "black": 0, "draw": 0}
        self.iter = 0
        self.elo = 1000.0
        self.t0 = time.time()
        os.makedirs(args.run, exist_ok=True)
        os.makedirs(args.queue, exist_ok=True)
        self.log_path = os.path.join(args.run, "events.log")
        self.cfg = {k: v for k, v in vars(args).items() if not k.startswith("_")}

        if args.resume:
            self.resume()
        elif args.warmstart:
            losses = material_warmstart(self.net, steps=args.warmstart, seed=args.seed)
            self.log(f"热启动 {args.warmstart} 步, loss {losses[0]:.3f} -> {losses[-1]:.3f}")
        self.best.copy_from(self.net)
        self.anchor_X, self.anchor_Z = gen_material_samples(3000, args.seed + 1)
        self.publish()

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def resume(self):
        """从 runs/<run>/model.npz 续训：载入权重、用最近队列样本预热 buffer。

        读的时候可能撞上别人正在替换这个文件（BadZipFile / Bad CRC），重试几次再报错。
        """
        import zipfile
        for attempt in range(5):
            try:
                self.net.p = Net.load(self.a.model).p
                break
            except (zipfile.BadZipFile, OSError) as e:
                self.log(f"读权重失败（第 {attempt + 1} 次）：{e!r}，2 秒后重试")
                time.sleep(2)
        else:
            raise SystemExit("model.npz 连续 5 次读不出来，停下来检查")
        a = self.a
        if not os.path.exists(a.model):
            self.log(f"续训失败：{a.model} 不存在，退回热启动")
            material_warmstart(self.net, steps=a.warmstart, seed=a.seed)
            return
        self.net.copy_from(Net.load(a.model))   # 走 Net.load：老权重输入层自动补零扩宽
        bp = os.path.join(a.run, "best.npz")
        if os.path.exists(bp):
            self.best.copy_from(Net.load(bp))
            self.log(f"续训：权重来自 {a.model}，门控基准来自 {bp}")
        else:
            self.best.copy_from(self.net)
            self.log(f"续训：权重来自 {a.model}，门控基准同此")
        files = sorted(glob.glob(os.path.join(a.queue, "*.npz")))[-max(0, a.resume_files):]
        for f in files:
            self.seen.add(os.path.basename(f))       # 旧文件一律标记已消费，避免重复计数
            if a.no_preload:
                continue
            try:
                for item in load_queue_file(f):
                    self.buffer.append(item)
            except Exception as e:
                self.log(f"预热样本失败 {os.path.basename(f)}: {e}")
        if a.no_preload:
            self.log(f"续训：不预载旧样本，buffer 从 0 开始（已跳过 {len(files)} 个旧队列文件）")
        else:
            self.log(f"续训：预热 buffer {len(self.buffer)} 条（{len(files)} 个旧队列文件已标记消费）")


    def save_verified(self, net, path):
        """保存并校验后再替换。校验不过就保留上一版：宁可少一次发布，
        也不能把截断的文件当成新权重发出去。"""
        # 临时名带 pid：两个世代同时发布时，共用同一个 tmp 路径会互相覆盖，
        # 写出 CRC 坏的 npz（v1_W / b2_b1 都这样坏过）。
        tmp = f"{path}.tmp{os.getpid()}.npz"
        for attempt in range(3):
            try:
                net.save(tmp)
                import zipfile
                bad = zipfile.ZipFile(tmp).testzip()   # 逐成员校验 CRC，比只读一遍更严
                if bad:
                    raise ValueError(f"成员 CRC 坏：{bad}")
                d = np.load(tmp)
                missing = [k for k in net.p if k not in d.files]
                if missing:
                    raise ValueError(f"缺成员 {missing[:4]}")
                for k in d.files:
                    _ = d[k]
                with open(tmp, "rb+") as fh:      # 落盘后再替换，防止页缓存没刷就 rename
                    os.fsync(fh.fileno())
                os.replace(tmp, path)
                if os.environ.get("CSEARCH") == "1":
                    try:
                        import mcts_c
                        mcts_c.reload_from_checkpoint(path)
                        self.log("C 搜索权重已同步 " + os.path.basename(path))
                    except Exception as e:
                        self.log(f"C 搜索权重同步失败：{e!r}")
                return True
            except Exception as e:
                self.log(f"保存校验失败 {os.path.basename(path)}（第 {attempt + 1} 次）：{e!r}")
                time.sleep(1)
        self.log(f"保存失败：{os.path.basename(path)} 保持原样")
        return False

    def publish(self):
        if not self.save_verified(self.net, self.a.model):
            return
        self.pub = getattr(self, "pub", 0) + 1
        if self.pub % 10 == 0:
            snap = os.path.join(os.path.dirname(self.a.model), "snapshots")
            os.makedirs(snap, exist_ok=True)
            shutil.copyfile(self.a.model, os.path.join(snap, f"model_{self.pub:03d}.npz"))

    # ---------------------------------------------------------------- 训练
    def train(self):
        if len(self.buffer) < self.a.min_buffer:
            return None
        a = self.a
        X = np.empty((a.batch, N_IN), dtype=np.float32)
        PI = np.zeros((a.batch, N_POL), dtype=np.float32)
        Z = np.empty((a.batch, 1), dtype=np.float32)
        PM = np.ones((a.batch, 1), dtype=np.float32)
        VM = np.ones((a.batch, 1), dtype=np.float32)
        n_anchor = int(a.batch * a.anchor_prob)
        losses = []
        n = len(self.buffer)
        for _ in range(a.steps):
            idxs = self.nprng.integers(0, n, size=a.batch - n_anchor)
            PI[:] = 0.0
            PM[:] = 1.0
            VM[:] = 1.0
            for j, k in enumerate(idxs):
                xs, pi, z, vw = self.buffer[k]
                VM[j, 0] = vw
                X[j] = xs
                for mi, p in pi:
                    PI[j, mi] = p
                Z[j, 0] = z
            if n_anchor:
                ai = self.nprng.integers(0, len(self.anchor_X), n_anchor)
                X[a.batch - n_anchor:] = self.anchor_X[ai]
                Z[a.batch - n_anchor:, 0] = self.anchor_Z[ai, 0]
                PM[a.batch - n_anchor:] = 0.0
            PI /= np.maximum(PI.sum(axis=1, keepdims=True), 1e-9)
            lp, lv = self.net.train_step(X, PI, Z, lr=a.lr,
                                         policy_weight=a.policy_weight, pmask=PM, vmask=VM)
            losses.append((lp, lv))
        return (float(np.mean([x[0] for x in losses])),
                float(np.mean([x[1] for x in losses])))

    # ---------------------------------------------------------------- 评估
    def eval_vs_random(self, n_games):
        wins = draws = 0
        for i in range(n_games):
            side = RED if i % 2 == 0 else BLACK
            r = play_vs_random(self.net, self.a.eval_sims, self.rng, side, use_q=self.a.use_q)
            wins += 1 if r == side else 0
            draws += 1 if r == 0 else 0
        return wins / n_games, draws / n_games

    def eval_vs_best(self, n_games):
        score = 0.0
        for i in range(n_games):
            side = RED if i % 2 == 0 else BLACK
            r = play_vs_model(self.net, self.best, self.a.eval_sims, self.rng, side, use_q=self.a.use_q)
            # play_vs_model 返回的是"挑战者视角"(1/0/-1)，不是颜色；早先写成 r == side
            # 等于只统计挑战者执红的那些局，门控分数被系统性压低
            score += 0.5 if r == 0 else (1.0 if r > 0 else 0.0)
        wr = score / n_games
        self.elo += 48 * (wr - 0.5)
        return wr

    # ---------------------------------------------------------------- 主循环
    def run(self):
        def on_term(signum, frame):
            self.log(f"信号 {signum}，保存退出")
            self.publish()
            self.save_verified(self.best, os.path.join(self.a.run, "best.npz"))
            raise SystemExit(0)
        self.log_config()
        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGINT, on_term)

        deadline = time.time() + self.a.hours * 3600
        last_train_games = -self.a.train_every if self.a.resume else 0
        while time.time() < deadline:
            # 消费新样本
            files = sorted(glob.glob(os.path.join(self.a.queue, "*.npz")))
            fresh = [f for f in files if os.path.basename(f) not in self.seen]
            if not fresh:
                time.sleep(1.0)
                self.write_status(None)
                continue
            for f in fresh:
                self.seen.add(os.path.basename(f))
                try:
                    d = np.load(f)
                    r = int(d["meta"][0])
                    self.counts["draw" if r == 0 else ("red" if r == 1 else "black")] += 1
                    for item in load_queue_file(f):
                        self.buffer.append(item)
                except Exception as e:
                    self.log(f"读样本失败 {f}: {e}")
            self.games += len(fresh)

            if self.games - last_train_games >= self.a.train_every:
                last_train_games = self.games
                self.iter += 1
                loss = self.train()
                row = {"iter": self.iter, "games": self.games,
                       "buffer": len(self.buffer), "elo": round(self.elo, 1),
                       "loss_p": round(loss[0], 4) if loss else None,
                       "loss_v": round(loss[1], 4) if loss else None,
                       "winrate_random": None, "winrate_best": None,
                       "results": dict(self.counts)}
                if self.iter % self.a.eval_every == 0:
                    wr, dr = self.eval_vs_random(self.a.eval_games)
                    row["winrate_random"], row["draw_random"] = round(wr, 3), round(dr, 3)
                    self.log(f"iter {self.iter}: games={self.games} vs-random {wr:.2f}")
                if self.iter % self.a.gate_every == 0 and self.iter > 1:
                    wr = self.eval_vs_best(self.a.gate_games)
                    row["winrate_best"] = round(wr, 3)
                    if wr >= 0.55:
                        self.best.copy_from(self.net)
                        self.best.save(os.path.join(self.a.run, "best.npz"))
                        self.log(f"iter {self.iter}: 门控通过 {wr:.2f}")
                self.publish()
                with open(os.path.join(self.a.run, "stats.jsonl"), "a") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.write_status(row)

        self.publish()
        self.best.save(os.path.join(self.a.run, "best.npz"))
        self.log(f"done: iters={self.iter} games={self.games}")

    def log_config(self):
        """把本次 run 的生效配置落盘。没有这一条，事后无法回答'当时到底用的什么参数'。"""
        keys = ["hours", "batch", "lr", "steps", "train_every", "min_buffer", "buffer",
                "policy_weight", "anchor_prob", "eval_sims", "use_q", "no_preload",
                "gate_every", "gate_games", "eval_every", "eval_games", "resume"]
        eff = {k: self.cfg.get(k) for k in keys if k in self.cfg}
        eff["net"] = os.environ.get("NET", "mlp")
        eff["conv_ch"] = os.environ.get("CONV_CH", "")
        eff["conv_blocks"] = os.environ.get("CONV_BLOCKS", "")
        eff["no_repeat_plies"] = os.environ.get("NO_REPEAT_PLIES", "0")
        eff["no_move_repeat_plies"] = os.environ.get("NO_MOVE_REPEAT_PLIES", "0")
        eff["contempt"] = os.environ.get("CONTEMPT", "0")
        eff["dirichlet"] = os.environ.get("DIRI", "")
        eff["dirichlet_mix"] = os.environ.get("MIX", "")
        eff["tilt_prob"] = os.environ.get("TILT", "")
        self.log("生效配置 " + json.dumps(eff, ensure_ascii=False, sort_keys=True))

    def write_status(self, row):
        try:
            st = dict(row or {})
            st["elapsed_min"] = round((time.time() - self.t0) / 60, 1)
            st["buffer"] = len(self.buffer)
            st["pid"] = os.getpid()
            st["config"] = {k: self.cfg.get(k) for k in
                            ("lr", "steps", "policy_weight", "anchor_prob", "use_q",
                             "eval_sims", "hours", "batch", "train_every")}
            with open(os.path.join(self.a.run, "status.json"), "w") as f:
                json.dump(st, f, ensure_ascii=False)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--queue", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--policy-weight", type=float, default=0.1)
    ap.add_argument("--anchor-prob", type=float, default=0.3)
    ap.add_argument("--buffer", type=int, default=30000)
    ap.add_argument("--train-every", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--eval-sims", type=int, default=120)
    ap.add_argument("--gate-every", type=int, default=20)
    ap.add_argument("--gate-games", type=int, default=20)
    ap.add_argument("--warmstart", type=int, default=300)
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--resume-files", type=int, default=400)
    ap.add_argument("--min-buffer", type=int, default=300,
                    help="缓存里至少多少条样本才开始训练；太小会让头几步梯度被同一盘棋主导")
    ap.add_argument("--no-preload", action="store_true", default=False,
                    help="续训时不把旧队列样本灌进 buffer（避免开局反复刷上一版棋谱）")
    ap.add_argument("--use-q", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    args.run = os.path.abspath(args.run)
    Learner(args).run()


if __name__ == "__main__":
    main()
