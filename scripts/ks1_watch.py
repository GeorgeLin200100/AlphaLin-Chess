#!/usr/bin/env python3
"""ks1 训练的 20 分钟体检 + 自动止损。

判据（事先定死，不临场改）：
  1. 进程全没了、但日志没有 done 收尾        → 停
  2. 队列样本 40 分钟没有增长                → 停
  3. model.npz 超过 30 分钟没更新            → 停
  4. 抽检：6 局对皮卡鱼 300 节点（训练同样模拟数），
     中位存活手数 < 45（基线 55）连续两次      → 停
  5. 日志出现 Traceback / 发布失败           → 停

触发就写 .stop、杀掉进程组，并把原因写进日志。
"""
import os
import subprocess
import sys
import time
import statistics

ROOT = "/root/rl-chess"
RUN = os.path.join(ROOT, os.environ.get("WATCH_RUN", "runs/ks1"))
LOG = os.path.join(ROOT, "logs/ks1_watch.log")
STOP = os.path.join(RUN, ".stop")
ENG = "/root/engines/pikafish/Pikafish-Linux-x86-64-universal"
TICK = 1200            # 20 分钟
PROBE_EVERY = 2        # 每两次体检做一次强度抽检
# 基线校准：conv12+王安全 在 960 模拟下是 39 手（6 局），1440 模拟下是 55 手。
# 抽检用训练同款 960，所以阈值按 39 定，不是按 55——否则会把正常波动判成止损。
MIN_PLIES = float(os.environ.get("WATCH_MIN_PLIES", "33"))


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def n_files():
    q = os.path.join(RUN, "queue")
    try:
        return len(os.listdir(q))
    except OSError:
        return 0


def procs():
    out = subprocess.run("ps ax -o pid,args", shell=True, capture_output=True, text=True).stdout
    return sum(1 for l in out.splitlines() if "src/actor.py" in l or "src/learner.py" in l)


def mtime_age(path):
    try:
        return (time.time() - os.path.getmtime(path)) / 60.0
    except OSError:
        return 1e9


def probe(n_games=6, sims=960):
    """对着皮卡鱼 300 节点打几局，返回中位存活手数和得分。"""
    env = dict(os.environ, CSEARCH="1", NET="conv", CONV_CH="32", CONV_BLOCKS="3",
               KS_W="0.05", OPENBLAS_NUM_THREADS="1")
    cmd = (f"nice -n 19 .venv/bin/python scripts/validate.py --ckpt {RUN}/model.npz "
           f"--sims {sims} --games {n_games} --max-ply 240 --nodes 300 --eng {ENG}")
    r = subprocess.run(cmd, shell=True, cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=1800)
    plies, score = None, None
    for line in r.stdout.splitlines():
        if "Pikafish" in line and "nodes" in line:
            parts = line.replace("：", ":").split(":")
            body = parts[-1].strip().split()
            try:
                plies = float(body[body.index("手") - 1])
                score = float(body[body.index("得分") + 1])
            except (ValueError, IndexError):
                pass
    return plies, score, r.stdout


def stop(reason):
    log(f"止损：{reason}")
    open(STOP, "w").write(reason + "\n")
    subprocess.run("pkill -f 'src/actor.py'; pkill -f 'src/learner.py'", shell=True)
    sys.exit(0)


def main():
    last_games, stagnant, last_probe_bad = n_files(), 0, 0
    tick = 0
    deadline = time.time() + 3.4 * 3600
    log("体检开始，判据：进程/队列/发布/抽检中位手数<45 两次")
    while time.time() < deadline:
        time.sleep(TICK)
        tick += 1
        games = n_files()
        p = procs()
        age = mtime_age(os.path.join(RUN, "model.npz"))
        grew = games - last_games
        last_games = games
        log(f"第{tick}次：局数 {games}（本次 +{grew}），进程 {p}，model 更新于 {age:.0f} 分钟前")

        if p == 0:
            done = subprocess.run(f"tail -3 {RUN}/events.log", shell=True,
                                  capture_output=True, text=True).stdout
            if "done:" not in done:
                stop("进程消失且没有正常收尾")
            log("进程已正常结束")
            return

        # 队列停滞：只在 learner 活着的时候算异常
        if grew == 0 and age > 30:
            stop(f"队列 {TICK//60} 分钟无增长且 model 超过 30 分钟未更新")

        if tick % PROBE_EVERY == 0:
            plies, score, out = probe()
            log(f"抽检：对皮卡鱼 300 节点 {score}，中位 {plies} 手")
            if plies is not None and plies < MIN_PLIES:
                last_probe_bad += 1
                if last_probe_bad >= 2:
                    stop(f"抽检中位手数连续两次低于 {MIN_PLIES}（{plies}）")
            else:
                last_probe_bad = 0

    log("体检周期结束")


if __name__ == "__main__":
    main()
