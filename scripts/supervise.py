#!/usr/bin/env python3
"""看门狗：把 run_deep8.sh 跑在一个自恢复循环里。

背景：这套训练进程被外部 SIGTERM 收掉过三次（会话重启、作业管理器回收），
日志里有时连"信号 15"都不留，第二天才发现夜里只跑了十分钟。

用法（由外层 detached 启动一次即可）：
  RUN=runs/conv12 NET=conv ... .venv/bin/python scripts/supervise.py --hours 6 --args "6 480 120 240 3"

行为：
  - 每 20 秒检查一次；子进程退出且未到总时长、且没有 $RUN/.stop 文件，就重启
  - 重启次数记在 $RUN/supervisor.log
  - 到总时长或发现 $RUN/.stop 时正常退出（写 stop 表示"我确实想停"）
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def log(path, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.environ.get("RUN", "runs/conv12"))
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--args", default="6 480 120 240 3", help="传给 run_deep8.sh 的位置参数")
    ap.add_argument("--grace", type=int, default=60, help="子进程退出后等多久再重启")
    args = ap.parse_args()

    run = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    os.makedirs(run, exist_ok=True)
    slog = os.path.join(run, "supervisor.log")
    stop = os.path.join(run, ".stop")
    deadline = time.time() + args.hours * 3600
    n = 0
    rel = os.path.relpath(run, ROOT)          # run_deep8.sh 用的是相对 ROOT 的路径
    env = dict(os.environ, RUN=rel)
    log(slog, f"看门狗启动：run={run} 总时长 {args.hours}h 参数 [{args.args}]")
    while time.time() < deadline:
        if os.path.exists(stop):
            log(slog, "发现 .stop，退出")
            return
        n += 1
        # 先清场：上一个世代没死干净的话，两个 learner 会同时往 model.npz 写，互相把 tmp 写坏
        import glob as _glob
        killed = 0
        for d in _glob.glob("/proc/[0-9]*"):
            try:
                cmd = open(d + "/cmdline", "rb").read().decode("utf-8", "ignore").replace("\x00", " ")
            except Exception:
                continue
            if ("src/learner.py" in cmd or "src/actor.py" in cmd or "src/gauntlet.py" in cmd) \
                    and os.path.basename(run) in cmd:
                try:
                    os.kill(int(os.path.basename(d)), 15)
                    killed += 1
                except Exception:
                    pass
        if killed:
            log(slog, f"清场：终止 {killed} 个残留进程")
            time.sleep(5)
        log(slog, f"第 {n} 次拉起训练")
        p = subprocess.Popen(["bash", os.path.join(ROOT, "scripts", "run_deep8.sh")] + args.args.split(),
                             cwd=ROOT, env=env,
                             stdout=open(os.path.join(ROOT, "logs",
                                                      f"run_{os.path.basename(run)}.log"), "a"),
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        while p.poll() is None and time.time() < deadline:
            time.sleep(20)
        if p.poll() is None:
            p.terminate()
            break
        log(slog, f"训练进程退出 rc={p.returncode}，{args.grace}s 后重启")
        time.sleep(args.grace)
    # 到点：让子进程自己按 hours 收尾
    log(slog, "看门狗到达总时长，退出")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
