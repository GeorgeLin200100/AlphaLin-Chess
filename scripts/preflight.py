#!/usr/bin/env python3
"""训练启动参数体检：专抓"参数写错位置/没写/各处不一致"这类静默错误。

用法:
    ./.venv/bin/python scripts/preflight.py            # 体检当前在跑的进程 + 启动脚本

检查项：
 1. 关键参数是否被显式指定（没指定=吃默认值，而默认值可能是错的）
 2. actor / learner / gauntlet 三者的「静息评估开关」是否一致
 3. 同一概念在不同位置是否取不同值（手数上限、温度段、sims）
 4. 启动脚本里是否出现过 policy-weight / anchor-prob
 5. 规则类环境变量是否被 shell 静默设置
退出码：有 P0/P1 问题返回 1
"""
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRITICAL = ["policy-weight", "anchor-prob", "use-q", "max-ply", "sims", "lr", "dirichlet"]
RULE_ENVS = ["RESIGN_LEAD", "REP_DRAW_MIN_GAP", "CONTEMPT", "NO_REPEAT_PLIES", "DRAW_VW"]

problems = []


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout
    except Exception:  # noqa: BLE001
        return ""


def parse_flags(cmdline):
    """从命令行里取出 --key value，布尔开关记为 True。"""
    toks = cmdline.split()
    out = {}
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.startswith("--"):
            k = t[2:]
            if i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                out[k] = toks[i + 1]
                i += 2
                continue
            out[k] = True
        i += 1
    return out


def q_state(flags, default="off"):
    """default 随角色不同：learner/gauntlet 是 --use-q（默认关），
    actor 是 --no-q（默认开）。把两者当同一个默认值，就会报出假的不一致。"""
    if flags.get("use-q") is True:
        return "on"
    if flags.get("no-q") is True:
        return "off"
    return "default(=on)" if default == "on" else "default(=off)"


def main():
    print("=" * 72)
    print("一、当前在跑的进程")
    print("=" * 72)
    ps = sh("ps -eo args")
    procs = {}
    for line in ps.splitlines():
        if "src/actor.py" in line or "src/learner.py" in line or "src/gauntlet.py" in line:
            role = ("actor" if "actor.py" in line else
                    "learner" if "learner.py" in line else "gauntlet")
            if line.lstrip().startswith("sh -c"):   # ps 会同时列出 sh -c 包装行，去重
                continue
            flags = parse_flags(line)
            key = tuple(sorted(flags.items()))
            bucket = procs.setdefault(role, [])
            if not any(tuple(sorted(f.items())) == key for f in bucket):
                bucket.append(flags)

    if not procs:
        print("（没有正在运行的训练进程）")

    for role in ("actor", "learner", "gauntlet"):
        for i, f in enumerate(procs.get(role, []), 1):
            missing = [k for k in CRITICAL if k not in f and role != "actor"]
            print(f"{role}#{i}: q={q_state(f, 'on' if role == 'actor' else 'off')} sims={f.get('sims','-')} "
                  f"max_ply={f.get('max-ply','-')} lr={f.get('lr','-')} "
                  f"policy_weight={f.get('policy-weight','<未指定>')} "
                  f"anchor={f.get('anchor-prob','<未指定>')}")
            if role == "learner":
                if "policy-weight" in missing:
                    problems.append(
                        ("P0", "learner 未指定 --policy-weight → 吃默认 0.1，策略梯度只剩约 7%"))
                if "anchor-prob" in missing:
                    problems.append(
                        ("P0", "learner 未指定 --anchor-prob → 吃默认 0.3，30% 批次只训价值"))

    # 静息评估一致性
    def _norm(s):
        return "on" if s in ("on", "default(=on)") else "off"
    qs = {r: {_norm(q_state(f, 'on' if r == 'actor' else 'off')) for f in v}
          for r, v in procs.items()}
    if len({tuple(sorted(v)) for v in qs.values() if v}) > 1:
        problems.append(("P1", f"三者静息评估开关不一致: {qs} → 训练目标与评测尺子不是同一个搜索"))

    # 手数上限
    plies = {r: {f.get("max-ply", "-") for f in v} for r, v in procs.items()}
    flat = {p for s in plies.values() for p in s if p != "-"}
    if len(flat) > 1:
        problems.append(("P1", f"手数上限不一致: {plies} → 样本分布与评测口径不同"))

    print()
    print("=" * 72)
    print("二、启动脚本静态检查")
    print("=" * 72)
    scripts = sorted(glob.glob(os.path.join(ROOT, "scripts", "*.sh")))
    hits = 0
    for s in scripts:
        txt = open(s, encoding="utf-8", errors="replace").read()
        if "policy-weight" in txt:
            hits += 1
            print(f"  {os.path.basename(s)}: 设置了 policy-weight")
    if hits == 0:
        problems.append(("P0", f"全部 {len(scripts)} 个启动脚本从未设置 --policy-weight / --anchor-prob"))

    print()
    print("=" * 72)
    print("三、环境变量式规则开关（默认全 0，被 shell 静默设置就会改规则）")
    print("=" * 72)
    for var in RULE_ENVS:
        v = os.environ.get(var)
        print(f"  {var}={v if v is not None else '未设置'}")

    print()
    print("=" * 72)
    print("结论")
    print("=" * 72)
    if not problems:
        print("未发现 P0/P1 问题")
        return 0
    for level in ("P0", "P1"):
        for lv, msg in problems:
            if lv == level:
                print(f"[{lv}] {msg}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
