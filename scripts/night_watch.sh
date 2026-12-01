#!/bin/bash
# 夜间巡检：打印状态；如果链路死了（没有 actor/learner 且没跑完 14 轮），自动重启。
cd "$(dirname "$0")/.." || exit 1
echo "=== $(date +%H:%M) ==="
cat runs/night_chain/ledger.tsv
tail -3 logs/night_chain.log
N=$(ps aux | grep -cE "[a]ctor.py|[l]earner.py|[n]ight_chain")
DONE=$(($(wc -l < runs/night_chain/ledger.tsv) - 1))
echo "进程数 $N，已完成轮次 $DONE"
if [ "$N" -eq 0 ] && [ "$DONE" -lt 14 ]; then
    echo "链路已死，重启"
    setsid .venv/bin/python -u scripts/night_chain.py 14 20 >> logs/night_chain.log 2>&1 &
    sleep 3
    echo "重启后进程数 $(ps aux | grep -cE '[a]ctor.py|[l]earner.py|[n]ight_chain')"
fi
