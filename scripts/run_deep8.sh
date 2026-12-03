#!/bin/bash
# 八小时轮：自博弈 480 次模拟、3 个 actor、手数上限对齐评测的 160 手。
# 评测固定 240 sims / 20 个固定开局 / 40 局，每 60 分钟一点（评测本身要约 20 分钟）。
# 用法: bash scripts/run_deep8.sh [小时数] [sims] [评测间隔分钟] [手数上限] [actor 数]
set -u
HOURS=${1:-8}
SIMS=${2:-480}
EVERY=${3:-60}
MAXPLY=${4:-160}
NACT=${5:-3}
cd "$(dirname "$0")/.." || exit 1
export POL_H1=512 POL_H2=512
RUN=${RUN:-runs/deep8}
LR=${LR:-5e-4}
STEPS=${STEPS:-20}
DIRI=${DIRI:-0.3}
MINBUF=${MINBUF:-300}
TILT=${TILT:-0}
MIX=${MIX:-0.25}
# 策略损失权重与锚点比例：不留在默认值里，显式传并落盘（0.1 是当初"策略梯度淹没价值"的实测修法）
POLW=${POLW:-0.1}
ANCHOR=${ANCHOR:-0.3}
# 静息(quiescence)开关：三处（产样本 / 门控 / 评测）必须同一个值
Q=${Q:-1}
if [ "$Q" = "1" ]; then LQ="--use-q"; AQ=""; else LQ=""; AQ="--no-q"; fi
EXTRA=""
[ "${NOPRELOAD:-0}" = "1" ] && EXTRA="--no-preload"
QUEUE=$RUN/queue
MODEL=$RUN/model.npz
mkdir -p "$QUEUE" "$RUN/games"
# 启动脚本自己留一份配置：learner 的 log_config 只覆盖它自己的参数
echo "[$(date +%H:%M:%S)] 启动配置 $(printf '%s ' HOURS=$HOURS SIMS=$SIMS EVERY=$EVERY MAXPLY=$MAXPLY NACT=$NACT LR=$LR STEPS=$STEPS MINBUF=$MINBUF POLW=$POLW ANCHOR=$ANCHOR Q=$Q DIRI=$DIRI MIX=$MIX TILT=$TILT NET=${NET:-mlp} RUN=$RUN)" >> "$RUN/events.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

.venv/bin/python src/learner.py --run "$RUN" --queue "$QUEUE" --model "$MODEL" \
    --hours "$HOURS" --resume $LQ --buffer 30000 --train-every 4 --lr "$LR" --steps "$STEPS" \
    --min-buffer "$MINBUF" --policy-weight "$POLW" --anchor-prob "$ANCHOR" $EXTRA \
    --eval-every "${EVAL_EVERY:-10}" --eval-games "${EVAL_GAMES:-20}" \
    --gate-every "${GATE_EVERY:-40}" --gate-games "${GATE_GAMES:-30}" &
LPID=$!
sleep 6

PIDS=""
# 每个 actor 包一层自重启：长跑里单个 actor 静默退出（无 traceback、不见 OOM）
# 会让吞吐量无声掉一半，而外层只看整脚本是否退出，发现不了。
for i in $(seq 1 "$NACT"); do
  (
    while true; do
        CSEARCH=${CSEARCH:-0} USE_AB=${USE_AB:-0} AB_NODES=${AB_NODES:-100000} \
        .venv/bin/python src/actor.py --id "$i" --queue "$QUEUE" --run "$RUN" --model "$MODEL" \
            --hours "$HOURS" --sims "$SIMS" --max-ply "$MAXPLY" --seed "$i" --drop-adjudicated $AQ \
            --dirichlet "$DIRI" --dirichlet-mix "$MIX" --tilt-prob "$TILT" \
            ${THIN:+--thin-prob "$THIN"}
        rc=$?
        [ -f "$RUN/.stop" ] && break
        kill -0 "$LPID" 2>/dev/null || break
        echo "[$(date +%H:%M:%S)] actor $i 退出 rc=$rc，5 秒后重启" >> "$RUN/events.log"
        sleep 5
    done
  ) &
  PIDS="$PIDS $!"
done

# EVERY=9999 表示这一轮不需要固定开局评测：别起 gauntlet（它会立刻开跑并啃掉 1/4 个核）
if [ "$EVERY" != "9999" ]; then
    GAI_HOURS=$(awk "BEGIN{print $HOURS+0.4}")
    nice -n 19 .venv/bin/python src/gauntlet.py --run "$RUN" --every-min "$EVERY" \
        --hours "$GAI_HOURS" --sims 240 $LQ --lines 20 --start-delay 180 &
fi

trap 'kill -TERM $LPID $PIDS 2>/dev/null' TERM INT
wait
