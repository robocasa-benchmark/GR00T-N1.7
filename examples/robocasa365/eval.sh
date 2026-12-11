#!/usr/bin/env bash
# Evaluate a fine-tuned GR00T N1.7 checkpoint on RoboCasa365: starts the policy server, then the sim client.
# Usage: MODEL_PATH=<checkpoint dir> OUT_DIR=<dir> bash eval.sh
# Env: SERVER_PYTHON / SIM_PYTHON (interpreters of the training and simulator environments; default "python"),
#      TASK_SET (target50), SPLIT (pretrain), N_EPISODES (30), SHARD (i/n, to split tasks across jobs), TASKS.
# Rerunning with the same OUT_DIR resumes (tasks with a stats.json are skipped).
set -euo pipefail
: "${MODEL_PATH:?}" "${OUT_DIR:?}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PORT=${PORT:-5555}
mkdir -p "$OUT_DIR"
cd "$HERE/../.."

"${SERVER_PYTHON:-python}" gr00t/eval/run_gr00t_server.py \
  --model-path "$MODEL_PATH" --embodiment-tag ROBOCASA_PANDA_OMRON --use-sim-policy-wrapper \
  --port "$PORT" > "$OUT_DIR/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  if (exec 3<>/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then break; fi
  kill -0 $SERVER_PID 2>/dev/null || { echo "policy server died, see $OUT_DIR/server.log"; exit 3; }
  sleep 5
done

# settings used for the reported results
export MUJOCO_GL=${MUJOCO_GL:-egl}
export ROBOCASA365_CAMERA_RESOLUTION=256   # the datasets were rendered at 256
export GR00T_CLIENT_TIMEOUT_MS=120000
"${SIM_PYTHON:-python}" "$HERE/eval_robocasa365.py" \
  --port "$PORT" \
  --task_set ${TASK_SET:-target50} \
  --split "${SPLIT:-pretrain}" \
  --n_episodes "${N_EPISODES:-30}" \
  --n_envs 5 \
  --n_action_steps 16 \
  --shard "${SHARD:-0/1}" \
  ${TASKS:+--tasks $TASKS} \
  --out_dir "$OUT_DIR"
