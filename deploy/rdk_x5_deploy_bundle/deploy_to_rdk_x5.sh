#!/usr/bin/env bash
# 从训练主机一键推送 ONNX 策略、动作 NPZ 与 YAML 配置到 RDK X5 的 roboparty_deploy 目录
# 用法: bash deploy_to_rdk_x5.sh [sunrise@192.168.12.1] [/home/sunrise/roboparty_deploy]
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_HOST="${1:-sunrise@192.168.12.1}"
REMOTE_DEPLOY_DIR="${2:-~/roboparty_deploy}"
REMOTE_RPO_DIR="${REMOTE_DEPLOY_DIR}/src/inference/robots/rpo"

echo ">>> 推送模型、动作与配置至 ${TARGET_HOST}:${REMOTE_RPO_DIR}"
scp "${BUNDLE_DIR}"/models/*.onnx "${TARGET_HOST}:${REMOTE_RPO_DIR}/models/"
scp "${BUNDLE_DIR}"/motions/*.npz "${TARGET_HOST}:${REMOTE_RPO_DIR}/motions/"
scp "${BUNDLE_DIR}"/configs/supermimic.yaml "${TARGET_HOST}:${REMOTE_RPO_DIR}/configs/"
scp "${BUNDLE_DIR}"/check_rdk_x5_env.sh "${TARGET_HOST}:${REMOTE_DEPLOY_DIR}/"

echo ">>> 推送完成！请在 RDK X5 终端执行："
echo "    cd ${REMOTE_DEPLOY_DIR}"
echo "    bash check_rdk_x5_env.sh"
echo "    ./tools/start_robot.sh --robot rpo --policy supermimic"
