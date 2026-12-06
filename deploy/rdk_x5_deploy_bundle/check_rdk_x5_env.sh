#!/usr/bin/env bash
# RDK X5 上机前一键硬件与实时环境自检脚本 (依据 rpo_deploy_CN.md 标准)
# 在 RDK X5 (sunrise) 上 roboparty_deploy 根目录运行: bash check_rdk_x5_env.sh
set -euo pipefail

echo "=================================================="
echo " RPO v2 @ Horizon RDK X5 部署前置自检"
echo "=================================================="

echo "[1/6] 系统内核与内存检查 (预期: Ubuntu 22.04, 6.1.83 RT, ~8GB RAM)"
uname -a
free -h | head -n 2

echo "[2/6] 实时调度优先级 ulimit -r 检查 (预期: 98)"
RT_LIM=$(ulimit -r || echo 0)
echo "  当前 ulimit -r = ${RT_LIM}"
if [ "${RT_LIM}" -lt 98 ]; then
  echo "  [FAIL] 请在 /etc/security/limits.conf 添加:"
  echo "         $(whoami) - rtprio 98"
  echo "         $(whoami) - memlock unlimited"
  echo "         并重启 RDK X5!"
else
  echo "  [OK] 实时优先级已就绪"
fi

echo "[3/6] ROS 2 发行版与编译依赖检查 (预期: humble 或 jazzy)"
if [ -f /opt/ros/humble/setup.bash ]; then
  echo "  [OK] 检测到 ROS 2 Humble"
elif [ -f /opt/ros/jazzy/setup.bash ]; then
  echo "  [OK] 检测到 ROS 2 Jazzy"
else
  echo "  [FAIL] 未找到 /opt/ros/humble 或 jazzy!"
fi
for pkg in ccache screen; do
  command -v "$pkg" >/dev/null 2>&1 && echo "  [OK] $pkg 已安装" || echo "  [WARN] 缺少 $pkg (sudo apt install -y ccache libfmt-dev libspdlog-dev libeigen3-dev screen zlib1g-dev)"
done

echo "[4/6] 四路 USB2CAN 接口检查 (can0=左腿, can1=右腿+腰, can2=左臂, can3=右臂)"
for iface in can0 can1 can2 can3; do
  if ip link show "$iface" >/dev/null 2>&1; then
    STATE=$(ip -details link show "$iface" | tr '\n' ' ')
    echo "  [OK] $iface 在线: $(ip -br link show "$iface")"
  else
    echo "  [WARN] 未检测到 $iface (请确认 USB3.0 接线及 99-auto-up-devs-sunrise.rules)"
  fi
done

echo "[5/6] HiPNUC IMU 串口检查 (/dev/ttyUSB0, 921600, >200Hz)"
if [ -e /dev/ttyUSB0 ]; then
  ls -l /dev/ttyUSB0
else
  echo "  [WARN] 未检测到 /dev/ttyUSB0"
fi

echo "[6/6] 腰部零偏配置核对 (src/inference/robots/rpo/robot.yaml)"
if [ -f "src/inference/robots/rpo/robot.yaml" ]; then
  grep -A 5 "motor_zero_offset" src/inference/robots/rpo/robot.yaml || true
  echo "  提示: 腰部 yaw 限位块标定保留 2.093；打印件固定标定请改为 0.0！"
fi
echo "=================================================="
