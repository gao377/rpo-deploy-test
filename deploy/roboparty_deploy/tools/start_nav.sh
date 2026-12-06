#!/bin/bash

# 颜色定义，用于美化输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # 无颜色

print_success() {
    echo -e "${GREEN}$1${NC}"
}

print_info() {
    echo -e "${YELLOW}$1${NC}"
}

print_error() {
    echo -e "${RED}$1${NC}"
}

show_usage() {
    echo "用法: $0 [选项]"
    echo
    echo "在 screen 会话 nav_session 中启动 roboparty_legged_nav 导航栈。"
    echo
    echo "选项:"
    echo "  --rebuild, -b   强制重新编译 roboparty_legged_nav"
    echo "  --stop, -s      停止 nav_session，并在 /inference_node 运行时切回手柄控制"
    echo "  --help, -h      显示此帮助信息"
    echo
    echo "示例:"
    echo "  $0"
    echo "  $0 --rebuild"
    echo "  $0 --stop"
}

is_inference_node_running() {
    command -v ros2 &>/dev/null || return 1
    ros2 node list 2>/dev/null | grep -qE "(^|/)inference_node$"
}

setup_ros_env() {
    if [ -z "$AMENT_PREFIX_PATH" ]; then
        print_info "未检测到 ROS 2 环境，正在执行 source..."
        source /opt/ros/humble/setup.bash || {
            print_error "无法 source /opt/ros/humble/setup.bash，请检查路径是否正确"
            exit 1
        }
    fi
}

setup_dds_env() {
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export RMW_FASTRTPS_USE_QOS_FROM_XML=1
    export FASTRTPS_DEFAULT_PROFILES_FILE="$(pwd)/assets/rt_fastdds_profile.xml"
}

STOP=0
REBUILD=0

while [ $# -gt 0 ]; do
    case "$1" in
        --stop|-s)
            STOP=1
            shift
            ;;
        --rebuild|-b)
            REBUILD=1
            shift
            ;;
        --help|-h)
            show_usage
            exit 0
            ;;
        *)
            print_error "未知参数: $1"
            show_usage
            exit 1
            ;;
    esac
done

# 切换到 deploy/roboparty_deploy 目录
cd "$(dirname "$0")"
cd ..

if [ "$STOP" -eq 1 ]; then
    if ! command -v screen &>/dev/null; then
        print_error "screen 未安装"
        exit 1
    fi

    print_info "停止导航会话 nav_session..."
    if screen -list 2>/dev/null | grep -q "\.nav_session"; then
        screen -S nav_session -X quit 2>/dev/null || true
        print_success "已停止 nav_session"
    else
        print_info "nav_session 未在运行"
    fi

    if [ -f "$(pwd)/assets/rt_fastdds_profile.xml" ]; then
        setup_dds_env
    fi
    if [ -z "$AMENT_PREFIX_PATH" ] && [ -f /opt/ros/humble/setup.bash ]; then
        source /opt/ros/humble/setup.bash
    fi
    if [ -f install/setup.bash ]; then
        source install/setup.bash
    fi

    if is_inference_node_running; then
        print_info "检测到 /inference_node 正在运行，切回手柄控制 (/enable_joy_control)..."
        if timeout 5 ros2 service call /enable_joy_control std_srvs/srv/Trigger "{}" >/dev/null 2>&1; then
            print_success "已切换回手柄控制"
        else
            print_error "调用 /enable_joy_control 失败，请确认推理节点支持该服务或使用手柄 Y 键切换"
        fi
    else
        print_info "未检测到 /inference_node，跳过 /enable_joy_control 调用"
    fi
    exit 0
fi

# 设置 DDS 配置文件
setup_dds_env
print_info "设置 DDS 配置文件: $FASTRTPS_DEFAULT_PROFILES_FILE"
if [ ! -f "$FASTRTPS_DEFAULT_PROFILES_FILE" ]; then
    print_error "DDS 配置文件不存在: $FASTRTPS_DEFAULT_PROFILES_FILE"
    exit 1
fi

setup_ros_env

if ! command -v ros2 &>/dev/null; then
    print_error "ros2 未安装"
    exit 1
fi
if ! command -v screen &>/dev/null; then
    print_error "screen 未安装"
    exit 1
fi

# 若未编译或指定 --rebuild，则编译 roboparty_legged_nav
if [ ! -d "install/roboparty_legged_nav" ] || [ "$REBUILD" -eq 1 ]; then
    if ! command -v colcon &>/dev/null; then
        print_error "colcon 未安装，请安装 ROS 2 开发工具"
        exit 1
    fi
    print_info "编译导航包 roboparty_legged_nav..."
    colcon build --symlink-install --packages-select roboparty_legged_nav || {
        print_error "roboparty_legged_nav 编译失败"
        exit 1
    }
fi

if [ ! -f "install/setup.bash" ]; then
    print_error "未找到 install/setup.bash，请先编译工作空间"
    exit 1
fi
source install/setup.bash

if ! ros2 pkg prefix roboparty_legged_nav &>/dev/null; then
    print_error "roboparty_legged_nav 包未找到，请检查源码及编译结果"
    exit 1
fi

# 停止可能正在运行的 nav_session
print_info "停止现有导航会话..."
screen -S nav_session -X quit 2>/dev/null || true

# 若 inference_node 已运行，自动切换为 /cmd_vel 控制
if is_inference_node_running; then
    print_info "检测到 /inference_node 正在运行，启用 /cmd_vel 控制 (/enable_cmd_vel)..."
    if timeout 5 ros2 service call /enable_cmd_vel std_srvs/srv/Trigger "{}" >/dev/null 2>&1; then
        print_success "已自动切换至 /cmd_vel 控制"
    else
        print_error "调用 /enable_cmd_vel 失败！请确认推理节点已编译最新版本，或按手柄 Y 键手动切换"
    fi
else
    print_info "警告: 未检测到 /inference_node，暂未调用 /enable_cmd_vel"
    print_info "请稍后先运行 ./tools/start_robot.sh 启动推理节点，并按手柄 Y 键或运行:"
    print_info "  ros2 service call /enable_cmd_vel std_srvs/srv/Trigger \"{}\""
fi

print_info "启动 nav_session (roboparty_legged_nav)..."
screen -dmS nav_session bash -c "source install/setup.bash; export RMW_IMPLEMENTATION='$RMW_IMPLEMENTATION'; export RMW_FASTRTPS_USE_QOS_FROM_XML='$RMW_FASTRTPS_USE_QOS_FROM_XML'; export FASTRTPS_DEFAULT_PROFILES_FILE='$FASTRTPS_DEFAULT_PROFILES_FILE'; ros2 launch roboparty_legged_nav legged_nav.launch.py; exec bash"
sleep 2

if ! screen -list 2>/dev/null | grep -q "\.nav_session"; then
    print_error "nav_session 启动失败，请检查 roboparty_legged_nav 配置与日志"
    exit 1
fi

print_success "----------------------------------------"
print_success "导航栈已在后台成功启动 (nav_session)！"
print_success "查看导航输出: screen -r nav_session"
print_success "----------------------------------------"
print_info "若要退出 screen 会话，按 Ctrl+A 然后按 D"
print_info "发送多点航路点: ros2 run roboparty_legged_nav send_waypoints <args>"
print_info "发送单点目标:   向 /goal_pose 发布 geometry_msgs/msg/PoseStamped (或使用 RViz 2D Goal Pose)"
print_info "手柄预设触发 (自动切至 /cmd_vel):"
print_info "  - D-Pad Up   或 Start : 前进 3.0 m (/nav_forward_3m)"
print_info "  - D-Pad Left 或 Back  : 左前方 45° 前进 3.0 m (/nav_left45_3m)"
print_info "  - D-Pad Down          : 取消导航 (/cancel_nav)"
print_info "  - 右摇杆或 A/B/X/Y    : 手动接管并取消当前自主导航"
print_info "命令行预设示例: ros2 run roboparty_legged_nav send_waypoints --preset forward_3m"
print_info "停止导航并恢复手柄控制: ./tools/start_nav.sh --stop"
