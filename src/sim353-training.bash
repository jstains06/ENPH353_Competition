# Source this file in Bash after sourcing the competition workspace.

_sim353_training_request() {
    local action=$1 request_type=$2 request=$3 response

    if ! command -v gz >/dev/null; then
        printf '%s\n' 'Source the competition workspace before running Gazebo commands.' >&2
        return 1
    fi

    if ! response=$(gz service -s "/world/fast_world/$action/blocking" \
        --reqtype "$request_type" --reptype gz.msgs.Boolean \
        --timeout 5000 --req "$request"); then
        return 1
    fi

    if [[ ! $response =~ ^[[:space:]]*data:[[:space:]]+true[[:space:]]*$ ]]; then
        printf 'Gazebo did not confirm %s in fast_world.\n' "$action" >&2
        if [[ -n $response ]]; then
            printf '%s\n' "$response" >&2
        fi
        return 1
    fi
}

_sim353_remove_model() {
    _sim353_training_request remove gz.msgs.Entity "name: \"$1\" type: MODEL" || return
    printf 'Removed %s from this run.\n' "$1"
}

alias sim353-no-pedestrian='_sim353_remove_model pedestrian_npc'
alias sim353-no-truck='_sim353_remove_model truck_npc'
alias sim353-pose='gz model -m my_robot -p'

sim353-place() {
    if (( $# < 3 || $# > 4 )); then
        printf 'Usage: sim353-place X Y YAW_DEGREES [Z]\n' >&2
        return 2
    fi

    local request
    request=$(python3 - "$1" "$2" "$3" "${4-0.1}" <<'PY'
import math
import sys

try:
    x, y, yaw_degrees, z = map(float, sys.argv[1:])
except ValueError:
    sys.exit('X, Y, yaw, and Z must be numbers.')

if not all(map(math.isfinite, (x, y, yaw_degrees, z))):
    sys.exit('X, Y, yaw, and Z must be finite.')

half_yaw = math.radians(yaw_degrees) / 2
print(f'name: "my_robot" position: {{x: {x} y: {y} z: {z}}} '
      f'orientation: {{z: {math.sin(half_yaw)} w: {math.cos(half_yaw)}}}')
PY
    ) || return 2

    _sim353_training_request set_pose gz.msgs.Pose "$request" || return
    printf 'Placed my_robot at x=%s, y=%s, z=%s, yaw=%s degrees.\n' "$1" "$2" "${4-0.1}" "$3"
}

# Practice the climb from the pink line at the base of the mountain.
sim353-mountain() {
    ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist '{}' >/dev/null || return
    sim353-place 3.981 2.306 180 || return
    ros2 launch controller_pkg control.launch.xml mountain_only:=true fixed_steps:=true
}
