#!/bin/bash
# Default container command: offline STORM demo, then the upstream ROS node
# (opt_dataloader.py) driven by storm_ros_client.py. Ends with
# "[demo] RESULT: PASS" only if both parts pass.
set -u
source /opt/ros/noetic/setup.bash
source /catkin_ws/devel/setup.bash
DEMO_DIR=/catkin_ws/src/planner/docker/demo
OUT_DIR="${STORM_OUT:-$(mktemp -d)}"
export STORM_OUT="$OUT_DIR"

echo "[demo] === 1/2 offline optimizer (no ROS) ==="
python3 "$DEMO_DIR/storm_offline_demo.py"
offline=$?

echo "[demo] === 2/2 ROS node opt_dataloader.py ==="
export ROS_HOME="$OUT_DIR/ros"
roscore -p "${ROS_PORT:-11311}" > "$OUT_DIR/roscore.log" 2>&1 &
core=$!
for _ in $(seq 50); do rostopic list > /dev/null 2>&1 && break; sleep 0.2; done
# opt_dataloader prints one "speed:" line per sample; keep it in a file.
rosrun planner opt_dataloader.py > "$OUT_DIR/opt_dataloader.log" 2>&1 &
node=$!
python3 "$DEMO_DIR/storm_ros_client.py"
ros=$?
grep -v '^speed:' "$OUT_DIR/opt_dataloader.log" | grep -v '^====' | head -20
kill "$node" "$core" 2> /dev/null
wait 2> /dev/null
echo "[demo] logs and trajectory CSV in $OUT_DIR"

if [ "$offline" -eq 0 ] && [ "$ros" -eq 0 ]; then
  echo "[demo] RESULT: PASS"
  exit 0
fi
echo "[demo] RESULT: FAIL"
exit 1
