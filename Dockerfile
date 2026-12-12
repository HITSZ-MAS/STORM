# STORM (IROS 2025) back-end optimizer in ROS 1 Noetic, headless demo.
#
# The repository ships only the back-end (scripts/*.py: B-spline control-point
# QP + knot-time LP, iterated) and the ROS messages (msg/*.msg) that the node
# scripts/opt_dataloader.py expects inside a catkin package named "planner".
# This image wraps them in that package (docker/planner/) and feeds a
# synthetic Z-shaped safe-flight corridor (docker/demo/scenario.py).
#
# Build:   docker build -t osrr/hitsz-mas__storm:demo .
#
# Run the demo (CPU only; offline optimizer + upstream ROS node, ends with
#          "[demo] RESULT: PASS|FAIL"):
#          docker run --rm osrr/hitsz-mas__storm:demo
#
# Keep the logs and the optimized trajectory (CSV) on the host:
#          docker run --rm -e STORM_OUT=/out -v "$PWD/out:/out" \
#              --user "$(id -u):$(id -g)" osrr/hitsz-mas__storm:demo
#
# Offline optimizer only (no roscore):
#          docker run --rm osrr/hitsz-mas__storm:demo \
#              python3 /catkin_ws/src/planner/docker/demo/storm_offline_demo.py

FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-numpy python3-scipy python3-sympy python3-cvxopt \
        ros-noetic-visualization-msgs ros-noetic-geometry-msgs \
    && rm -rf /var/lib/apt/lists/*

# Catkin package "planner" = repository + package.xml/CMakeLists.txt from docker/planner
COPY . /catkin_ws/src/planner
RUN cp /catkin_ws/src/planner/docker/planner/package.xml /catkin_ws/src/planner/docker/planner/CMakeLists.txt \
        /catkin_ws/src/planner/ \
    && touch /catkin_ws/src/planner/docker/CATKIN_IGNORE \
    && chmod +x /catkin_ws/src/planner/scripts/opt_dataloader.py \
        /catkin_ws/src/planner/docker/demo/*.py /catkin_ws/src/planner/docker/demo/run_demo.bash \
    && . /opt/ros/noetic/setup.sh \
    && cd /catkin_ws && catkin_make \
    && rm -rf /catkin_ws/build

RUN useradd --create-home --shell /bin/bash storm
USER storm
WORKDIR /home/storm

CMD ["/catkin_ws/src/planner/docker/demo/run_demo.bash"]
