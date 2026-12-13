#!/usr/bin/env python3
"""ROS 1 client for the upstream opt_dataloader.py node.

Publishes the synthetic scenario of scenario.py on /local_planning/init_ctrlpts,
/local_planning/corridor and /local_planning/idx (planner/* messages from msg/),
waits for the optimized trajectory on /local_planning/bspline_state and checks it.
Prints "[demo] ROS RESULT: PASS" or "[demo] ROS RESULT: FAIL".
"""
import os
import sys

import numpy as np
import rospy
from planner.msg import b_spline, corridor, ctrlpts, idx, plane

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenario import make_scenario  # noqa: E402

V_MAX = 5.0


def main():
    rospy.init_node("storm_demo_client")
    cps, corridors, start_idx = make_scenario()
    result = {}

    def on_bspline(msg):
        result["msg"] = msg

    rospy.Subscriber("/local_planning/bspline_state", b_spline, on_bspline)
    pub_c = rospy.Publisher("/local_planning/init_ctrlpts", ctrlpts, queue_size=1, latch=True)
    pub_k = rospy.Publisher("/local_planning/corridor", corridor, queue_size=1, latch=True)
    pub_i = rospy.Publisher("/local_planning/idx", idx, queue_size=1, latch=True)

    m_c = ctrlpts(x=list(cps[:, 0]), y=list(cps[:, 1]), z=list(cps[:, 2]))
    m_k = corridor(corridors=[plane(a=[q[0] for q in planes], b=[q[1] for q in planes],
                                    c=[q[2] for q in planes], d=[q[3] for q in planes])
                              for planes in corridors])
    m_i = idx(start_idx=list(start_idx))

    deadline = rospy.Time.now() + rospy.Duration(60.0)
    while not rospy.is_shutdown() and pub_c.get_num_connections() == 0:
        if rospy.Time.now() > deadline:
            print("[demo] opt_dataloader did not subscribe")
            print("[demo] ROS RESULT: FAIL")
            return 1
        rospy.sleep(0.2)
    pub_c.publish(m_c)
    pub_k.publish(m_k)
    pub_i.publish(m_i)
    print(f"[demo] published {len(cps)} control points, {len(corridors)} corridors, idx={start_idx}")

    deadline = rospy.Time.now() + rospy.Duration(120.0)
    while not rospy.is_shutdown() and "msg" not in result and rospy.Time.now() < deadline:
        rospy.sleep(0.2)
    if "msg" not in result:
        print("[demo] no trajectory received on /local_planning/bspline_state")
        print("[demo] ROS RESULT: FAIL")
        return 1

    msg = result["msg"]
    pos = np.stack([msg.x, msg.y, msg.z], axis=1)
    vel = np.stack([msg.vx, msg.vy, msg.vz], axis=1)
    acc = np.stack([msg.ax, msg.ay, msg.az], axis=1)
    knots = np.array(msg.duration)
    print(f"[demo] received b_spline: {len(pos)} samples, duration {knots[-1]:.2f} s, "
          f"{len(knots)} knots")
    print(f"[demo] start {pos[0].round(3)} end {pos[-1].round(3)}")
    print(f"[demo] max |v| per axis {np.abs(vel).max():.3f}, max |a| per axis {np.abs(acc).max():.3f}")
    ok = (len(pos) > 100 and knots[-1] < len(cps) and np.abs(vel).max() <= V_MAX + 1e-3
          and np.allclose(pos[0], cps[0], atol=1e-2) and np.linalg.norm(pos[-1] - cps[-1]) < 0.05)
    print(f"[demo] ROS RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
