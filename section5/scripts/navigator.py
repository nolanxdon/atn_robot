#!/usr/bin/env python3
"""A* planning, cubic spline smoothing, and differential-flatness tracking."""
import numpy as np
import rclpy
from scipy.interpolate import splrep, splev
from asl_tb3_lib.navigation import BaseNavigator, TrajectoryPlan
from asl_tb3_lib.math_utils import wrap_angle
from asl_tb3_msgs.msg import TurtleBotControl
from astar import AStar
from std_msgs.msg import Bool


class Navigator(BaseNavigator):
    def __init__(self):
        super().__init__("navigator")
        self.kp_heading = 2.0
        self.kp = 2.0
        self.kd = 2.0
        self.v_desired = 0.15
        self.spline_alpha = 0.05
        self.V_PREV_THRESH = 1e-4
        self.v_prev = 0.0
        self.t_prev = 0.0
        self.paused = False
        self.resume_goal = None

        self.recovery_path = None
        self.recovery_goal = None
        self.recovery_planner = None
        self.recovery_start_time = None
        self.recovery_speed = 0.05
        self.recovery_blocked = False

        self.declare_parameter("enable_recovery", False)

        self.nav_pause_sub = self.create_subscription(
            Bool,
            '/nav_pause',
            self.nav_pause_callback,
            10
        )

    def nav_pause_callback(self, msg: Bool):

        if msg.data and not self.paused:

            self.paused = True

            if self.recovery_path is not None:
                self.resume_goal = self.recovery_goal
                self.recovery_path = None
                self.recovery_goal = None
                self.recovery_planner = None
                self.recovery_start_time = None

            elif self.is_planned:
                self.resume_goal = self.goal

            else:
                self.resume_goal = None

            self.is_planned = False
            self.stop()

            self.get_logger().info("Navigation paused")

        elif not msg.data and self.paused:

            self.paused = False

            self.get_logger().info("Navigation resumed")

            if self.resume_goal is not None:
                goal = self.resume_goal
                self.resume_goal = None
                self.replan(goal)

    def can_compute_control(self):
        if self.paused or self.recovery_blocked:
            return False

        if self.recovery_path is not None:
            return True

        return super().can_compute_control()

    def replan(self, goal):
        if self.paused:
            self.resume_goal = goal
            return

        if self.recovery_path is not None:
            return

        if self.occupancy is None or self.state is None:
            return

        start = np.array([self.state.x, self.state.y])

        if not self.occupancy.is_free(start):

            self.stop()
            self.is_planned = False

            if self.recovery_blocked:
                return

            if not self.get_parameter("enable_recovery").value:
                self.recovery_blocked = True
                self.get_logger().warn(
                    "Invalid start: recovery disabled"
                )
                return

            self.start_recovery(goal)
            return

        self.recovery_blocked = False
        super().replan(goal)

    def start_recovery(self, goal):

        start = np.array([self.state.x, self.state.y])

        lower = np.asarray(self.occupancy.origin_xy)

        upper = lower + (
            self.occupancy.size_xy - 1
        ) * self.occupancy.resolution

        planner = AStar(
            tuple(lower),
            tuple(upper),
            tuple(start),
            (goal.x, goal.y),
            self.occupancy,
            self.get_parameter("plan_resolution").value
        )

        path = planner.find_recovery_path()

        if path is None:
            self.recovery_blocked = True
            self.stop()

            self.get_logger().error(
                "Recovery blocked: no safe escape path"
            )
            return

        self.recovery_path = path
        self.recovery_goal = goal
        self.recovery_planner = planner
        self.recovery_start_time = self.get_clock().now()

        self.get_logger().info(
            f"Recovery path found toward {path[-1]}"
        )

    def compute_control(self):

        if self.paused or self.recovery_blocked:
            return TurtleBotControl(v=0.0, omega=0.0)

        if self.recovery_path is not None:
            return self.compute_recovery_control()

        control = super().compute_control()

        if (
                self.recovery_path is not None
                or self.recovery_blocked
                or not self.is_planned
        ):
            return TurtleBotControl(v=0.0, omega=0.0)

        return control

    def abort_recovery(self, reason):

        self.stop()
        self.recovery_path = None
        self.recovery_planner = None
        self.recovery_start_time = None
        self.recovery_blocked = True
        self.is_planned = False

        self.get_logger().error(
            f"Recovery aborted: {reason}"
        )

        return TurtleBotControl(v=0.0, omega=0.0)

    def compute_recovery_control(self):

        position = np.array([
            self.state.x,
            self.state.y
        ])

        target = self.recovery_path[-1]

        elapsed = (
                          self.get_clock().now()
                          - self.recovery_start_time
                  ).nanoseconds * 1e-9

        if elapsed > 30.0:
            return self.abort_recovery("Timeout")

        # Always use the latest occupancy map.
        self.recovery_planner.occupancy = self.occupancy

        delta = target - position
        distance = np.linalg.norm(delta)

        samples = np.linspace(
            position,
            target,
            max(4, int(np.ceil(distance / 0.01)) + 1)
        )

        if not all(
                self.recovery_planner.is_recovery_free(p)
                for p in samples
        ):
            return self.abort_recovery(
                "Escape path no longer clear"
            )

        if (
                distance < 0.025
                and self.occupancy.is_free(position)
        ):
            goal = self.recovery_goal

            self.stop()
            self.recovery_path = None
            self.recovery_goal = None
            self.recovery_planner = None
            self.recovery_start_time = None
            self.recovery_blocked = False

            self.get_logger().info(
                "Recovery successful. Resuming navigation."
            )

            self.replan(goal)

            return TurtleBotControl(v=0.0, omega=0.0)

        if distance < 0.01:
            return self.abort_recovery(
                "Escape target reached but start still invalid"
            )

        heading = np.arctan2(delta[1], delta[0])

        error = wrap_angle(
            heading - self.state.theta
        )

        # Align before translating.
        if abs(error) > 0.10:
            return TurtleBotControl(
                v=0.0,
                omega=float(np.clip(
                    2.0 * error, -0.5, 0.5
                ))
            )

        return TurtleBotControl(
            v=float(min(
                self.recovery_speed, distance
            )),
            omega=float(np.clip(
                2.0 * error, -0.3, 0.3
            ))
        )

    def compute_heading_control(self, state, goal):
        return TurtleBotControl(
            v=0.0, omega=float(self.kp_heading * wrap_angle(goal.theta - state.theta)))

    def compute_trajectory_tracking_control(self, state, plan, t):
        dt = max(0.0, t - self.t_prev)
        sample_t = np.clip(t, 0.0, plan.duration)
        xd, xd_dot, xd_ddot = [float(splev(sample_t, plan.path_x_spline, der=i))
                                for i in range(3)]
        yd, yd_dot, yd_ddot = [float(splev(sample_t, plan.path_y_spline, der=i))
                                for i in range(3)]
        # Avoid the singular inverse of the flatness map at zero speed.
        v = max(self.v_prev, self.V_PREV_THRESH)
        c, s = np.cos(state.theta), np.sin(state.theta)
        ux = xd_ddot + self.kp * (xd - state.x) + self.kd * (xd_dot - v * c)
        uy = yd_ddot + self.kp * (yd - state.y) + self.kd * (yd_dot - v * s)
        acceleration = c * ux + s * uy
        omega = (-s * ux + c * uy) / v
        v_command = v + acceleration * dt
        # BaseController clips the outgoing command. Remember that applied speed.
        self.v_prev = float(min(self.v_max, max(-self.v_max, v_command)))
        self.t_prev = t
        return TurtleBotControl(v=float(v_command), omega=float(omega))

    def compute_trajectory_plan(self, state, goal, occupancy, resolution, horizon):
        start = np.array([state.x, state.y])
        target = np.array([goal.x, goal.y])
        lower, upper = start - horizon, start + horizon
        # The library's occupancy checker does not reject points outside its map.
        # Restrict the search to actual map cells as well as the planning horizon.
        if hasattr(occupancy, "origin_xy"):
            lower = np.maximum(lower, occupancy.origin_xy)
            upper = np.minimum(upper, occupancy.origin_xy +
                               (occupancy.size_xy - 1) * occupancy.resolution)
        astar = AStar(tuple(lower), tuple(upper), tuple(start), tuple(target),
                      occupancy, resolution)
        if not astar.solve():
            self.get_logger().warn("DEBUG: A* failed to find a path")
            return None

        if len(astar.path) < 4:
            self.get_logger().warn(
                f"DEBUG: A* path too short: {len(astar.path)} points"
            )
            return None
        self.v_prev = 0.0
        self.t_prev = 0.0
        path = np.asarray(astar.path)

        self.get_logger().info(
            f"A* path contains {len(path)} points"
        )

        if not all(astar.is_free(point) for point in path):
            self.get_logger().warn(
                "Original A* path contains occupied points"
            )
            return None

        ts = np.r_[0.0, np.cumsum(
            np.linalg.norm(np.diff(path, axis=0), axis=1)
            / self.v_desired
        )]

        sx = splrep(ts, path[:, 0], k=3, s=self.spline_alpha)
        sy = splrep(ts, path[:, 1], k=3, s=self.spline_alpha)

        check_t = np.linspace(
            0.0, ts[-1], max(1000, 20 * len(path))
        )

        samples = np.column_stack((
            splev(check_t, sx),
            splev(check_t, sy)
        ))

        if not all(astar.is_free(point) for point in samples):
            self.get_logger().warn(
                "Smoothed trajectory intersects obstacles"
            )
            return None

        # Evaluate nominal trajectory velocity requirements.
        dx = splev(check_t, sx, der=1)
        dy = splev(check_t, sy, der=1)
        ddx = splev(check_t, sx, der=2)
        ddy = splev(check_t, sy, der=2)

        speed_squared = dx ** 2 + dy ** 2
        speed = np.sqrt(speed_squared)

        # Reject near-singular trajectories.
        if np.any(speed < 1e-4):
            self.get_logger().warn(
                "Trajectory contains near-zero tangent velocity"
            )
            return None

        omega = (dx * ddy - dy * ddx) / speed_squared

        # Reserve 20% of control authority for corrections.
        v_limit = 0.8 * self.get_parameter("v_max").value
        omega_limit = 0.8 * self.get_parameter("om_max").value

        time_scale = max(
            1.0,
            float(np.max(speed)) / v_limit,
            float(np.max(np.abs(omega))) / omega_limit
        )

        # Stretch time without changing the spatial trajectory.
        sx = (sx[0] * time_scale, sx[1], sx[2])
        sy = (sy[0] * time_scale, sy[1], sy[2])

        self.get_logger().info(
            f"Trajectory time scale: {time_scale:.2f}"
        )

        return TrajectoryPlan(
            path=path,
            path_x_spline=sx,
            path_y_spline=sy,
            duration=float(ts[-1] * time_scale)
        )


def main(args=None):
    rclpy.init(args=args)
    node = Navigator()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
