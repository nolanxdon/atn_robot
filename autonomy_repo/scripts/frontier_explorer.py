#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
import numpy as np
from asl_tb3_lib.grids import StochOccupancyGrid2D
from asl_tb3_msgs.msg import TurtleBotState
from std_msgs.msg import Bool
from scipy.signal import convolve2d


# this ROS2 node is responsible for autonomous frontier exploration
# uses the occupancy map and robot position to identify unexplored regions and sends navigation goals to the navigator
class FrontierExplorer(Node):
    def __init__(self):
        super().__init__('frontier_explorer')

        self.occupancy = None
        self.state = None
        self.navigating = False
        self.current_frontier = None

        # Exploration recovery
        self.failed_frontiers = []
        self.consecutive_failures = 0
        self.exclusion_radius = 0.2
        self.min_frontier_distance = 0.15
        self.last_goal_time = None
        self.retry_delay = 1.0
        self.rng = np.random.default_rng()

        self.blacklist_reset_timer = self.create_timer(
            30.0,
            self.reset_failed_frontiers
        )

        self.map_sub = self.create_subscription(
            OccupancyGrid,
            '/map',
            self.map_callback,
            10
        )

        self.state_sub = self.create_subscription(
            TurtleBotState,
            '/state',
            self.state_callback,
            10
        )

        # Subscribe to navigation results.
        # The callback is triggered when the navigator reports
        # whether a navigation goal succeeded or failed.
        self.nav_success_sub = self.create_subscription(
            Bool,
            '/nav_success',
            self.nav_success_callback,
            10
        )

        self.detector_sub = self.create_subscription(
            Bool,
            '/stop_sign_detected',
            self.detector_callback,
            10
        )

        self.nav_pause_pub = self.create_publisher(
            Bool,
            '/nav_pause',
            10
        )

        # Perception state
        self.stop_start_time = None
        self.stop_duration = 5.5
        self.stop_sign_latched = False
        self.stop_sign_clear_time = None

        self.person_present = False
        self.person_clear_time = None
        self.person_clear_duration = 2.0

        self.mission_complete = False
        self.stopped = False

        self.declare_parameter("require_detector", False)
        self.require_detector = self.get_parameter("require_detector").value
        self.detector_timeout = 2.0
        self.last_detection = {
            "stop_sign": None,
            "person": None,
            "reindeer": None,
        }

        self.person_sub = self.create_subscription(
            Bool,
            '/person_detected',
            self.person_callback,
            10
        )

        self.reindeer_sub = self.create_subscription(
            Bool,
            '/reindeer_detected',
            self.reindeer_callback,
            10
        )

        self.perception_timer = self.create_timer(
            0.1,
            self.update_pause
        )

        self.stopped = self.require_detector

        # Periodically checks whether the robot is ready for a new goal.
        # Frontier selection will only occur when the robot is not navigating.
        self.exploration_timer = self.create_timer(
            1.0,
            self.exploration_callback
        )

        # Publishes selected frontier positions as navigation goals.
        # The navigator receives these goals on /cmd_nav and attempts
        # to plan a collision-free trajectory to each destination.
        self.goal_pub = self.create_publisher(
            TurtleBotState,
            '/cmd_nav',
            10
        )

    # executes whenever a new occupancy grid is received from /map
    # converts the OccupancyGrid message into a StochOccupancyGrid2d object and stores it
    # for use by the frontier exploration algorithm
    # Does not select or publish a new navigation goal
    def map_callback(self, msg: OccupancyGrid):
        # self.get_logger().info("DEBUG: Map received")

        self.occupancy = StochOccupancyGrid2D(
            resolution=msg.info.resolution,
            size_xy=np.array([msg.info.width, msg.info.height]),
            origin_xy=np.array([
                msg.info.origin.position.x,
                msg.info.origin.position.y
            ]),
            window_size=9,
            probs=msg.data
        )

        self.try_explore()

        # self.get_logger().info("DEBUG: Map processing complete")

    # Executes whenever the robot publishes an updated state.
    # Stores the latest position and orientation so the exploration
    # algorithm can calculate distances to candidate frontiers.
    def state_callback(self, msg: TurtleBotState):
        first_state = self.state is None
        self.state = msg

        if first_state:
            self.try_explore()


    def detector_callback(self, msg: Bool):

        now = self.get_clock().now()
        self.last_detection["stop_sign"] = now

        if msg.data:
            self.stop_sign_clear_time = None

            if not self.stop_sign_latched:
                self.stop_sign_latched = True
                self.stop_start_time = now

                self.get_logger().info(
                    "Stop sign detected: stopping for 5.5 seconds"
                )

        elif self.stop_sign_clear_time is None:
            self.stop_sign_clear_time = now

        elif (
            now - self.stop_sign_clear_time
        ).nanoseconds * 1e-9 >= 2.0:
            self.stop_sign_latched = False

        self.update_pause()


    def person_callback(self, msg: Bool):

        now = self.get_clock().now()
        previous = self.last_detection["person"]
        self.last_detection["person"] = now

        if previous is not None:
            gap = (now - previous).nanoseconds * 1e-9

            if gap > self.detector_timeout:
                self.person_clear_time = None

        if msg.data:

            if not self.person_present:
                self.get_logger().info(
                    "Pedestrian detected: stopping"
                )

            self.person_present = True
            self.person_clear_time = None

        elif self.person_present:

            if self.person_clear_time is None:
                self.person_clear_time = now

            elapsed = (
                now - self.person_clear_time
            ).nanoseconds * 1e-9

            if elapsed >= self.person_clear_duration:
                self.person_present = False
                self.person_clear_time = None

                self.get_logger().info(
                    "Pedestrian no longer detected"
                )

        self.update_pause()


    def reindeer_callback(self, msg: Bool):

        self.last_detection["reindeer"] = self.get_clock().now()

        if msg.data and not self.mission_complete:

            self.mission_complete = True

            self.get_logger().info(
                "SUCCESS: RUDOLPH FOUND!"
            )

        self.update_pause()


    def update_pause(self):

        now = self.get_clock().now()

        # Check whether the stop sign timer has expired.
        if self.stop_start_time is not None:

            elapsed = (
                now - self.stop_start_time
            ).nanoseconds * 1e-9

            if elapsed >= self.stop_duration:
                self.stop_start_time = None

        # Stop if required detector messages are missing or stale.
        detector_stale = False

        if self.require_detector:
            detector_stale = any(
                stamp is None or
                (now - stamp).nanoseconds * 1e-9
                > self.detector_timeout
                for stamp in self.last_detection.values()
            )

        # Combine all independent stopping conditions.
        should_stop = (
            self.stop_start_time is not None
            or self.person_present
            or self.mission_complete
            or detector_stale
        )

        if should_stop != self.stopped:

            self.stopped = should_stop

            if self.stopped:
                self.get_logger().info("Navigation paused")
            else:
                self.get_logger().info("Navigation resumed")

        self.nav_pause_pub.publish(
            Bool(data=self.stopped)
        )


    def nav_success_callback(self, msg: Bool):

        if not self.navigating:
            return

        self.navigating = False

        if msg.data:
            self.consecutive_failures = 0
            self.failed_frontiers.clear()
            self.get_logger().info("Frontier reached successfully")

        else:
            self.consecutive_failures += 1

            if self.current_frontier is not None:
                self.failed_frontiers.append(
                    self.current_frontier.copy()
                )

            self.get_logger().warn(
                f"Navigation unsuccessful. "
                f"Consecutive failures: {self.consecutive_failures}"
            )

        self.current_frontier = None
        self.last_goal_time = self.get_clock().now()

        self.try_explore()


    def reset_failed_frontiers(self):

        if not self.navigating and not self.stopped:
            self.failed_frontiers.clear()

    def exploration_callback(self):

        if self.stopped:
            return

        self.try_explore()


    def try_explore(self):

        if self.navigating or self.stopped:
            return

        if self.occupancy is None or self.state is None:
            return

        now = self.get_clock().now()

        if self.last_goal_time is not None:
            elapsed = (
                now - self.last_goal_time
            ).nanoseconds * 1e-9

            if elapsed < self.retry_delay:
                return

        self.last_goal_time = now

        frontiers = self.find_frontiers()

        if len(frontiers) == 0:
            return

        position = np.array([
            self.state.x,
            self.state.y
        ])

        distances = np.linalg.norm(
            frontiers - position,
            axis=1
        )

        frontiers = frontiers[
            distances >= self.min_frontier_distance
        ]

        for failed in self.failed_frontiers:

            if len(frontiers) == 0:
                break

            distances = np.linalg.norm(
                frontiers - failed,
                axis=1
            )

            frontiers = frontiers[
                distances > self.exclusion_radius
            ]

        if len(frontiers) == 0:
            return

        if self.consecutive_failures > 0:

            index = self.rng.integers(len(frontiers))
            frontier = frontiers[index]

            self.get_logger().info(
                "Selecting an alternative exploration target"
            )

        else:

            distances = np.linalg.norm(
                frontiers - position,
                axis=1
            )

            frontier = frontiers[np.argmin(distances)]

        self.publish_frontier(frontier)

    def find_frontiers(self):

        occupancy = self.occupancy

        self.get_logger().info(
            f"Map shape: {occupancy.probs.shape}, "
            f"min: {np.min(occupancy.probs)}, "
            f"max: {np.max(occupancy.probs)}"
        )

        window_size = occupancy.window_size

        unknown = occupancy.probs == -1
        occupied = occupancy.probs > 0
        unoccupied = occupancy.probs == 0

        # Create a neighborhood search kernel
        kernel = np.ones((window_size, window_size))

        # Require at least 20% unknown cells
        unknown_count = convolve2d(unknown, kernel, mode='same')
        unknown_fraction = unknown_count / (window_size ** 2)
        valid_unknown = unknown_fraction >= 0.20

        # Reject neighborhoods containing occupied cells
        occupied_count = convolve2d(occupied, kernel, mode='same')
        valid_occupied = occupied_count == 0

        # Require at least 30% free cells
        unoccupied_count = convolve2d(unoccupied, kernel, mode='same')
        unoccupied_fraction = unoccupied_count / (window_size ** 2)
        valid_unoccupied = unoccupied_fraction >= 0.30

        # Combine the three conditions
        valid_frontiers = (
                valid_unknown &
                valid_occupied &
                valid_unoccupied &
                unoccupied
        )

        # Convert valid grid indices into world coordinates
        rows, cols = np.where(valid_frontiers)
        grid_xy = np.column_stack((cols, rows))

        frontier_states = occupancy.grid2state(grid_xy)

        # Keep only candidates accepted by the occupancy checker
        frontier_states = np.array([
            point for point in frontier_states
            if occupancy.is_free(point)
        ]).reshape(-1, 2)

        return frontier_states

    # Sends the next candidate frontier to the navigator.
    # Removes the selected candidate from the list so that
    # a failed navigation attempt can move to the next one.

    def publish_frontier(self, frontier):

        if self.stopped or self.navigating:
            return

        goal = TurtleBotState()

        goal.x = float(frontier[0])
        goal.y = float(frontier[1])
        goal.theta = 0.0

        self.current_frontier = frontier.copy()
        self.navigating = True

        self.goal_pub.publish(goal)

        self.get_logger().info(
            f"Exploring toward ({goal.x:.2f}, {goal.y:.2f})"
        )

# Initializes ROS2, creates the frontier exploration node,
# and keeps it running so it can process incoming messages.
def main(args=None):
    rclpy.init(args=args)

    explorer = FrontierExplorer()

    try:
        rclpy.spin(explorer)
    except KeyboardInterrupt:
        pass
    finally:
        explorer.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

