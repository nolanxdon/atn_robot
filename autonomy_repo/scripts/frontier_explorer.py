#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.subscription import Subscription
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from asl_tb3_msgs.msg import TurtleBotState
from asl_tb3_lib.grids import StochOccupancyGrid2D
import numpy as np
import random
from std_msgs.msg import Bool
from scipy.signal import convolve2d


class AutonomousExplorer(Node):
    def __init__(self):
        super().__init__('autonomous_explorer')

        # Initialize publishers and subscribers
        self.goal_pub = self.create_publisher(TurtleBotState, '/cmd_nav', 10)
        self.map_sub = self.create_subscription(OccupancyGrid, '/map', self.map_callback, 10)
        self.state_sub = self.create_subscription(TurtleBotState, '/state', self.state_callback, 10)
        self.nav_success_sub = self.create_subscription(Bool, '/nav_success', self.nav_success_callback, 10)

        self.current_state = None
        self.occupancy_grid = None
        self.exploring = False
        self.done = False
        self.frontier_states = []

        self.fails = 0

    def map_callback(self, msg: OccupancyGrid):
        """Callback function for map updates"""
        self.occupancy_grid = StochOccupancyGrid2D(
            resolution=msg.info.resolution,
            size_xy=np.array([msg.info.width, msg.info.height]),
            origin_xy=np.array([msg.info.origin.position.x, msg.info.origin.position.y]),
            window_size=9,
            probs=msg.data,
        )

        if not self.exploring and not self.done:
            self.update_frontier()

    def state_callback(self, msg: TurtleBotState):
        """Callback function for robot's state updates"""
        self.current_state = np.array([msg.x, msg.y, msg.theta])

        if not self.exploring and not self.done:
            self.update_frontier()

    def nav_success_callback(self, msg: Bool):
        """Callback function for navigation success"""
        if self.done: return

        if msg.data:  # If navigation was successful, start exploring again
            self.update_frontier()
            self.fails = 0

        else:
            self.get_logger().error("Navigation Failed, picking a random state!")
            self.fails += 1
            self.get_logger().info(f"({self.fails} fails)")

            self.update_frontier(rand=True)

            if self.fails > 20:
                self.get_logger().info("Failed too many times, we are done!")
                self.done = True

    def update_frontier(self, rand=False):
        """Find new frontiers and send navigation goals"""
        if self.occupancy_grid is not None and self.current_state is not None:
            self.exploring = True

            frontier_states = explore(self.occupancy_grid)
            if frontier_states.size > 0:

                if rand:
                    closest_frontier = frontier_states[random.randint(0, frontier_states.shape[0] - 1)]
                else:
                    # Find the closest frontier to the current robot position
                    distances = np.linalg.norm(frontier_states - self.current_state[:2], axis=1)
                    closest_frontier = frontier_states[np.argmin(distances)]

                # Create a new goal pose
                goal_state = TurtleBotState()
                goal_state.x = closest_frontier[0]
                goal_state.y = closest_frontier[1]
                goal_state.theta = 0.0

                # Publish the goal pose
                self.goal_pub.publish(goal_state)
                self.get_logger().info(f"Sent new goal: {goal_state.x}, {goal_state.y}")
            else:
                self.get_logger().info("No new states, we are done!")
                self.done = True


def explore(occupancy: StochOccupancyGrid2D):
    """Returns potential states to explore using frontier exploration"""
    window_size = occupancy.window_size
    half_window = window_size // 2

    # Convolutions for counting conditions in the window
    known_mask = (occupancy.probs != -1).astype(float)
    occupied_mask = (occupancy.probs >= 0.5).astype(float)
    unoccupied_mask = (occupancy.probs >= 0) & (occupancy.probs < 0.5)

    unknown_count = convolve2d(1 - known_mask, np.ones((window_size, window_size)), mode='same')
    occupied_count = convolve2d(occupied_mask, np.ones((window_size, window_size)), mode='same')
    unoccupied_count = convolve2d(unoccupied_mask, np.ones((window_size, window_size)), mode='same')
    total_count = window_size * window_size

    valid_frontier = (unknown_count >= 0.2 * total_count) & (occupied_count == 0) & (
                unoccupied_count >= 0.3 * total_count)

    frontier_y, frontier_x = np.where(valid_frontier)
    frontier = np.column_stack([frontier_x, frontier_y])
    frontier_states = occupancy.grid2state(frontier)

    return frontier_states


def main():
    rclpy.init()
    explorer = AutonomousExplorer()
    rclpy.spin(explorer)
    rclpy.shutdown()


if __name__ == "__main__":
    main()

