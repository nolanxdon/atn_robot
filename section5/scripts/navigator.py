#!/usr/bin/env python3

import math
import numpy as np
import scipy
import scipy.interpolate
import rclpy
import typing as T
import time

from asl_tb3_lib.navigation import BaseNavigator, TrajectoryPlan
from asl_tb3_lib.grids import StochOccupancyGrid2D
from asl_tb3_lib.math_utils import wrap_angle
from asl_tb3_msgs.msg import TurtleBotControl, TurtleBotState
from std_msgs.msg import Bool

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
import cv2

# import torch
# from torchvision import transforms
# from torchvision.models.detection import ssdlite320_mobilenet_v3_large

V_PREV_THRES = 0.0001

COCO_LABELS = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

ANIMALS = ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe']


class AStar(object):
    """Represents a motion planning problem to be solved using A*"""

    def __init__(self, statespace_lo, statespace_hi, x_init, x_goal, occupancy, resolution=1):
        self.statespace_lo = statespace_lo  # state space lower bound (e.g., [-5, -5])
        self.statespace_hi = statespace_hi  # state space upper bound (e.g., [5, 5])
        self.occupancy = occupancy  # occupancy grid (a DetOccupancyGrid2D object)
        self.resolution = resolution  # resolution of the discretization of state space (cell/m)
        self.x_offset = x_init
        self.x_init = self.snap_to_grid(x_init)  # initial state
        self.x_goal = self.snap_to_grid(x_goal)  # goal state

        self.closed_set = set()  # the set containing the states that have been visited
        self.open_set = set()  # the set containing the states that are condidate for future expension

        self.est_cost_through = {}  # dictionary of the estimated cost from start to goal passing through state (often called f score)
        self.cost_to_arrive = {}  # dictionary of the cost-to-arrive at state from start (often called g score)
        self.came_from = {}  # dictionary keeping track of each state's parent to reconstruct the path

        self.open_set.add(self.x_init)
        self.cost_to_arrive[self.x_init] = 0
        self.est_cost_through[self.x_init] = self.distance(self.x_init, self.x_goal)

        self.path = None  # the final path as a list of states

    def is_free(self, x):
        """
        Checks if a give state x is free, meaning it is inside the bounds of the map and
        is not inside any obstacle.
        Inputs:
            x: state tuple
        Output:
            Boolean True/False
        Hint: self.occupancy is a DetOccupancyGrid2D object, take a look at its methods for what might be
              useful here
        """
        ########## Code starts here ##########
        if x[0] < self.statespace_lo[0]: return False
        if x[1] < self.statespace_lo[1]: return False
        if x[0] > self.statespace_hi[0]: return False
        if x[1] > self.statespace_hi[1]: return False

        return self.occupancy.is_free(np.array(list(x)))
        ########## Code ends here ##########

    def distance(self, x1, x2):
        """
        Computes the Euclidean distance between two states.
        Inputs:
            x1: First state tuple
            x2: Second state tuple
        Output:
            Float Euclidean distance

        HINT: This should take one line. Tuples can be converted to numpy arrays using np.array().
        """
        ########## Code starts here ##########
        return np.linalg.norm(np.array(x1) - np.array(x2))
        ########## Code ends here ##########

    def snap_to_grid(self, x):
        """ Returns the closest point on a discrete state grid
        Input:
            x: tuple state
        Output:
            A tuple that represents the closest point to x on the discrete state grid
        """
        return (
            self.resolution * round((x[0] - self.x_offset[0]) / self.resolution) + self.x_offset[0],
            self.resolution * round((x[1] - self.x_offset[1]) / self.resolution) + self.x_offset[1],
        )

    def get_neighbors(self, x):
        """
        Gets the FREE neighbor states of a given state x. Assumes a motion model
        where we can move up, down, left, right, or along the diagonals by an
        amount equal to self.resolution.
        Input:
            x: tuple state
        Ouput:
            List of neighbors that are free, as a list of TUPLES

        HINTS: Use self.is_free to check whether a given state is indeed free.
               Use self.snap_to_grid (see above) to ensure that the neighbors
               you compute are actually on the discrete grid, i.e., if you were
               to compute neighbors by adding/subtracting self.resolution from x,
               numerical errors could creep in over the course of many additions
               and cause grid point equality checks to fail. To remedy this, you
               should make sure that every neighbor is snapped to the grid as it
               is computed.
        """
        neighbors = []
        ########## Code starts here ##########
        dims = [-self.resolution, 0, self.resolution]
        for dy in dims:
            for dx in dims:
                potential_neighbor = self.snap_to_grid((x[0] + dx, x[1] + dy))
                if self.is_free(potential_neighbor):
                    neighbors.append(potential_neighbor)

        ########## Code ends here ##########
        return neighbors

    def find_best_est_cost_through(self):
        """
        Gets the state in open_set that has the lowest est_cost_through
        Output: A tuple, the state found in open_set that has the lowest est_cost_through
        """
        return min(self.open_set, key=lambda x: self.est_cost_through[x])

    def reconstruct_path(self):
        """
        Use the came_from map to reconstruct a path from the initial location to
        the goal location
        Output:
            A list of tuples, which is a list of the states that go from start to goal
        """
        path = [self.x_goal]
        current = path[-1]
        while current != self.x_init:
            path.append(self.came_from[current])
            current = path[-1]
        return list(reversed(path))

    def solve(self):
        """
        Solves the planning problem using the A* search algorithm. It places
        the solution as a list of tuples (each representing a state) that go
        from self.x_init to self.x_goal inside the variable self.path
        Input:
            None
        Output:
            Boolean, True if a solution from x_init to x_goal was found

        HINTS:  We're representing the open and closed sets using python's built-in
                set() class. This allows easily adding and removing items using
                .add(item) and .remove(item) respectively, as well as checking for
                set membership efficiently using the syntax "if item in set".
        """
        ########## Code starts here ##########
        self.open_set = set()
        self.open_set.add(self.x_init)
        self.closed_set = set()
        self.cost_to_arrive = {self.x_init: 0}
        self.est_cost_through = {self.x_init: self.distance(self.x_init, self.x_goal)}

        while len(self.open_set) > 0:
            x_curr = self.find_best_est_cost_through()
            if x_curr == self.x_goal:
                self.path = self.reconstruct_path()
                return True
            self.open_set.remove(x_curr)
            self.closed_set.add(x_curr)

            for x_neigh in self.get_neighbors(x_curr):
                if x_neigh in self.closed_set:
                    continue
                tentative_cost = self.cost_to_arrive[x_curr] + self.distance(x_curr, x_neigh)
                if x_neigh not in self.open_set:
                    self.open_set.add(x_neigh)
                elif tentative_cost > self.cost_to_arrive[x_neigh]:
                    continue
                self.came_from[x_neigh] = x_curr
                self.cost_to_arrive[x_neigh] = tentative_cost
                self.est_cost_through[x_neigh] = tentative_cost + self.distance(x_neigh, self.x_goal)
        return False
        ########## Code ends here ##########


class DetOccupancyGrid2D(object):
    """
    A 2D state space grid with a set of rectangular obstacles. The grid is
    fully deterministic
    """

    def __init__(self, width, height, obstacles):
        self.width = width
        self.height = height
        self.obstacles = obstacles

    def is_free(self, x):
        """Verifies that point is not inside any obstacles by some margin"""
        for obs in self.obstacles:
            if x[0] >= obs[0][0] - self.width * .01 and \
                    x[0] <= obs[1][0] + self.width * .01 and \
                    x[1] >= obs[0][1] - self.height * .01 and \
                    x[1] <= obs[1][1] + self.height * .01:
                return False
        return True


class AStarNavigator(BaseNavigator):
    def __init__(self):
        super().__init__()
        self.kp = 2.0

        self.kpx = 2
        self.kpy = 2
        self.kdx = 2
        self.kdy = 2

        self.t_prev = 0.
        self.V_prev = 0.
        self.om_prev = 0.

        self.v_desired = 0.15

        self.declare_parameter("active", True)
        self.declare_parameter("slow", False)
        self.timer = None
        self.ss_timer = None
        self.stop_sub = self.create_subscription(Bool, "/detector_bool", self.stop_sign_callback, 10)

        # load the model from torch hub
        # self.model = ssdlite320_mobilenet_v3_large(pretrained=True)

        # Check CUDA
        # self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Set the model to eval mode and move to cuda
        # self.model = self.model.to(self.device)
        # self.model.eval()

        # Setup image preprocessing
        # self.preprocess = transforms.Compose([transforms.ToTensor()])

        # CvBridge
        # self.bridge = CvBridge()

        # Image subscriber
        # self.image_sub = self.create_subscription(
        #     Image, "/image", self.image_callback, 10
        # )

        self.threshold = 0.5

    @property
    def active(self) -> bool:
        return self.get_parameter("active").value

    @property
    def slow(self) -> bool:
        return self.get_parameter("slow").value

    def timer_callback(self):
        self.timer.cancel()
        self.timer.destroy()
        self.timer = None
        self.set_parameters([rclpy.Parameter("active", value=True)])

    def stop_sign_callback(self, msg: Bool):
        if not self.ss_timer:
            self.set_parameters([rclpy.Parameter("active", value=not msg.data)])
            if not self.active:
                self.ss_timer = self.create_timer(8.0, self.ss_timer_callback)

    def ss_timer_callback(self):
        self.ss_timer.cancel()
        self.ss_timer.destroy()
        self.ss_timer = None

    def reset(self):
        self.t_prev = 0.
        self.V_prev = 0.
        self.om_prev = 0.

    def compute_heading_control(self,
                                state: TurtleBotState,
                                goal: TurtleBotState
                                ) -> TurtleBotControl:
        if not self.active:
            # Sleep for 5 sec
            if not self.timer:
                self.timer = self.create_timer(5.0, self.timer_callback)

            msg = TurtleBotControl()
            msg.v = 0.0
            msg.omega = 0.0

            return msg

        err = wrap_angle(goal.theta - state.theta)
        msg = TurtleBotControl()
        msg.omega = self.kp * err
        return msg

    def compute_trajectory_tracking_control(self,
                                            state: TurtleBotState,
                                            plan: TrajectoryPlan,
                                            t: float
                                            ) -> TurtleBotControl:

        if not self.active:
            # Sleep for 5 sec
            if not self.timer:
                self.timer = self.create_timer(5.0, self.timer_callback)

            msg = TurtleBotControl()
            msg.v = 0.0
            msg.omega = 0.0

            return msg

        dt = t - self.t_prev
        x_d = scipy.interpolate.splev(t, plan.path_x_spline, der=0)
        xd_d = scipy.interpolate.splev(t, plan.path_x_spline, der=1)
        xdd_d = scipy.interpolate.splev(t, plan.path_x_spline, der=2)
        y_d = scipy.interpolate.splev(t, plan.path_y_spline, der=0)
        yd_d = scipy.interpolate.splev(t, plan.path_y_spline, der=1)
        ydd_d = scipy.interpolate.splev(t, plan.path_y_spline, der=2)

        x, y, th = state.x, state.y, state.theta

        ### your code
        self.V_prev = max(self.V_prev, V_PREV_THRES)
        u_1 = xdd_d + self.kpx * (x_d - x) + self.kdx * (xd_d - (self.V_prev * math.cos(th)))
        u_2 = ydd_d + self.kpy * (y_d - y) + self.kdy * (yd_d - (self.V_prev * math.sin(th)))

        V = self.V_prev + dt * (u_1 * math.cos(th) + u_2 * math.sin(th))
        om = (u_2 / self.V_prev) * math.cos(th) - (u_1 / self.V_prev) * math.sin(th)
        ### end code

        # save the commands that were applied and the time
        self.t_prev = t
        self.V_prev = V
        self.om_prev = om

        ctrl = TurtleBotControl()
        ctrl.v = V if not self.slow else V / 2
        ctrl.omega = om if not self.slow else om / 2
        return ctrl

    def compute_trajectory_plan(self,
                                state: TurtleBotState,
                                goal: TurtleBotState,
                                occupancy: StochOccupancyGrid2D,
                                resolution: float,
                                horizon: float,
                                ) -> T.Optional[TrajectoryPlan]:
        problem = AStar(statespace_lo=(state.x - horizon, state.y - horizon),
                        statespace_hi=(state.x + horizon, state.y + horizon),
                        x_init=(state.x, state.y),
                        x_goal=(goal.x, goal.y),
                        occupancy=occupancy,
                        resolution=resolution)

        self.reset()
        if not problem.solve():
            return None
        if len(problem.path) < 4: return None

        # Ensure path is a numpy array
        path = np.asarray(problem.path)

        # Compute and set the following variables:
        #   1. ts:
        #      Compute an array of time stamps for each planned waypoint assuming some constant
        #      velocity between waypoints.
        #
        #   2. path_x_spline, path_y_spline:
        #      Fit cubic splines to the x and y coordinates of the path separately
        #      with respect to the computed time stamp array.
        #      Hint: Use scipy.interpolate.splrep

        ##### YOUR CODE STARTS HERE #####
        ts = np.zeros(len(path))
        for i in range(len(path)):
            x_current = tuple(path[i])
            dist = problem.cost_to_arrive[x_current]
            ts[i] = dist / self.v_desired
        path_x_spline = scipy.interpolate.splrep(ts, path[:, 0], s=0.05)
        path_y_spline = scipy.interpolate.splrep(ts, path[:, 1], s=0.05)
        ###### YOUR CODE END HERE ######

        return TrajectoryPlan(
            path=path,
            path_x_spline=path_x_spline,
            path_y_spline=path_y_spline,
            duration=ts[-1],
        )

    # def image_callback(self, img_msg):
    #     img_cv = self.bridge.imgmsg_to_cv2(img_msg, "rgb8")

    #     # Run detection model on image
    #     img_cpu = self.preprocess(img_cv)
    #     img_cuda = img_cpu.unsqueeze(0).to(self.device)

    #     with torch.no_grad():
    #         output = self.model(img_cuda)[0]

    #     # filter with threshold
    #     valid_mask = output["scores"] > self.threshold
    #     classes = output["labels"][valid_mask].cpu().numpy()

    #     viz_texts = []
    #     for i in range(classes.shape[0]):
    #         viz_texts.append(COCO_LABELS[classes[i]])

    #     if any(animal in viz_texts for animal in ANIMALS):
    #         self.set_parameters([rclpy.Parameter("slow", value=True)])
    #     else:
    #         self.set_parameters([rclpy.Parameter("slow", value=False)])


if __name__ == "__main__":
    rclpy.init()
    navigator = AStarNavigator()
    rclpy.spin(navigator)
    rclpy.shutdown()

