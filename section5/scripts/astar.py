import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from utils import plot_line_segments

class AStar(object):
    """Represents a motion planning problem to be solved using A*"""

    def __init__(self, statespace_lo, statespace_hi, x_init, x_goal, occupancy, resolution=1):
        self.statespace_lo = statespace_lo         # state space lower bound (e.g., [-5, -5])
        self.statespace_hi = statespace_hi         # state space upper bound (e.g., [5, 5])
        self.occupancy = occupancy                 # occupancy grid (a DetOccupancyGrid2D object)
        self.resolution = resolution               # resolution of the discretization of state space (cell/m)
        self.x_offset = x_init
        self.x_init = self.snap_to_grid(x_init)    # initial state
        self.x_goal = self.snap_to_grid(x_goal)    # goal state

        self.closed_set = set()    # the set containing the states that have been visited
        self.open_set = set()      # the set containing the states that are condidate for future expension

        self.est_cost_through = {}  # dictionary of the estimated cost from start to goal passing through state (often called f score)
        self.cost_to_arrive = {}    # dictionary of the cost-to-arrive at state from start (often called g score)
        self.came_from = {}         # dictionary keeping track of each state's parent to reconstruct the path

        self.open_set.add(self.x_init)
        self.cost_to_arrive[self.x_init] = 0
        self.est_cost_through[self.x_init] = self.distance(self.x_init,self.x_goal)

        self.path = None        # the final path as a list of states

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
        inside = all(lo <= value <= hi for value, lo, hi in
                     zip(x, self.statespace_lo, self.statespace_hi))
        return inside and self.occupancy.is_free(np.array(x))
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
        return float(np.linalg.norm(np.array(x1) - np.array(x2)))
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
    def is_recovery_free(self, x):
        """
        Check physical footprint clearance during recovery.
        Uses a circular footprint instead of the normal
        square occupancy window.
        """
        radius = 0.15
        resolution = self.occupancy.resolution
        origin = np.asarray(self.occupancy.origin_xy)
        probs = self.occupancy.probs
        position = np.asarray(x, dtype=float)

        # Account for the full area of each map cell.
        clearance = radius + resolution / np.sqrt(2)

        lower = np.floor(
            (position - clearance - origin) / resolution
        ).astype(int)

        upper = np.ceil(
            (position + clearance - origin) / resolution
        ).astype(int)

        height, width = probs.shape

        if (
            lower[0] < 0 or lower[1] < 0
            or upper[0] >= width
            or upper[1] >= height
        ):
            return False

        for iy in range(lower[1], upper[1] + 1):
            for ix in range(lower[0], upper[0] + 1):

                cell = origin + resolution * (
                    np.array([ix, iy]) + 0.5
                )

                if np.linalg.norm(cell - position) <= clearance:
                    if probs[iy, ix] != 0:
                        return False

        return True

    def find_recovery_path(self):
        """
        Find a short, footprint-checked path from the
        current position to normally traversable space.
        """
        start = np.asarray(self.x_init)

        if not self.is_recovery_free(start):
            return None

        for distance in np.arange(0.05, 0.51, 0.05):

            candidates = []

            for angle in np.linspace(
                0, 2 * np.pi, 32, endpoint=False
            ):
                target = start + distance * np.array([
                    np.cos(angle),
                    np.sin(angle)
                ])

                if not self.is_free(target):
                    continue

                samples = np.linspace(
                    start,
                    target,
                    max(4, int(np.ceil(distance / 0.01)) + 1)
                )

                if all(
                    self.is_recovery_free(p)
                    for p in samples
                ):
                    candidates.append(samples)

            if candidates:
                return candidates[0]

        return None
    def get_neighbors(self, x):
        neighbors = []

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue

                neighbor = self.snap_to_grid((
                    x[0] + dx * self.resolution,
                    x[1] + dy * self.resolution
                ))

                if not self.is_free(neighbor):
                    continue

                # Prevent diagonal corner cutting
                if dx != 0 and dy != 0:
                    side_x = self.snap_to_grid((
                        x[0] + dx * self.resolution,
                        x[1]
                    ))

                    side_y = self.snap_to_grid((
                        x[0],
                        x[1] + dy * self.resolution
                    ))

                    if not self.is_free(side_x):
                        continue

                    if not self.is_free(side_y):
                        continue

                # Check intermediate points along the edge
                samples = np.linspace(
                    np.array(x),
                    np.array(neighbor),
                    10
                )

                if not all(self.is_free(p) for p in samples):
                    continue

                neighbors.append(neighbor)

        return neighbors

    def find_best_est_cost_through(self):
        """
        Gets the state in open_set that has the lowest est_cost_through
        Output: A tuple, the state found in open_set that has the lowest est_cost_through
        """
        return min(self.open_set, key=lambda x: (self.est_cost_through[x], x))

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

    def plot_path(self, fig_num=0, show_init_label=True):
        """Plots the path found in self.path and the obstacles"""
        if not self.path:
            return

        self.occupancy.plot(fig_num)

        solution_path = np.asarray(self.path)
        plt.plot(solution_path[:,0],solution_path[:,1], color="green", linewidth=2, label="A* solution path", zorder=10)
        plt.scatter([self.x_init[0], self.x_goal[0]], [self.x_init[1], self.x_goal[1]], color="green", s=30, zorder=10)
        if show_init_label:
            plt.annotate(r"$x_{init}$", np.array(self.x_init) + np.array([.2, .2]), fontsize=16)
        plt.annotate(r"$x_{goal}$", np.array(self.x_goal) + np.array([.2, .2]), fontsize=16)
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.03), fancybox=True, ncol=3)

        plt.axis([0, self.occupancy.width, 0, self.occupancy.height])

    def plot_tree(self, point_size=15):
        plot_line_segments([(x, self.came_from[x]) for x in self.open_set if x != self.x_init], linewidth=1, color="blue", alpha=0.2)
        plot_line_segments([(x, self.came_from[x]) for x in self.closed_set if x != self.x_init], linewidth=1, color="blue", alpha=0.2)
        px = [x[0] for x in self.open_set | self.closed_set if x != self.x_init and x != self.x_goal]
        py = [x[1] for x in self.open_set | self.closed_set if x != self.x_init and x != self.x_goal]
        plt.scatter(px, py, color="blue", s=point_size, zorder=10, alpha=0.2)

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
        if not self.is_free(self.x_init):
            inside_bounds = all(
                lo <= value <= hi
                for value, lo, hi in zip(
                    self.x_init,
                    self.statespace_lo,
                    self.statespace_hi
                )
            )

            occupancy_free = self.occupancy.is_free(
                np.array(self.x_init)
            )

            print(
                f"A* start rejected: {self.x_init}, "
                f"inside_bounds={inside_bounds}, "
                f"occupancy_free={occupancy_free}",
                flush=True
            )

            return False

        if not self.is_free(self.x_goal):
            print(f"DEBUG A*: Goal position rejected: {self.x_goal}", flush=True)
            return False
        while self.open_set:
            current = self.find_best_est_cost_through()
            if current == self.x_goal:
                self.path = self.reconstruct_path()
                return True
            self.open_set.remove(current)
            self.closed_set.add(current)
            for neighbor in self.get_neighbors(current):
                if neighbor in self.closed_set:
                    continue
                cost = self.cost_to_arrive[current] + self.distance(current, neighbor)
                if cost >= self.cost_to_arrive.get(neighbor, float("inf")):
                    continue
                self.came_from[neighbor] = current
                self.cost_to_arrive[neighbor] = cost
                self.est_cost_through[neighbor] = cost + self.distance(neighbor, self.x_goal)
                self.open_set.add(neighbor)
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

    def plot(self, fig_num=0):
        """Plots the space and its obstacles"""
        fig = plt.figure(fig_num)
        ax = fig.add_subplot(111, aspect='equal')
        for obs in self.obstacles:
            ax.add_patch(
            patches.Rectangle(
            obs[0],
            obs[1][0]-obs[0][0],
            obs[1][1]-obs[0][1],))
        ax.set(xlim=(0,self.width), ylim=(0,self.height))
