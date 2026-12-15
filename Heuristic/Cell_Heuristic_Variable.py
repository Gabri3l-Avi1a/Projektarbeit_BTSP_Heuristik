import itertools
import random as rd
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from github_points import Points
from github_2opt import TwoOpt
from brute_force_solver import Brute_Force

class CellOrderTwoOpt(TwoOpt):

    def __init__(self, cell_to_cell_distance):
        self.distance_matrix = cell_to_cell_distance

    def best_order_from_random_starts(self, num_starts):
        num_cells = len(self.distance_matrix)
        best_tour = None
        best_score = (float("inf"), float("inf"))

        for _ in range(num_starts):
            self.random_tour(num_cells)

            while True:
                self.update_max(num_cells)
                if not any(self.opt(num_cells, edge) for edge in range(num_cells)):
                    break

            total_length = sum(
                self.distance_matrix[self.tour[i], self.tour[i + 1]]
                for i in range(num_cells)
            )

            if (self.max_dist, total_length) < best_score:
                best_tour = self.tour[:-1]
                best_score = (self.max_dist, total_length)

        return best_tour


class Cell_Heuristic_Variable(Points, Brute_Force):

    MAX_CELLS_FOR_BRUTE_FORCE = 8
    NUM_RANDOM_STARTS = 20
    MAX_DEPTH = 30

    def __init__(self, max_area, num_points, max_cell_points=8):
        super().__init__(max_area, num_points)
        self.num_points = num_points
        self.max_area = max_area
        self.max_cell_points = max_cell_points

    def cell_split(self, grid_size=1):
        area_width = self.max_area + 1.0
        cell_width = area_width / grid_size
        points = self.all_points

        grid_buckets = {}

        for point_index, (x, y) in enumerate(points):
            grid_position = (int(float(x) * grid_size // area_width), int(float(y) * grid_size // area_width))
            grid_buckets.setdefault(grid_position, []).append(point_index)

        cells = []
        self.cell_bounds = []

        def split_cell(bounds, point_indices, depth):
            if len(point_indices) <= self.max_cell_points or depth >= self.MAX_DEPTH:
                cells.append(point_indices)
                self.cell_bounds.append(bounds)
                return

            x_min, y_min, x_max, y_max = bounds
            x_mid = (x_min + x_max) / 2.0
            y_mid = (y_min + y_max) / 2.0

            quadrants = {}

            for point_index in point_indices:
                x, y = float(points[point_index][0]), float(points[point_index][1])
                quadrants.setdefault((x >= x_mid, y >= y_mid), []).append(point_index)

            for (is_right, is_top), quadrant_points in quadrants.items():
                child_bounds = ( x_mid if is_right else x_min, y_mid if is_top else y_min, x_max if is_right else x_mid, y_max if is_top else y_mid,)
                split_cell(child_bounds, quadrant_points, depth + 1)

        for (grid_x, grid_y), point_indices in grid_buckets.items():
            split_cell((grid_x * cell_width, grid_y * cell_width,(grid_x + 1) * cell_width, (grid_y + 1) * cell_width), point_indices, 0)

        return cells

    def find_cell_order(self, cell_to_cell_distance):
        num_cells = len(cell_to_cell_distance)

        if num_cells > self.MAX_CELLS_FOR_BRUTE_FORCE:
            return CellOrderTwoOpt(cell_to_cell_distance).best_order_from_random_starts(
                self.NUM_RANDOM_STARTS
            )

        best_order = None
        best_score = (float("inf"), float("inf"))

        for remaining_cells in itertools.permutations(range(1, num_cells)):
            if remaining_cells[0] > remaining_cells[-1]:
                continue

            cycle = (0,) + remaining_cells + (0,)
            edge_lengths = [cell_to_cell_distance[cycle[i], cycle[i + 1]] for i in range(num_cells)]

            if (max(edge_lengths), sum(edge_lengths)) < best_score:
                best_order = list(cycle[:-1])
                best_score = (max(edge_lengths), sum(edge_lengths))

        return best_order

    def fix_shared_entry_exit(self, cells, entry_points, exit_points):
        distances = self.distance_matrix
        num_cells = len(cells)

        conflicting_cells = [
            i for i in range(num_cells)
            if entry_points[i] == exit_points[i] and len(cells[i]) > 1
        ]

        for _ in range(5):
            for i in conflicting_cells:
                previous_exit_point = exit_points[(i - 1) % num_cells]
                next_entry_point = entry_points[(i + 1) % num_cells]
                best_points = None
                best_score = (float("inf"), float("inf"))

                for entry_point, exit_point in itertools.permutations(cells[i], 2):
                    incoming_edge = distances[previous_exit_point, entry_point]
                    outgoing_edge = distances[exit_point, next_entry_point]
                    score = (max(incoming_edge, outgoing_edge), incoming_edge + outgoing_edge)

                    if score < best_score:
                        best_points = (entry_point, exit_point)
                        best_score = score

                entry_points[i], exit_points[i] = best_points

    def connect_cells(self, cells):
        num_cells = len(cells)
        cell_to_cell_distance = np.zeros((num_cells, num_cells))
        closest_points_between = {}

        for i in range(num_cells):
            for j in range(i + 1, num_cells):
                distances_between_cells = self.distance_matrix[np.ix_(cells[i], cells[j])]
                row, col = np.unravel_index(np.argmin(distances_between_cells), distances_between_cells.shape)
                point_in_i, point_in_j = cells[i][row], cells[j][col]

                cell_to_cell_distance[i, j] = distances_between_cells[row, col]
                cell_to_cell_distance[j, i] = distances_between_cells[row, col]
                closest_points_between[i, j] = (point_in_i, point_in_j)
                closest_points_between[j, i] = (point_in_j, point_in_i)

        cell_order = self.find_cell_order(cell_to_cell_distance)

        entry_points = [None] * num_cells
        exit_points = [None] * num_cells

        for k in range(num_cells):
            next_k = (k + 1) % num_cells
            exit_points[k], entry_points[next_k] = closest_points_between[cell_order[k], cell_order[next_k]]

        ordered_cells = [cells[i] for i in cell_order]
        self.fix_shared_entry_exit(ordered_cells, entry_points, exit_points)

        return ordered_cells, entry_points, exit_points

    def solve_inside_cell(self, cell, entry_point, exit_point):
        distances = self.distance_matrix

        if len(cell) == 1:
            return [entry_point]

        points_between = [p for p in cell if p != entry_point and p != exit_point]
        best_path = None
        best_score = (float("inf"), float("inf"))

        for visiting_order in itertools.permutations(points_between):
            path = [entry_point, *visiting_order, exit_point]
            edge_lengths = [distances[path[k], path[k + 1]] for k in range(len(path) - 1)]

            if (max(edge_lengths), sum(edge_lengths)) < best_score:
                best_path = path
                best_score = (max(edge_lengths), sum(edge_lengths))

        return best_path

    def solve(self, grid_size=1):
        cells = self.cell_split(grid_size)

        if len(cells) == 1:
            self.brute_force(self.num_points)
            self.cells = cells
            self.between_cells_dist = 0.0
            return

        ordered_cells, entry_points, exit_points = self.connect_cells(cells)
        num_cells = len(ordered_cells)
        distances = self.distance_matrix

        self.cells = ordered_cells
        self.between_cells_dist = float(sum(distances[exit_points[i], entry_points[(i + 1) % num_cells]] for i in range(num_cells)))

        tour = []
        for cell, entry_point, exit_point in zip(ordered_cells, entry_points, exit_points):
            tour += self.solve_inside_cell(cell, entry_point, exit_point)


        start_index = tour.index(0)
        tour = tour[start_index:] + tour[:start_index] + [0]

        self.best_tours = [tuple(tour)]
        self.opt_max_dist = max(distances[tour[i], tour[i + 1]] for i in range(self.num_points))

    def plot(self, grid_size=None, ax=None):
        if ax is None:
            ax = plt.gca()

        for x_min, y_min, x_max, y_max in self.cell_bounds:
            ax.add_patch(Rectangle(
                (x_min, y_min), x_max - x_min, y_max - y_min,
                fill=False, ec="gray", ls="--", lw=0.8,
            ))

        for x, y in self.all_points:
            ax.plot(x, y, "bo")

        tour = self.best_tours[0]
        distances = self.distance_matrix

        cell_of_point = {}
        for cell_number, cell in enumerate(self.cells):
            for point in cell:
                cell_of_point[point] = cell_number

        for i in range(self.num_points):
            point_a, point_b = tour[i], tour[i + 1]
            color = "k" if cell_of_point[point_a] == cell_of_point[point_b] else "g"

            ax.plot(
                [self.all_points[point_a][0], self.all_points[point_b][0]],
                [self.all_points[point_a][1], self.all_points[point_b][1]],
                color + "-",
            )

        longest_edge = max(range(self.num_points), key=lambda i: distances[tour[i], tour[i + 1]])
        ax.plot(
            [self.all_points[tour[longest_edge]][0], self.all_points[tour[longest_edge + 1]][0]],
            [self.all_points[tour[longest_edge]][1], self.all_points[tour[longest_edge + 1]][1]],
            "r-",
        )


if __name__ == "__main__":

    max_area, seed, num_points, grid_size = 1000, 42, 50, 1
    max_cell_points = 8

    np.random.seed(seed)
    rd.seed(seed)

    points = Cell_Heuristic_Variable(max_area, num_points, max_cell_points)

    start_time = time.time()
    points.solve(grid_size)

    print("heuristic tour:", points.best_tours[0])
    print("heuristic max distance:", points.opt_max_dist)
    print("computation time:", round(time.time() - start_time, 3), "seconds")

    if num_points < 15:
        heuristic_max = points.opt_max_dist
        points.brute_force(num_points)
        print("exact max distance:", points.opt_max_dist)
        print("heuristic / exact:", round(heuristic_max / points.opt_max_dist, 3))

        points.solve(grid_size)

    points.plot(grid_size)
    plt.show()
