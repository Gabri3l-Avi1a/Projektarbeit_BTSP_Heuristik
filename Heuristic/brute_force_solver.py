
import random as rd
import numpy as np
import matplotlib.pyplot as plt
import math
import time
from itertools import permutations, combinations


class Brute_Force:

    def __init__(self, max_area, n):
        self.all_points = np.random.randint(0, max_area + 1, size=(n, 2), dtype=int)
        self.create_distance_matrix(n)

    def create_distance_matrix(self, n):
        self.distance_matrix = np.zeros((n, n), dtype=float)

        for x in range(n):
            for y in range(n):
                dx = self.all_points[x, 0] - self.all_points[y, 0]
                dy = self.all_points[x, 1] - self.all_points[y, 1]
                self.distance_matrix[x, y] = round((dx**2 + dy**2)**(1/2))

    def brute_force(self, n, distance_matrix=None):

        D = self.distance_matrix if distance_matrix is None else distance_matrix

        self.best_tours = []
        self.opt_max_dist = float("inf")

        for perm in permutations(range(1, n)):

            max_dist = 0

            if perm[0] > perm[-1]:
                continue

            perm = (0,) + perm + (0,)

            for i in range(n):

                current_dist = D[perm[i], perm[i + 1]]

                if current_dist > self.opt_max_dist:
                    break

                if current_dist > max_dist:
                    max_dist = current_dist

            else:

                if max_dist < self.opt_max_dist:
                    self.opt_max_dist = max_dist
                    self.best_tours = [perm]

                else:
                    self.best_tours.append(perm)


def plot(points, n):

    for point in points.all_points:
        plt.plot(point[0], point[1], "bo")

    tour = points.best_tours[0]

    for i in range(n):
        if points.distance_matrix[tour[i], tour[i + 1]] == points.opt_max_dist:
            max_edge_point_1 = points.all_points[tour[i]]
            max_edge_point_2 = points.all_points[tour[i + 1]]
            break

    def connectpoints(p1, p2, c):
        x1, x2 = p1[0], p2[0]
        y1, y2 = p1[1], p2[1]
        plt.plot([x1, x2], [y1, y2], f"{c}-")

    for i in range(n):
        connectpoints(
            points.all_points[tour[i]],
            points.all_points[tour[i + 1]],
            "k"
        )

    connectpoints(max_edge_point_1, max_edge_point_2, "r")
    plt.show()


if __name__ == "__main__":

    max_area = 1000
    seed = 43
    N = 11

    np.random.seed(seed)

    points = Brute_Force(max_area, N)

    print("coordinates of points:", points.all_points)
    print("distance matrix:", points.distance_matrix)

    start = time.time()
    points.brute_force(N)
    elapsed = round(time.time() - start, 2)

    print("best tour:", points.best_tours)
    print("max distance:", points.opt_max_dist)
    print("amount of optimal tours:", len(points.best_tours))
    print("computation time:", elapsed, "seconds")

    plot(points, N)
