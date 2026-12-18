import csv
import locale
import os
import random as rd
import time

import numpy as np

from Points import Points
from Heuristic_2opt import TwoOpt
from Cell_Heuristic_Variable import Cell_Heuristic_Variable

max_area = 1000
seeds = range(1,101)
sizes = range(5, 13)
two_opt_runs = 4
grid_sizes = [1,3,5,7]
max_cell_points = 8
csv_file = "results_excel.csv"

locale.setlocale(locale.LC_NUMERIC, "")
decimal_sign = locale.localeconv()["decimal_point"]


def run_two_opt(points, n):

    points.random_tour(n)
    points.update_max(n)
    while True:
        count = 0
        improved = False
        while count < n:
            if points.opt(n, count) == True:
                points.update_max(n)
                improved = True
                break
            else:
                count += 1

        if improved == False:
            break


def max_edge_of(tour, distance_matrix, n):

    assert tour[0] == 0 and tour[-1] == 0 and sorted(tour[:-1]) == list(range(n)), "invalid tour"
    return max(distance_matrix[tour[i], tour[i + 1]] for i in range(n))


def excel_number(value):

    if value == "":
        return ""
    return f"{value:.6f}".replace(".", decimal_sign)


def finished_groups():

    done = set()
    if os.path.exists(csv_file):
        with open(csv_file, newline="") as f:
            for row in csv.DictReader(f, delimiter=";"):
                done.add((int(row["n"]), int(row["seed"])))
    return done


done = finished_groups()
new_file = not os.path.exists(csv_file)
start_all = time.time()

with open(csv_file, "a", newline="") as f:
    writer = csv.writer(f, delimiter=";")
    if new_file:
        writer.writerow(["heuristic", "n", "seed", "max_edge", "optimum", "computation_time"])

    for n in sizes:
        for seed_number in seeds:
            seed = n * 1000 + seed_number
            if (n, seed) in done:
                continue

            np.random.seed(seed)
            brute_force = Points(max_area, n)
            start = time.perf_counter()
            brute_force.brute_force(n)
            brute_force_time = time.perf_counter() - start
            distance_matrix = brute_force.distance_matrix
            optimum = max_edge_of(brute_force.best_tours[0], distance_matrix, n)

            np.random.seed(seed)
            two_opt = TwoOpt(max_area, n)
            assert np.array_equal(two_opt.all_points, brute_force.all_points), "different points"
            rd.seed(seed)
            tours = []
            start = time.perf_counter()
            for run in range(two_opt_runs):
                run_two_opt(two_opt, n)
                tours.append(list(two_opt.tour))
            two_opt_time = time.perf_counter() - start
            two_opt_edge = min(max_edge_of(tour, distance_matrix, n) for tour in tours)

            cell_edge = ""
            cell_time = 0.0
            for grid_size in grid_sizes:
                np.random.seed(seed)
                cell = Cell_Heuristic_Variable(max_area, n, max_cell_points)
                assert np.array_equal(cell.all_points, brute_force.all_points), "different points"
                rd.seed(seed)
                try:
                    start = time.perf_counter()
                    cell.solve(grid_size)
                    cell_time += time.perf_counter() - start
                    edge = max_edge_of(list(cell.best_tours[0]), distance_matrix, n)
                    if cell_edge == "" or edge < cell_edge:
                        cell_edge = edge
                except Exception as exc:
                    print(f"cell heuristic failed for n={n}, seed={seed}, grid={grid_size}: "
                          f"{type(exc).__name__}: {exc}")
            if cell_edge == "":
                cell_time = ""

            writer.writerow(["brute_force", n, seed, excel_number(optimum), excel_number(optimum),
                             excel_number(brute_force_time)])
            writer.writerow(["2opt", n, seed, excel_number(two_opt_edge), excel_number(optimum),
                             excel_number(two_opt_time)])
            writer.writerow(["cell", n, seed, excel_number(cell_edge), excel_number(optimum),
                             excel_number(cell_time)])
            f.flush()

            print(f"n={n} seed={seed} | optimum {round(optimum, 2)} | "
                  f"brute force {brute_force_time:.2f} s | "
                  f"2opt {round(two_opt_edge, 2)} ({two_opt_time:.3f} s) | "
                  f"cell {cell_edge if cell_edge == '' else round(cell_edge, 2)}")

print("finished, total time:", round(time.time() - start_all, 1), "seconds")