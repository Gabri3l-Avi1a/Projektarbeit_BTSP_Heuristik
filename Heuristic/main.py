import random
import threading
import time
import tkinter as tk
from tkinter import ttk
import contextlib
import csv
import io
import os
import queue
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from Cell_Heuristic_Variable import Cell_Heuristic_Variable
from Cell_Heuristic_Hard_Cells import Cell_Heuristic_Hard_Cells
from Heuristic_2opt import TwoOpt
from brute_force_solver import Brute_Force
from run_2opt_for_visualizer import solve_two_opt, draw_tour

MAX_AREA = 1000
SEED = 42
MAX_CELL_POINTS = 10
HEURISTICS = ["Variable cell heuristic", "Hard cell heuristic", "2-opt", "Brute force"]
CELL_HEURISTICS = ["Variable cell heuristic", "Hard cell heuristic"]
ANIMATIONS = ["off", "on"]

MAX_BRUTE_FORCE_POINTS = 15
ANIMATION_DELAY = 300

CSV_FILES = {
    "Variable cell heuristic": "results_variable_cell.csv",
    "Hard cell heuristic": "results_hard_cell.csv",
    "2-opt": "results_2opt.csv",
    "Brute force": "results_brute_force.csv",
}

FIELDNAMES_CELL_HEURISTICS = ["points","grid_size","seed","max_dist","time_s","max_dist_is_inter_cell",]
FIELDNAMES_2OPT=["points", "seed", "run", "max_dist","time_s"]
FIELDNAMES_BRUTE_FORCE=["points", "seed", "max_dist", "optimal_tours", "time_s"]

BATCH_POINTS = {
    "Variable cell heuristic": [1000, 1200, 1500],
    "Hard cell heuristic": [1000, 1200, 1500],
    "2-opt": [100, 500, 1000],
    "Brute force": [8, 10, 12],
}
BATCH_GRIDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 18, 19, 20]
BATCH_RUNS = 5
BATCH_SEED_START = 1
BATCH_SEED_END = 99


class Visualizer:
    def __init__(self):
        self.result = None
        self.busy = False
        self.isbatchtest = False
        self.batch_message = ""
        self.shown_message = ""
        self.plot_queue = queue.Queue()
        self.current_heuristic = HEURISTICS[0]
        self.step = 0

    def interface(self):
        self.root = tk.Tk()
        self.root.title("BTSP Heuristic")
        self.root.geometry("1000x650+50+20")
        control = tk.Frame(self.root)
        control.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)
        self.button_frame = tk.Frame(self.root)
        self.button_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(10, 0))
        self.button_frame.grid_columnconfigure(0, weight=1)
        self.button_frame.grid_columnconfigure(1, weight=1)
        toolbar_frame = tk.Frame(self.root)
        toolbar_frame.pack(side=tk.TOP, fill=tk.X)
        self.plot_frame = tk.Frame(self.root)
        self.plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(5, 5))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.TOP, fill=tk.X)

        tk.Label(control, text="Heuristic:").grid(row=0, column=0, sticky="w")
        self.heuristic_var = tk.StringVar(value=HEURISTICS[0])
        self.heuristic_box = ttk.Combobox(control, textvariable=self.heuristic_var, values=HEURISTICS, state="readonly", width=32)
        self.heuristic_box.grid(row=0, column=1, sticky="w", padx=5)
        self.heuristic_box.bind("<<ComboboxSelected>>", lambda e: self.change_heuristic())

        self.n_label = tk.Label(control, text="N (points):")
        self.n_label.grid(row=1, column=0, sticky="w")
        self.n_var = tk.StringVar(value="50")
        self.n_box = ttk.Combobox(control, textvariable=self.n_var, values=[5, 8, 10, 15, 20, 30, 50, 80, 100,500,1000,1500], width=8)
        self.n_box.grid(row=1, column=1, sticky="w", padx=5)
        self.n_box.bind("<Return>", lambda e: self.start_solving())

        self.g_label = tk.Label(control, text="Grid size (n*n)")
        self.g_label.grid(row=2, column=0, sticky="w")
        self.g_var = tk.IntVar(value=3)
        self.g_slider = tk.Scale(control, from_=1, to=20, orient=tk.HORIZONTAL, variable=self.g_var, length=500)
        self.g_slider.grid(row=2, column=1, sticky="w", padx=5)

        self.seed_label = tk.Label(control, text="Seed:")
        self.seed_label.grid(row=3, column=0, sticky="w")
        self.seed_var = tk.StringVar(value=str(SEED))
        self.seed_entry = tk.Entry(control, textvariable=self.seed_var, width=10)
        self.seed_entry.grid(row=3, column=1, sticky="w", padx=5)
        self.seed_entry.bind("<Return>", lambda e: self.start_solving())

        self.animation_label = tk.Label(control, text="Animation:")
        self.animation_label.grid(row=4, column=0, sticky="w")
        self.animation_var = tk.StringVar(value=ANIMATIONS[0])
        self.animation_box = ttk.Combobox(control, textvariable=self.animation_var, values=ANIMATIONS, state="readonly", width=8,)
        self.animation_box.grid(row=4, column=1, sticky="w", padx=5)

        self.solve_btn = tk.Button(self.button_frame, text="Solve & Plot", command=self.start_solving)
        self.solve_btn.grid(row=0, column=0, sticky="e", padx=(5, 3), ipadx=10, ipady=6)
        self.batch_test_btn = tk.Button(self.button_frame, text="Run Batch Test", command=self.open_batch)
        self.batch_test_btn.grid(row=0, column=1, sticky="w", padx=(3, 5), ipadx=10, ipady=6)

        self.points_label = self.make_label(control, "Number of points (list):", 1)
        self.points_var = tk.StringVar()
        self.points_entry = self.put(tk.Entry(control, textvariable=self.points_var, width=50), 1)
        self.param_label = self.make_label(control, "", 2)
        self.param_var = tk.StringVar()
        self.param_entry = self.put(tk.Entry(control, textvariable=self.param_var, width=50), 2)

        self.seed_range_label = self.make_label(control, "Seed range (from - to):", 3)
        self.seed_range_frame = self.put(tk.Frame(control), 3)
        self.seed_start_var = tk.StringVar(value=str(BATCH_SEED_START))
        self.seed_end_var = tk.StringVar(value=str(BATCH_SEED_END))
        tk.Entry(self.seed_range_frame, textvariable=self.seed_start_var, width=10).pack(side=tk.LEFT)
        tk.Label(self.seed_range_frame, text=" to ").pack(side=tk.LEFT)
        tk.Entry(self.seed_range_frame, textvariable=self.seed_end_var, width=10).pack(side=tk.LEFT)

        self.batch_show_label = self.make_label(control, "Show newest:", 4)
        self.batch_show_frame = self.put(tk.Frame(control), 4)
        self.batch_show_var = tk.StringVar(value=ANIMATIONS[0])
        ttk.Combobox(self.batch_show_frame, textvariable=self.batch_show_var, values=ANIMATIONS, state="readonly", width=8).pack(side=tk.LEFT)
        tk.Label(self.batch_show_frame, text="  only use this for large N, fast runs outpace the drawing and get skipped", fg="red").pack(side=tk.LEFT)

        self.file_label = self.make_label(control, "File name:", 5)
        self.file_var = tk.StringVar()
        self.file_entry = self.put(tk.Entry(control, textvariable=self.file_var, width=50), 5)

        self.start_batch_btn = tk.Button(self.button_frame, text="Start Batch", command=self.start_batch)
        self.start_batch_btn.grid(row=0, column=0, sticky="e", padx=(5, 3), ipadx=10, ipady=6)
        self.back_btn = tk.Button(self.button_frame, text="Back", command=self.close_batch)
        self.back_btn.grid(row=0, column=1, sticky="w", padx=(3, 5), ipadx=10, ipady=6)

        self.status = tk.Label(control, text="Choose N, Grid size and a seed, then press Solve.", anchor="w", width=1)
        self.status.grid(row=6, column=0, columnspan=2, sticky="we", pady=(8, 0))

        self.normal_widgets = [self.n_label, self.n_box, self.seed_label, self.seed_entry, self.solve_btn, self.batch_test_btn]
        self.batch_widgets = [self.points_label, self.points_entry, self.seed_range_label, self.seed_range_frame, self.batch_show_label,
                              self.batch_show_frame, self.file_label, self.file_entry, self.start_batch_btn, self.back_btn]
        self.update_controls()
        self.start_solving()
        self.root.mainloop()

    def make_label(self, parent, text, row):
        label = tk.Label(parent, text=text)
        label.grid(row=row, column=0, sticky="w")
        return label

    def put(self, widget, row):
        widget.grid(row=row, column=1, sticky="w", padx=5)
        return widget

    def show(self, widgets, visible):
        for widget in widgets:
            if visible:
                widget.grid()
            else:
                widget.grid_remove()

    def update_controls(self):
        heuristic = self.heuristic_var.get()
        batch = self.isbatchtest
        self.show(self.normal_widgets, not batch)
        self.show(self.batch_widgets, batch)
        self.show([self.g_label, self.g_slider], not batch and heuristic in CELL_HEURISTICS)
        self.show([self.animation_label, self.animation_box], not batch and heuristic == "2-opt")
        self.show([self.param_label, self.param_entry], batch and heuristic != "Brute force")
        self.param_label.config(text="Grid sizes (list):" if heuristic in CELL_HEURISTICS else "Runs per instance:")
        if batch and not self.busy:
            self.plot_frame.pack_forget()
        elif not batch:
            self.plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def change_heuristic(self):
        if self.isbatchtest:
            self.set_batch_defaults()
        self.update_controls()

    def set_batch_defaults(self):
        heuristic = self.heuristic_var.get()
        self.points_var.set(", ".join(str(n) for n in BATCH_POINTS[heuristic]))
        self.file_var.set(CSV_FILES[heuristic])
        if heuristic in CELL_HEURISTICS:
            self.param_var.set(", ".join(str(g) for g in BATCH_GRIDS))
        elif heuristic == "2-opt":
            self.param_var.set(str(BATCH_RUNS))
        else:
            self.param_var.set("")

    def open_batch(self):
        if self.busy:
            return
        self.isbatchtest = True
        self.set_batch_defaults()
        self.update_controls()
        self.status.config(text="Choose the heuristic and the batch parameters, then press Start Batch.", fg="black")

    def close_batch(self):
        if self.busy:
            return
        self.isbatchtest = False
        self.update_controls()
        self.status.config(text="Choose N, Grid size and a seed, then press Solve.", fg="black")

    def start_solving(self):
        if self.busy:
            return
        try:
            N = int(self.n_var.get())
            if N < 3:
                raise ValueError
        except ValueError:
            self.status.config(text="N must be an integer >= 3.", fg="red")
            return
        try:
            seed = int(self.seed_var.get())
            if not 0 <= seed < 2**32:
                raise ValueError
        except ValueError:
            self.status.config(text="Seed must be an integer between 0 and 4294967295.", fg="red")
            return

        G = self.g_var.get()
        heuristic = self.heuristic_var.get()
        self.current_heuristic = heuristic
        self.busy = True
        self.solve_btn.config(state=tk.DISABLED)
        self.status.config(text=f"Solving N={N}, G={G}, seed={seed} ...", fg="black")
        threading.Thread(target=self.run_heuristic, args=(N, G, seed, heuristic), daemon=True).start()
        self.root.after(100, self.poll)

    def run_heuristic(self, N, G, seed, heuristic):
        try:
            np.random.seed(seed)
            if heuristic == "2-opt":
                h = TwoOpt(MAX_AREA, N)
                t0 = time.time()
                solve_two_opt(h, N, seed)
                self.result = ("ok", h, N, G, seed, round(time.time() - t0, 3))
                return

            if heuristic == "Brute force":
                if N > MAX_BRUTE_FORCE_POINTS:
                    self.result = ("error", f"Brute force is too slow for more than {MAX_BRUTE_FORCE_POINTS} points. Lower N.")
                    return
                h = Brute_Force(MAX_AREA, N)
                t0 = time.time()
                h.brute_force(N)
                h.tour = list(h.best_tours[0])
                h.max_dist = h.opt_max_dist
                h.max_edge = max(range(N), key=lambda i: h.distance_matrix[h.tour[i], h.tour[i + 1]])
                self.result = ("ok", h, N, G, seed, round(time.time() - t0, 3))
                return

            if heuristic in CELL_HEURISTICS:
                random.seed(seed)
                if heuristic == "Hard cell heuristic":
                    h = Cell_Heuristic_Hard_Cells(MAX_AREA, N)
                    biggest = max(len(cell) for cell in h.split_into_cells(G))
                    if biggest > MAX_CELL_POINTS:
                        self.result = ("error", f"Largest cell has {biggest} points (limit {MAX_CELL_POINTS}). Increase G or lower N.")
                        return
                else:
                    h = Cell_Heuristic_Variable(MAX_AREA, N)
                t0 = time.time()
                h.solve(G)
                self.result = ("ok", h, N, G, seed, round(time.time() - t0, 3))

        except Exception as exc:
            self.result = ("error", f"{type(exc).__name__}: {exc}")

    def poll(self):
        if self.result is None:
            self.root.after(100, self.poll)
            return
        res, self.result = self.result, None
        self.busy = False
        self.solve_btn.config(state=tk.NORMAL)
        if res[0] == "error":
            self.status.config(text=res[1], fg="red")
            return

        _, h, N, G, seed, elapsed = res
        if self.current_heuristic == "2-opt" and self.animation_var.get() == "on":
            self.busy = True
            self.solve_btn.config(state=tk.DISABLED)
            self.step = 0
            self.animate(h, N, G, seed, elapsed)
            return
        self.show_result(h, N, G, seed, elapsed)

    def animate(self, h, N, G, seed, elapsed):
        h.tour, h.max_edge = h.steps[self.step]
        if self.step == len(h.steps) - 1:
            self.show_result(h, N, G, seed, elapsed)
            self.busy = False
            self.solve_btn.config(state=tk.NORMAL)
            return
        self.render_plot(h, N, G, seed)
        longest = h.distance_matrix[h.tour[h.max_edge], h.tour[h.max_edge + 1]]
        self.status.config(text=f"2-opt | step {self.step} of {len(h.steps) - 1} | max edge: {round(longest, 2)}", fg="black")
        self.step += 1
        self.root.after(ANIMATION_DELAY, self.animate, h, N, G, seed, elapsed)

    def show_result(self, h, N, G, seed, elapsed):
        self.render_plot(h, N, G, seed)
        if self.current_heuristic == "2-opt":
            self.status.config(text=f"2-opt | N={N}, seed={seed} | max edge: {round(h.max_dist, 2)} | {elapsed} s", fg="black")
        elif self.current_heuristic == "Brute force":
            self.status.config(
                text=f"Brute force | N={N}, seed={seed} | max edge: {round(h.max_dist, 2)} | optimal tours: {len(h.best_tours)} | {elapsed} s", fg="black")
        else:
            self.status.config(text=f"N={N}, G={G}, seed={seed} | max edge: {h.opt_max_dist} | inter-cell distance: {round(h.between_cells_dist, 2)} | {elapsed} s", fg="black")

    def render_plot(self, h, N, G, seed, run=0):
        self.ax.clear()
        if self.current_heuristic in CELL_HEURISTICS:
            h.plot(G, ax=self.ax)
            self.ax.set_title(f"{self.current_heuristic}: N={N}, G={G}, seed={seed}")
        else:
            draw_tour(h, self.ax, N)
            self.ax.set_title(f"{self.current_heuristic}: N={N}, seed={seed}" + (f", run={run}" if run else ""))
        self.ax.set_aspect("equal")
        self.canvas.draw()

    def read_int_list(self, text, minimum, message):
        try:
            values = [int(x) for x in text.replace(",", " ").split()]
        except ValueError:
            values = []
        if not values or min(values) < minimum:
            raise ValueError(message)
        return values

    def start_batch(self):
        if self.busy:
            return
        heuristic = self.heuristic_var.get()
        self.current_heuristic = heuristic
        grid_list, runs = [0], 1

        try:
            points_list = self.read_int_list(self.points_var.get(), 3, "Number of points must be a list of integers >= 3, e.g. 100, 500, 1000.")
            if heuristic in CELL_HEURISTICS:
                grid_list = self.read_int_list(self.param_var.get(), 1, "Grid sizes must be a list of integers >= 1, e.g. 2, 3, 4.")
            elif heuristic == "2-opt":
                runs = self.read_int_list(self.param_var.get(), 1, "Runs per instance must be an integer >= 1.")[0]
            seed_message = "Seed range must be two integers (from <= to) between 0 and 4294967295."
            seed_start = self.read_int_list(self.seed_start_var.get(), 0, seed_message)[0]
            seed_end = self.read_int_list(self.seed_end_var.get(), 0, seed_message)[0]
            if seed_start > seed_end or seed_end >= 2**32:
                raise ValueError(seed_message)
            csv_file = self.file_var.get().strip()
            if not csv_file:
                raise ValueError("File name can't be empty.")
        except ValueError as exc:
            self.status.config(text=str(exc), fg="red")
            return

        if not csv_file.endswith(".csv"):
            csv_file += ".csv"
        plot = None
        if self.batch_show_var.get() == "on":
            plot = self.queue_plot
            self.plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
            self.ax.clear()
            self.canvas.draw()

        self.busy = True
        self.start_batch_btn.config(state=tk.DISABLED)
        self.back_btn.config(state=tk.DISABLED)
        self.heuristic_box.config(state=tk.DISABLED)
        self.batch_message = f"Batch test ({heuristic}) starting ..."
        self.status.config(text=self.batch_message, fg="black")
        args = (heuristic, points_list, grid_list, range(seed_start, seed_end + 1), runs, csv_file, plot)
        threading.Thread(target=self.run_batch_thread, args=args, daemon=True).start()
        self.root.after(1, self.poll_batch)

    def run_batch_thread(self, heuristic, points_list, grid_list, seeds, runs, csv_file, plot):
        try:
            new_rows = Batch_Test.run_batch(heuristic, points_list, grid_list, seeds, runs, csv_file, self.set_batch_message, plot)
            self.result = ("ok", f"Batch test finished: {new_rows} new rows written to {csv_file}")
        except Exception as exc:
            self.result = ("error", f"{type(exc).__name__}: {exc}")

    def set_batch_message(self, message):
        self.batch_message = message

    def queue_plot(self, h, N, G, seed, run):
        self.plot_queue.put((h, N, G, seed, run))

    def poll_batch(self):
        latest = None
        while not self.plot_queue.empty():
            latest = self.plot_queue.get()
        if latest is not None:
            self.render_plot(*latest)

        if self.result is None or not self.plot_queue.empty():
            if self.batch_message != self.shown_message:
                self.shown_message = self.batch_message
                self.status.config(text=self.batch_message, fg="black")
            self.root.after(1, self.poll_batch)
            return

        res, self.result = self.result, None
        self.busy = False
        self.start_batch_btn.config(state=tk.NORMAL)
        self.back_btn.config(state=tk.NORMAL)
        self.heuristic_box.config(state="readonly")
        self.status.config(text=res[1], fg="red" if res[0] == "error" else "black")


class Batch_Test():

    @staticmethod
    def finished_runs(csv_file):
        if not os.path.exists(csv_file):
            return set()
        with open(csv_file, newline="") as f:
            return {(int(r["points"]), int(r.get("grid_size", 0)), int(r["seed"]), int(r.get("run", 0))) for r in csv.DictReader(f)}

    @staticmethod
    def check_header(csv_file, fieldnames):
        if not os.path.exists(csv_file) or os.path.getsize(csv_file) == 0:
            return
        with open(csv_file, newline="") as f:
            header = next(csv.reader(f))
        if header != fieldnames:
            raise ValueError(f"{csv_file} has the columns {header}, expected {fieldnames}. Rename or delete the old file first.")

    @staticmethod
    def is_feasible(N, G):
        return N <= G * G * MAX_CELL_POINTS

    @staticmethod
    def run_one(heuristic, N, G, seed, run=0):
        np.random.seed(seed)

        if heuristic == "2-opt":
            h = TwoOpt(MAX_AREA, N)
            run_seed = (seed * 1000 + run) % 2**32
            np.random.seed(run_seed)
            random.seed(run_seed)
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                solve_two_opt(h, N, seed)
            elapsed = time.perf_counter() - t0
            return {"points": N, "seed": seed, "run": run, "max_dist": float(h.max_dist), "time_s": round(elapsed, 4)}, h

        if heuristic == "Brute force":
            h = Brute_Force(MAX_AREA, N)
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                h.brute_force(N)
                h.tour = list(h.best_tours[0])
                h.max_dist = h.opt_max_dist
                h.max_edge = max(range(N), key=lambda i: h.distance_matrix[h.tour[i], h.tour[i + 1]])
            elapsed = time.perf_counter() - t0
            return {"points": N, "seed": seed, "max_dist": float(h.max_dist), "optimal_tours": len(h.best_tours), "time_s": round(elapsed, 4)}, h

        random.seed(seed)
        if heuristic == "Hard cell heuristic":
            h = Cell_Heuristic_Hard_Cells(MAX_AREA, N)
            cells = h.split_into_cells(G)
            biggest = max(len(cell) for cell in cells)
            if biggest > MAX_CELL_POINTS:
                print(f"  skipped N={N} G={G} seed={seed}: largest cell has {biggest} points (limit {MAX_CELL_POINTS})")
                return None, None
        else:
            h = Cell_Heuristic_Variable(MAX_AREA, N)
            cells = h.cell_split(G)

        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            h.solve(G)
        elapsed = time.perf_counter() - t0

        tour = h.best_tours[0]
        D = h.distance_matrix
        cell_of = {i: k for k, cell in enumerate(cells) for i in cell}
        i = next(i for i in range(N) if D[tour[i], tour[i + 1]] == h.opt_max_dist)
        inter = cell_of[tour[i]] != cell_of[tour[i + 1]]
        return {"points": N, "grid_size": G, "seed": seed, "max_dist": float(h.opt_max_dist), "time_s": round(elapsed, 4), "max_dist_is_inter_cell": inter}, h

    @staticmethod
    def run_batch(heuristic, points_list, grid_list, seeds, runs=1, csv_file=None, report=print, plot=None):
        csv_file = csv_file or CSV_FILES[heuristic]
        run_list = [0]

        if heuristic in CELL_HEURISTICS:
            fieldnames = FIELDNAMES_CELL_HEURISTICS
        elif heuristic == "2-opt":
            fieldnames = FIELDNAMES_2OPT
            grid_list = [0]
            run_list = range(1, runs + 1)
        else:
            fieldnames = FIELDNAMES_BRUTE_FORCE
            grid_list = [0]

        Batch_Test.check_header(csv_file, fieldnames)
        done = Batch_Test.finished_runs(csv_file)
        write_header = not os.path.exists(csv_file) or os.path.getsize(csv_file) == 0
        total = len(points_list) * len(grid_list) * len(seeds) * len(run_list)
        count = 0
        new_rows = 0

        with open(csv_file, "a", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()

            for N in points_list:
                if heuristic == "Brute force" and N > MAX_BRUTE_FORCE_POINTS:
                    report(f"N={N}: brute force is limited to {MAX_BRUTE_FORCE_POINTS} points, not tried")
                    count += len(grid_list) * len(seeds) * len(run_list)
                    continue

                for G in grid_list:
                    if heuristic == "Hard cell heuristic" and not Batch_Test.is_feasible(N, G):
                        report(f"N={N} G={G}: impossible ({G * G} cells x {MAX_CELL_POINTS} = {G * G * MAX_CELL_POINTS} < {N}), not tried")
                        count += len(seeds) * len(run_list)
                        continue

                    for seed in seeds:
                        for run in run_list:
                            count += 1
                            if (N, G, seed, run) in done:
                                continue
                            row, h = Batch_Test.run_one(heuristic, N, G, seed, run)
                            if row is None:
                                continue

                            writer.writerow(row)
                            csvfile.flush()
                            new_rows += 1
                            if plot is not None:
                                plot(h, N, G, seed, run)

                            label = f"N={N} G={G} seed={seed}" if G else f"N={N} seed={seed}"
                            if run:
                                label += f" run={run}"
                            message = f"[{count}/{total}] {label}: max {row['max_dist']:.1f}, {row['time_s']} s"
                            if "max_dist_is_inter_cell" in row:
                                message += f", inter-cell {row['max_dist_is_inter_cell']}"
                            report(message)

        return new_rows


if __name__ == "__main__":
    Visualizer().interface()
