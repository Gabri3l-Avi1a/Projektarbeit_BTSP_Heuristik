import random
import threading
import time
import tkinter as tk
from tkinter import ttk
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


class Visualizer:
    def __init__(self):
        self.result = None
        self.busy = False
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
        self.heuristic_box.bind("<<ComboboxSelected>>", lambda e: self.update_controls())

        tk.Label(control, text="N (points):").grid(row=1, column=0, sticky="w")
        self.n_var = tk.StringVar(value="50")
        self.n_box = ttk.Combobox(control, textvariable=self.n_var, values=[5, 8, 10, 15, 20, 30, 50, 80, 100, 500, 1000, 1500], width=8)
        self.n_box.grid(row=1, column=1, sticky="w", padx=5)
        self.n_box.bind("<Return>", lambda e: self.start_solving())

        self.g_label = tk.Label(control, text="Grid size (n*n)")
        self.g_label.grid(row=2, column=0, sticky="w")
        self.g_var = tk.IntVar(value=3)
        self.g_slider = tk.Scale(control, from_=1, to=20, orient=tk.HORIZONTAL, variable=self.g_var, length=500)
        self.g_slider.grid(row=2, column=1, sticky="w", padx=5)

        tk.Label(control, text="Seed:").grid(row=3, column=0, sticky="w")
        self.seed_var = tk.StringVar(value=str(SEED))
        self.seed_entry = tk.Entry(control, textvariable=self.seed_var, width=10)
        self.seed_entry.grid(row=3, column=1, sticky="w", padx=5)
        self.seed_entry.bind("<Return>", lambda e: self.start_solving())

        self.animation_label = tk.Label(control, text="Animation:")
        self.animation_label.grid(row=4, column=0, sticky="w")
        self.animation_var = tk.StringVar(value=ANIMATIONS[0])
        self.animation_box = ttk.Combobox(control, textvariable=self.animation_var, values=ANIMATIONS, state="readonly", width=8)
        self.animation_box.grid(row=4, column=1, sticky="w", padx=5)

        self.solve_btn = tk.Button(self.button_frame, text="Solve & Plot", command=self.start_solving)
        self.solve_btn.grid(row=0, column=0, ipadx=10, ipady=6)

        self.status = tk.Label(control, text="Choose N, Grid size and a seed, then press Solve.", anchor="w", width=1)
        self.status.grid(row=5, column=0, columnspan=2, sticky="we", pady=(8, 0))

        self.update_controls()
        self.start_solving()
        self.root.mainloop()

    def show(self, widgets, visible):
        for widget in widgets:
            if visible:
                widget.grid()
            else:
                widget.grid_remove()

    def update_controls(self):
        heuristic = self.heuristic_var.get()
        self.show([self.g_label, self.g_slider], heuristic in CELL_HEURISTICS)
        self.show([self.animation_label, self.animation_box], heuristic == "2-opt")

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

    def render_plot(self, h, N, G, seed):
        self.ax.clear()
        if self.current_heuristic in CELL_HEURISTICS:
            h.plot(G, ax=self.ax)
            self.ax.set_title(f"{self.current_heuristic}: N={N}, G={G}, seed={seed}")
        else:
            draw_tour(h, self.ax, N)
            self.ax.set_title(f"{self.current_heuristic}: N={N}, seed={seed}")
        self.ax.set_aspect("equal")
        self.canvas.draw()


if __name__ == "__main__":
    Visualizer().interface()
