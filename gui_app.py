"""
gui_app.py
==========
Interactive desktop GUI for Project 2 - Nonlinear Curve Fitting (Newton, LM, Hybrid Newton-LM).

Run:   python gui_app.py

Tabs
----
  1. Solver      - set the initial guess, damping, tolerances, dataset (original / noisy / edited),
                   pick methods, run, and inspect every convergence plot live.
  2. Data        - view / edit / load the (x, y) observations.
  3. Model comparison - exponential model vs. linear-least-squares quadratic.
  4. Report graphs   - browse every saved PNG in ../All_Graphs and outputs/.

All numerical work is done by capstone_all_in_one.py (imported, not re-implemented).
Requires: numpy, pandas, matplotlib (tkinter ships with Python).
"""
from __future__ import annotations

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capstone_all_in_one as cap  # noqa: E402  (module chdir()s to HERE; main() is not run)

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

STYLE = cap.STYLE
ACCENT = "#257de0"
GRAPH_ROOTS = [os.path.join(os.path.dirname(HERE), "All_Graphs"), os.path.join(HERE, "outputs")]


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def fnum(v, fmt="{:.6g}"):
    try:
        return fmt.format(v) if np.isfinite(v) else str(v)
    except (TypeError, ValueError):
        return str(v)


class PlotPane(ttk.Frame):
    """A matplotlib Figure embedded in Tk with the standard zoom/pan/save toolbar."""

    def __init__(self, master, figsize=(8, 5)):
        super().__init__(master)
        self.fig = Figure(figsize=figsize, dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        bar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        bar.update()
        bar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def new_axes(self, *args, **kw):
        self.fig.clear()
        return self.fig.subplots(*args, **kw)

    def draw(self):
        self.canvas.draw_idle()


def make_tree(master, columns, widths=None, height=8):
    frame = ttk.Frame(master)
    tree = ttk.Treeview(frame, columns=columns, show="headings", height=height)
    for i, c in enumerate(columns):
        tree.heading(c, text=c)
        tree.column(c, width=(widths[i] if widths else 100), anchor="center", stretch=True)
    ys = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    xs = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
    tree.grid(row=0, column=0, sticky="nsew")
    ys.grid(row=0, column=1, sticky="ns")
    xs.grid(row=1, column=0, sticky="ew")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    return frame, tree


# ----------------------------------------------------------------------------
# Main application
# ----------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Nonlinear Curve Fitting - Newton / Levenberg-Marquardt / Hybrid")
        self.geometry("1400x880")
        self.minsize(1100, 700)
        try:
            self.state("zoomed")                  # maximised on Windows
        except tk.TclError:
            pass
        self._style()

        # dataset currently edited in the Data tab (base for "edited" mode)
        self.x_edit = cap.X_DATA.copy()
        self.y_edit = cap.Y_DATA.copy()
        self.results: dict = {}
        self.x_used = cap.X_DATA
        self.y_used = cap.Y_DATA
        self.y_ref = None

        self.status = tk.StringVar(value="Ready. Set the options on the left and press Run.")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=(8, 0))
        ttk.Label(self, textvariable=self.status, anchor="w", padding=(10, 4),
                  style="Status.TLabel").pack(fill="x", side="bottom")

        self.tab_solver = ttk.Frame(nb)
        self.tab_data = ttk.Frame(nb)
        self.tab_model = ttk.Frame(nb)
        self.tab_graphs = ttk.Frame(nb)
        nb.add(self.tab_solver, text="  Solver  ")
        nb.add(self.tab_data, text="  Data  ")
        nb.add(self.tab_model, text="  Model comparison  ")
        nb.add(self.tab_graphs, text="  Report graphs  ")

        self._build_solver()
        self._build_data()
        self._build_model()
        self._build_graphs()
        self.after(100, self.run_solvers)

    # ------------------------------------------------------------------ style
    def _style(self):
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure(".", font=("Segoe UI", 10))
        s.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=(10, 5))
        s.configure("Header.TLabel", font=("Segoe UI", 11, "bold"), foreground=ACCENT)
        s.configure("Status.TLabel", background="#eef2f7")
        s.configure("Run.TButton", font=("Segoe UI", 11, "bold"), foreground="white", background=ACCENT)
        s.map("Run.TButton", background=[("active", "#1b63b5")])
        s.configure("Treeview", rowheight=22)
        s.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    # ================================================================= SOLVER
    def _build_solver(self):
        left = ttk.Frame(self.tab_solver, padding=10)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self.tab_solver, padding=(0, 10, 10, 10))
        right.pack(side="left", fill="both", expand=True)

        # --- initial guess
        ttk.Label(left, text="Model:  f(x) = a·e^(b·x) + c", style="Header.TLabel").pack(anchor="w")
        g = ttk.LabelFrame(left, text="Initial guess θ₀", padding=8)
        g.pack(fill="x", pady=(8, 6))
        self.v_a, self.v_b, self.v_c = (tk.StringVar(value=f"{v:g}") for v in cap.THETA0)
        for r, (lab, var) in enumerate((("a₀", self.v_a), ("b₀", self.v_b), ("c₀", self.v_c))):
            ttk.Label(g, text=lab).grid(row=r, column=0, sticky="w", padx=(0, 6), pady=2)
            ttk.Entry(g, textvariable=var, width=12).grid(row=r, column=1, sticky="ew", pady=2)
        ttk.Label(g, text="Presets:").grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.preset = ttk.Combobox(g, values=list(cap.INITIAL_GUESSES), state="readonly", width=28)
        self.preset.grid(row=4, column=0, columnspan=2, sticky="ew")
        self.preset.bind("<<ComboboxSelected>>", self._apply_preset)

        # --- algorithm settings
        st = ttk.LabelFrame(left, text="Algorithm settings", padding=8)
        st.pack(fill="x", pady=6)
        self.v_lam = tk.StringVar(value="0.01")
        self.v_maxit = tk.StringVar(value=str(cap.MAXITER))
        self.v_gtol = tk.StringVar(value=f"{cap.GTOL:g}")
        self.v_xtol = tk.StringVar(value=f"{cap.XTOL:g}")
        for r, (lab, var) in enumerate((("LM damping λ₀", self.v_lam), ("Max iterations", self.v_maxit),
                                        ("Gradient tol (GTOL)", self.v_gtol),
                                        ("Step tol (XTOL)", self.v_xtol))):
            ttk.Label(st, text=lab).grid(row=r, column=0, sticky="w", padx=(0, 6), pady=2)
            ttk.Entry(st, textvariable=var, width=12).grid(row=r, column=1, sticky="ew", pady=2)

        # --- methods
        m = ttk.LabelFrame(left, text="Methods", padding=8)
        m.pack(fill="x", pady=6)
        self.m_vars = {}
        for name, label in (("Newton", "Newton (exact Hessian)"), ("LM", "Levenberg–Marquardt"),
                            ("Hybrid", "Hybrid Newton–LM")):
            v = tk.BooleanVar(value=True)
            self.m_vars[name] = v
            tk.Checkbutton(m, text=label, variable=v, fg=STYLE[name]["color"],
                           font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x")

        # --- dataset
        d = ttk.LabelFrame(left, text="Dataset", padding=8)
        d.pack(fill="x", pady=6)
        self.v_data = tk.StringVar(value="original")
        for val, lab in (("original", "Original (Table 1)"), ("noisy", "Original + Gaussian noise"),
                         ("edited", "Edited data (Data tab)")):
            ttk.Radiobutton(d, text=lab, value=val, variable=self.v_data).pack(anchor="w")
        nf = ttk.Frame(d)
        nf.pack(fill="x", pady=(4, 0))
        self.v_sigma = tk.StringVar(value="0.5")
        self.v_seed = tk.StringVar(value=str(cap.NOISE_SEED))
        ttk.Label(nf, text="σ").pack(side="left")
        ttk.Entry(nf, textvariable=self.v_sigma, width=6).pack(side="left", padx=(3, 10))
        ttk.Label(nf, text="seed").pack(side="left")
        ttk.Entry(nf, textvariable=self.v_seed, width=7).pack(side="left", padx=3)

        ttk.Button(left, text="▶  Run optimisation", style="Run.TButton",
                   command=self.run_solvers).pack(fill="x", pady=(12, 4), ipady=4)
        ttk.Button(left, text="Export results to CSV…", command=self.export_results).pack(fill="x", pady=2)
        ttk.Button(left, text="Reset to defaults", command=self.reset_defaults).pack(fill="x", pady=2)

        # --- right side: plots (top) + tables (bottom)
        pw = ttk.PanedWindow(right, orient="vertical")
        pw.pack(fill="both", expand=True)
        plots = ttk.Notebook(pw)
        tables = ttk.Notebook(pw)
        pw.add(plots, weight=3)
        pw.add(tables, weight=2)

        self.plot_panes = {}
        for key, lab in (("fit", "Fitted curves"), ("obj", "Objective F"), ("grad", "Gradient ‖g‖"),
                         ("step", "Step size"), ("lam", "Damping λ"), ("res", "Residuals"),
                         ("par", "Parameter paths"), ("hyb", "Hybrid switching")):
            p = PlotPane(plots)
            plots.add(p, text=lab)
            self.plot_panes[key] = p

        cols = ("method", "a", "b", "c", "SSE", "‖g‖", "iterations", "accepted", "rejected",
                "time (ms)", "status", "point type")
        f, self.sum_tree = make_tree(tables, cols, [80, 90, 90, 90, 90, 80, 70, 70, 70, 70, 260, 280], 6)
        tables.add(f, text="Summary")
        for name in STYLE:
            self.sum_tree.tag_configure(name, foreground=STYLE[name]["color"])

        hframe = ttk.Frame(tables)
        tables.add(hframe, text="Iteration log")
        top = ttk.Frame(hframe)
        top.pack(fill="x", pady=2)
        ttk.Label(top, text="Method:").pack(side="left")
        self.hist_method = ttk.Combobox(top, values=list(STYLE), state="readonly", width=10)
        self.hist_method.set("Hybrid")
        self.hist_method.pack(side="left", padx=4)
        self.hist_method.bind("<<ComboboxSelected>>", lambda e: self._fill_history())
        hc = ("k", "F", "‖g‖", "‖step‖", "λ", "step", "α", "a", "b", "c", "H PD", "min eig H", "note")
        f, self.hist_tree = make_tree(hframe, hc, [40, 100, 90, 90, 80, 60, 50, 90, 90, 90, 50, 90, 330], 6)
        f.pack(fill="both", expand=True)

        cols = ("k", "kind", "α / λ", "F trial", "reason")
        f, self.rej_tree = make_tree(tables, cols, [50, 70, 90, 110, 600], 6)
        tables.add(f, text="Rejected trials")

    def _apply_preset(self, _e=None):
        a, b, c = cap.INITIAL_GUESSES[self.preset.get()]
        self.v_a.set(f"{a:g}"); self.v_b.set(f"{b:g}"); self.v_c.set(f"{c:g}")

    def reset_defaults(self):
        for var, v in ((self.v_a, cap.THETA0[0]), (self.v_b, cap.THETA0[1]), (self.v_c, cap.THETA0[2])):
            var.set(f"{v:g}")
        self.v_lam.set("0.01"); self.v_maxit.set("200"); self.v_gtol.set("1e-08"); self.v_xtol.set("1e-12")
        self.v_data.set("original"); self.v_sigma.set("0.5"); self.v_seed.set(str(cap.NOISE_SEED))
        for v in self.m_vars.values():
            v.set(True)
        self.preset.set("")
        self.run_solvers()

    def _read_inputs(self):
        try:
            theta0 = np.array([float(self.v_a.get()), float(self.v_b.get()), float(self.v_c.get())])
            lam0 = float(self.v_lam.get())
            maxit = int(float(self.v_maxit.get()))
            gtol = float(self.v_gtol.get())
            xtol = float(self.v_xtol.get())
            sigma = float(self.v_sigma.get())
            seed = int(float(self.v_seed.get()))
        except ValueError:
            raise ValueError("All numeric fields must contain valid numbers.")
        if not np.all(np.isfinite(theta0)):
            raise ValueError("Initial guess must be finite.")
        if lam0 <= 0 or gtol <= 0 or xtol <= 0 or maxit < 1:
            raise ValueError("λ₀, GTOL and XTOL must be > 0 and max iterations ≥ 1.")
        if sigma < 0:
            raise ValueError("Noise σ must be ≥ 0.")
        return theta0, lam0, maxit, gtol, xtol, sigma, seed

    def _dataset(self, sigma, seed):
        mode = self.v_data.get()
        if mode == "noisy":
            z = np.random.default_rng(seed).standard_normal(len(cap.Y_DATA))
            return cap.X_DATA.copy(), cap.Y_DATA + sigma * z, cap.Y_DATA.copy(), f"noisy data (σ={sigma:g}, seed={seed})"
        if mode == "edited":
            return self.x_edit.copy(), self.y_edit.copy(), None, f"edited data ({len(self.x_edit)} points)"
        return cap.X_DATA.copy(), cap.Y_DATA.copy(), None, "original data"

    def run_solvers(self):
        try:
            theta0, lam0, maxit, gtol, xtol, sigma, seed = self._read_inputs()
        except ValueError as err:
            messagebox.showerror("Invalid input", str(err), parent=self)
            return
        methods = [k for k, v in self.m_vars.items() if v.get()]
        if not methods:
            messagebox.showwarning("No method", "Select at least one method.", parent=self)
            return
        x, y, y_ref, label = self._dataset(sigma, seed)
        if len(x) < 3:
            messagebox.showerror("Too few points", "Need at least 3 data points for 3 parameters.", parent=self)
            return

        self.status.set("Running…")
        self.update_idletasks()
        cap.XTOL = xtol                           # module-level step tolerance used by all solvers
        runners = {
            "Newton": lambda: cap.newton_method(theta0, x, y, maxiter=maxit, gtol=gtol),
            "LM": lambda: cap.levenberg_marquardt(theta0, x, y, lam0=lam0, maxiter=maxit, gtol=gtol),
            "Hybrid": lambda: cap.hybrid_newton_lm(theta0, x, y, lam0=lam0, maxiter=maxit, gtol=gtol),
        }
        self.results = {}
        for name in methods:
            try:
                self.results[name] = runners[name]()
            except Exception as err:                       # keep the GUI alive on any solver failure
                messagebox.showerror(f"{name} failed", f"{type(err).__name__}: {err}", parent=self)
        self.x_used, self.y_used, self.y_ref = x, y, y_ref
        self.data_label = label
        self._refresh_solver_views()
        conv = sum(r.converged for r in self.results.values())
        self.status.set(f"Done on {label}: θ₀ = ({theta0[0]:g}, {theta0[1]:g}, {theta0[2]:g}), "
                        f"λ₀ = {lam0:g}.  {conv}/{len(self.results)} methods converged.")

    # ---------------------------------------------------------- solver views
    def _refresh_solver_views(self):
        R, x, y = self.results, self.x_used, self.y_used
        self._plot_fit(R, x, y)
        self._plot_hist("obj", "F", "objective F(θₖ) (log)", "Objective history")
        self._plot_hist("grad", "grad_norm", "‖∇F(θₖ)‖ (log)", "Gradient norm")
        self._plot_hist("step", "step_norm", "‖θₖ − θₖ₋₁‖ (log)", "Step norm")
        self._plot_lambda(R)
        self._plot_residuals(R, x, y)
        self._plot_params(R)
        self._plot_hybrid(R)
        self._fill_summary()
        if self.hist_method.get() not in R and R:
            self.hist_method.set(next(iter(R)))
        self._fill_history()
        self._fill_rejected()

    def _plot_fit(self, R, x, y):
        p = self.plot_panes["fit"]
        ax = p.new_axes()
        xs = np.linspace(min(x.min(), 0), x.max() * 1.05, 400)
        if self.y_ref is not None:
            ax.scatter(x, self.y_ref, s=45, facecolor="none", edgecolor="#777", zorder=4, label="noise-free data")
        ax.scatter(x, y, s=55, color="#191919", zorder=5, label="observations")
        for name, r in R.items():
            st = STYLE[name]
            wide = name == "Hybrid"
            ax.plot(xs, cap._safe_curve(r.theta, xs), color=st["color"], ls="-" if wide else st["ls"],
                    lw=5 if wide else 2, alpha=0.45 if wide else 1, zorder=2 if wide else 3,
                    label=f"{name}: {cap._fmt_eq(r.theta)}  (SSE={r.final_sse:.4g}){cap._tag(r)}")
        lo, hi = np.nanmin(y), np.nanmax(y)
        ax.set_ylim(lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_title(f"Data and fitted curves — {getattr(self, 'data_label', '')}", fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
        ax.grid(alpha=0.3, ls=":")
        p.draw()

    def _plot_hist(self, key, field, ylabel, title):
        p = self.plot_panes[key]
        ax = p.new_axes()
        for name, r in self.results.items():
            st = STYLE[name]
            it = np.array(r.history["iter"]); v = np.array(r.history[field], float)
            v = np.where(v > 0, v, np.nan)
            ax.plot(it, v, color=st["color"], ls=st["ls"], marker=st["marker"], ms=5, lw=1.8,
                    label=f"{name} ({r.iterations} it, {r.status.split('(')[0].strip()})")
        ax.set_yscale("log")
        ax.set_xlabel("iteration k"); ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.3, ls=":")
        if self.results:
            ax.legend(fontsize=9, framealpha=0.92)
        p.draw()

    def _plot_lambda(self, R):
        p = self.plot_panes["lam"]
        ax = p.new_axes()
        drawn = False
        for name in ("LM", "Hybrid"):
            if name not in R:
                continue
            r = R[name]; st = STYLE[name]; h = r.history
            it = np.array(h["iter"]); lam = np.array(h["lambda"], float)
            types = np.array(h["step_type"])
            ax.plot(it, lam, color=st["color"], ls=st["ls"], lw=1.8, label=f"{name}: λₖ")
            if name == "Hybrid":
                lm, nt = types == "LM", types == "Newton"
                ax.scatter(it[lm], lam[lm], marker="s", s=55, color=st["color"], zorder=5, label="Hybrid: LM step")
                ax.scatter(it[nt], lam[nt], marker="o", s=55, facecolor="white", edgecolor=st["color"],
                           lw=1.6, zorder=5, label="Hybrid: Newton step")
            else:
                ax.scatter(it, lam, marker=st["marker"], s=32, color=st["color"], zorder=4)
            drawn = True
        if drawn:
            ax.set_yscale("log"); ax.legend(fontsize=9)
        else:
            ax.text(0.5, 0.5, "Select LM or Hybrid to see the damping history", ha="center",
                    transform=ax.transAxes, color="#666")
        ax.set_xlabel("iteration k"); ax.set_ylabel("damping λ (log)")
        ax.set_title("LM damping parameter", fontweight="bold")
        ax.grid(alpha=0.3, ls=":")
        p.draw()

    def _plot_residuals(self, R, x, y):
        p = self.plot_panes["res"]
        ax = p.new_axes()
        n, w = max(len(R), 1), (x.max() - x.min()) / max(len(x), 2) * 0.12
        for j, (name, r) in enumerate(R.items()):
            e = y - cap._safe_curve(r.theta, x)
            st = STYLE[name]; off = (j - (n - 1) / 2) * w
            ax.plot(x + off, e, color=st["color"], ls=st["ls"], marker=st["marker"], ms=7, lw=1.2,
                    label=f"{name}: max|e| = {np.nanmax(np.abs(e)):.3g}{cap._tag(r)}")
            ax.vlines(x + off, 0, e, color=st["color"], alpha=0.35, lw=1.5)
        ax.axhline(0, color="#191919", lw=1.2)
        ax.set_xlabel("xᵢ"); ax.set_ylabel("residual eᵢ = yᵢ − f(xᵢ; θ̂)")
        ax.set_title("Residual analysis", fontweight="bold")
        ax.grid(alpha=0.3, ls=":")
        if R:
            ax.legend(fontsize=9)
        p.draw()

    def _plot_params(self, R):
        p = self.plot_panes["par"]
        axes = p.new_axes(1, 3)
        for j, par in enumerate("abc"):
            ax = axes[j]
            for name, r in R.items():
                st = STYLE[name]
                ax.plot(r.history["iter"], r.history[par], color=st["color"], ls=st["ls"],
                        marker=st["marker"], ms=4, lw=1.5, label=name)
            ax.set_xlabel("iteration k"); ax.set_title(f"parameter {par}", fontweight="bold")
            ax.grid(alpha=0.3, ls=":")
        if R:
            axes[0].legend(fontsize=9)
        p.draw()

    def _plot_hybrid(self, R):
        p = self.plot_panes["hyb"]
        if "Hybrid" not in R or not R["Hybrid"].extra.get("switch_log"):
            ax = p.new_axes()
            ax.axis("off")
            ax.text(0.5, 0.5, "Run the Hybrid method to see Newton / LM switching", ha="center",
                    transform=ax.transAxes, color="#666")
            p.draw()
            return
        sw = R["Hybrid"].extra["switch_log"]
        it = np.array([s["iter"] for s in sw]); typ = np.array([s["step_type"] for s in sw])
        Fb = np.array([s["F_before"] for s in sw]); Fa = np.array([s["F_after"] for s in sw])
        mineig = np.array([s["min_eig_H"] for s in sw])
        ax1, ax2 = p.new_axes(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
        nt, lm = typ == "Newton", typ == "LM"
        ax1.semilogy(np.r_[0, it], np.r_[Fb[0], Fa], color="#999", lw=1, zorder=1)
        ax1.scatter([0], [Fb[0]], marker="D", s=45, color="#191919", zorder=3, label="start")
        ax1.scatter(it[nt], Fa[nt], marker="o", s=65, color=STYLE["Newton"]["color"], zorder=3,
                    label=f"Newton step ({nt.sum()})")
        ax1.scatter(it[lm], Fa[lm], marker="s", s=65, color=STYLE["LM"]["color"], zorder=3,
                    label=f"LM step ({lm.sum()})")
        ax1.set_ylabel("F after step (log)")
        ax1.set_title("Hybrid Newton–LM: which algorithm produced each step", fontweight="bold")
        ax1.legend(fontsize=9); ax1.grid(alpha=0.3, ls=":")
        col = np.where(mineig > 0, STYLE["Hybrid"]["color"], "#ec4647")
        ax2.bar(it, np.sign(mineig) * np.log10(1 + np.abs(mineig)), color=col, width=0.6)
        ax2.axhline(0, color="#191919", lw=1)
        ax2.set_ylabel("sign·log₁₀(1+|λmin(H)|)")
        ax2.set_xlabel("iteration k")
        ax2.set_title("min eigenvalue of exact Hessian — red: indefinite (Newton refused), green: PD",
                      fontsize=9, color="#444")
        ax2.grid(alpha=0.3, ls=":")
        p.draw()

    def _fill_summary(self):
        t = self.sum_tree
        t.delete(*t.get_children())
        for name, r in self.results.items():
            t.insert("", "end", tags=(name,), values=(
                name, fnum(r.theta[0]), fnum(r.theta[1]), fnum(r.theta[2]), fnum(r.final_sse),
                fnum(r.final_gnorm, "{:.2e}"), r.iterations, r.accepted_steps, r.rejected_steps,
                f"{r.runtime * 1e3:.2f}", r.status, r.extra.get("point_type", "")))

    def _fill_history(self):
        t = self.hist_tree
        t.delete(*t.get_children())
        r = self.results.get(self.hist_method.get())
        if r is None:
            return
        h = r.history
        for i in range(len(h["iter"])):
            pd_ = h["hess_pd"][i]
            t.insert("", "end", values=(
                h["iter"][i], fnum(h["F"][i], "{:.8g}"), fnum(h["grad_norm"][i], "{:.3e}"),
                fnum(h["step_norm"][i], "{:.3e}"), fnum(h["lambda"][i], "{:.2e}"), h["step_type"][i],
                fnum(h["alpha"][i], "{:g}"), fnum(h["a"][i]), fnum(h["b"][i]), fnum(h["c"][i]),
                "" if pd_ is None else ("yes" if pd_ else "no"), fnum(h["min_eig_H"][i], "{:.3e}"),
                h["note"][i]))

    def _fill_rejected(self):
        t = self.rej_tree
        t.delete(*t.get_children())
        for name, r in self.results.items():
            for e in r.rejected_log:
                al = e.get("alpha", e.get("lambda_", np.nan))
                t.insert("", "end", values=(e.get("iter", ""), f"{name}:{e.get('kind', '')}",
                                            fnum(al, "{:.3g}"), fnum(e.get("F_trial", np.nan), "{:.6g}"),
                                            e.get("reason", "")))

    def export_results(self):
        if not self.results:
            messagebox.showinfo("Nothing to export", "Run the optimisation first.", parent=self)
            return
        folder = filedialog.askdirectory(parent=self, title="Choose a folder for the CSV files",
                                         initialdir=os.path.join(HERE, "outputs"))
        if not folder:
            return
        pd.DataFrame([r.summary_row() for r in self.results.values()]).to_csv(
            os.path.join(folder, "gui_summary.csv"), index=False)
        for name, r in self.results.items():
            cap.save_history(r, os.path.join(folder, f"gui_history_{name}.csv"))
        self.status.set(f"Exported summary and {len(self.results)} history CSVs to {folder}")

    # =================================================================== DATA
    def _build_data(self):
        left = ttk.Frame(self.tab_data, padding=10)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Observations (x, y)", style="Header.TLabel").pack(anchor="w")
        ttk.Label(left, text="Double-click a row to edit it.  Use these points by\n"
                             "choosing “Edited data” on the Solver tab.",
                  foreground="#555").pack(anchor="w", pady=(2, 6))
        f, self.data_tree = make_tree(left, ("#", "x", "y"), [40, 110, 110], 16)
        f.pack(fill="both", expand=True)
        self.data_tree.bind("<Double-1>", self._edit_row)

        ef = ttk.Frame(left)
        ef.pack(fill="x", pady=6)
        self.v_dx, self.v_dy = tk.StringVar(), tk.StringVar()
        ttk.Label(ef, text="x").pack(side="left")
        ttk.Entry(ef, textvariable=self.v_dx, width=9).pack(side="left", padx=3)
        ttk.Label(ef, text="y").pack(side="left")
        ttk.Entry(ef, textvariable=self.v_dy, width=9).pack(side="left", padx=3)
        ttk.Button(ef, text="Add / update", command=self._add_point).pack(side="left", padx=3)

        bf = ttk.Frame(left)
        bf.pack(fill="x")
        for txt, cmd in (("Delete selected", self._del_point), ("Load CSV…", self._load_csv),
                         ("Save CSV…", self._save_csv), ("Reset to Table 1", self._reset_data)):
            ttk.Button(bf, text=txt, command=cmd).pack(fill="x", pady=2)
        ttk.Button(bf, text="Fit edited data now  ▶", style="Run.TButton",
                   command=self._fit_edited).pack(fill="x", pady=(8, 2), ipady=3)

        self.data_plot = PlotPane(self.tab_data)
        self.data_plot.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        self._refresh_data()

    def _refresh_data(self):
        order = np.argsort(self.x_edit, kind="stable")
        self.x_edit, self.y_edit = self.x_edit[order], self.y_edit[order]
        t = self.data_tree
        t.delete(*t.get_children())
        for i, (xv, yv) in enumerate(zip(self.x_edit, self.y_edit), 1):
            t.insert("", "end", iid=str(i - 1), values=(i, f"{xv:g}", f"{yv:g}"))
        ax = self.data_plot.new_axes()
        ax.scatter(cap.X_DATA, cap.Y_DATA, s=60, facecolor="none", edgecolor="#999", label="Table 1 (original)")
        ax.scatter(self.x_edit, self.y_edit, s=40, color=ACCENT, zorder=3, label="edited data")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title("Dataset", fontweight="bold")
        ax.grid(alpha=0.3, ls=":"); ax.legend()
        self.data_plot.draw()

    def _edit_row(self, _e=None):
        sel = self.data_tree.selection()
        if sel:
            i = int(sel[0])
            self.v_dx.set(f"{self.x_edit[i]:g}"); self.v_dy.set(f"{self.y_edit[i]:g}")

    def _add_point(self):
        try:
            xv, yv = float(self.v_dx.get()), float(self.v_dy.get())
        except ValueError:
            messagebox.showerror("Invalid point", "x and y must be numbers.", parent=self)
            return
        hit = np.where(np.isclose(self.x_edit, xv))[0]
        sel = self.data_tree.selection()
        if sel:
            i = int(sel[0]); self.x_edit[i], self.y_edit[i] = xv, yv
        elif hit.size:
            self.y_edit[hit[0]] = yv
        else:
            self.x_edit = np.append(self.x_edit, xv); self.y_edit = np.append(self.y_edit, yv)
        self._refresh_data()

    def _del_point(self):
        sel = [int(s) for s in self.data_tree.selection()]
        if sel:
            self.x_edit = np.delete(self.x_edit, sel); self.y_edit = np.delete(self.y_edit, sel)
            self._refresh_data()

    def _load_csv(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("CSV", "*.csv"), ("All", "*.*")],
                                          initialdir=os.path.join(HERE, "data"))
        if not path:
            return
        try:
            df = pd.read_csv(path)
            cols = {c.lower().strip(): c for c in df.columns}
            xc, yc = cols.get("x", df.columns[-2]), cols.get("y", df.columns[-1])
            self.x_edit = df[xc].to_numpy(float); self.y_edit = df[yc].to_numpy(float)
        except Exception as err:
            messagebox.showerror("Could not load CSV", str(err), parent=self)
            return
        self._refresh_data()
        self.status.set(f"Loaded {len(self.x_edit)} points from {os.path.basename(path)}")

    def _save_csv(self):
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")], initialdir=os.path.join(HERE, "data"))
        if path:
            pd.DataFrame({"observation": np.arange(1, len(self.x_edit) + 1), "x": self.x_edit,
                          "y": self.y_edit}).to_csv(path, index=False)

    def _reset_data(self):
        self.x_edit, self.y_edit = cap.X_DATA.copy(), cap.Y_DATA.copy()
        self._refresh_data()

    def _fit_edited(self):
        self.v_data.set("edited")
        self.run_solvers()
        self.nametowidget(self.tab_solver.winfo_parent()).select(self.tab_solver)

    # ======================================================== MODEL COMPARISON
    def _build_model(self):
        top = ttk.Frame(self.tab_model, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="Exponential a·e^(bx)+c  (Hybrid, nonlinear LS)   vs   "
                            "Quadratic q₀+q₁x+q₂x²  (linear LS)", style="Header.TLabel").pack(side="left")
        ttk.Label(top, text="   extrapolate to x =").pack(side="left")
        self.v_xmax = tk.StringVar(value="6")
        ttk.Entry(top, textvariable=self.v_xmax, width=6).pack(side="left", padx=4)
        ttk.Button(top, text="Compare", style="Run.TButton", command=self.run_compare).pack(side="left", padx=8)
        ttk.Label(top, text="(uses the dataset selected on the Solver tab)", foreground="#666").pack(side="left")

        pw = ttk.PanedWindow(self.tab_model, orient="vertical")
        pw.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.cmp_plot = PlotPane(pw, figsize=(10, 5))
        pw.add(self.cmp_plot, weight=3)
        cols = ("model", "parameters", "SSE", "RMSE", "max |e|", "R²", "AIC")
        f, self.cmp_tree = make_tree(pw, cols, [110, 380, 100, 100, 100, 100, 100], 3)
        pw.add(f, weight=1)

    def run_compare(self):
        try:
            _, _, _, _, xtol, sigma, seed = self._read_inputs()
            xmax = float(self.v_xmax.get())
        except ValueError as err:
            messagebox.showerror("Invalid input", str(err), parent=self)
            return
        x, y, _, label = self._dataset(sigma, seed)
        cap.XTOL = xtol
        theta0 = np.array([float(self.v_a.get()), float(self.v_b.get()), float(self.v_c.get())])
        r = cap.hybrid_newton_lm(theta0, x, y, lam0=float(self.v_lam.get()))
        q = cap.fit_quadratic(x, y)
        e_exp = y - cap._safe_curve(r.theta, x)
        e_q = y - cap.quadratic_model(q, x)
        m, sst = len(x), float(np.sum((y - y.mean()) ** 2))

        def stats(e, k):
            s = float(e @ e)
            return s, np.sqrt(s / m), np.max(np.abs(e)), 1 - s / sst, m * np.log(max(s, 1e-300) / m) + 2 * k

        exp_name = "Exponential" if r.converged else "Exponential (NOT converged)"
        rows = [(exp_name, f"a={r.theta[0]:.5g}, b={r.theta[1]:.5g}, c={r.theta[2]:.5g}", *stats(e_exp, 3)),
                ("Quadratic", f"q0={q[0]:.5g}, q1={q[1]:.5g}, q2={q[2]:.5g}", *stats(e_q, 3))]
        t = self.cmp_tree
        t.delete(*t.get_children())
        for row in rows:
            t.insert("", "end", values=(row[0], row[1], *(f"{v:.5g}" for v in row[2:])))

        ax1, ax2 = self.cmp_plot.new_axes(1, 2)
        xs = np.linspace(min(x.min(), 0), max(xmax, x.max()), 400)
        ax1.axvspan(x.max(), xs.max(), color="#f4f4f4", label="extrapolation region")
        ax1.scatter(x, y, s=55, color="#191919", zorder=5, label="observations")
        ax1.plot(xs, cap._safe_curve(r.theta, xs), color=STYLE["Hybrid"]["color"], lw=2.2,
                 label=f"exponential (SSE={rows[0][2]:.4g}){cap._tag(r)}")
        ax1.plot(xs, cap.quadratic_model(q, xs), color="#6a4ce2", lw=2, ls="--",
                 label=f"quadratic (SSE={rows[1][2]:.4g})")
        ax1.set_title(f"Fitted models — {label}", fontweight="bold")
        ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.legend(fontsize=9); ax1.grid(alpha=0.3, ls=":")
        w = (x.max() - x.min()) / max(len(x), 2) * 0.15
        ax2.bar(x - w / 2, e_exp, w, color=STYLE["Hybrid"]["color"], label="exponential")
        ax2.bar(x + w / 2, e_q, w, color="#6a4ce2", label="quadratic")
        ax2.axhline(0, color="#191919", lw=1)
        ax2.set_title("Residuals eᵢ = yᵢ − f(xᵢ)", fontweight="bold")
        ax2.set_xlabel("x"); ax2.legend(fontsize=9); ax2.grid(alpha=0.3, ls=":")
        self.cmp_plot.draw()
        self.status.set(f"Model comparison on {label}: exponential SSE {rows[0][2]:.4g} vs quadratic SSE "
                        f"{rows[1][2]:.4g}")

    # ========================================================== REPORT GRAPHS
    def _build_graphs(self):
        left = ttk.Frame(self.tab_graphs, padding=10)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Saved report graphs", style="Header.TLabel").pack(anchor="w")
        ttk.Button(left, text="Refresh list", command=self._scan_graphs).pack(fill="x", pady=4)
        tf = ttk.Frame(left)
        tf.pack(fill="both", expand=True)
        self.g_tree = ttk.Treeview(tf, show="tree", height=30)
        self.g_tree.column("#0", width=320)
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.g_tree.yview)
        self.g_tree.configure(yscrollcommand=sb.set)
        self.g_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.g_tree.bind("<<TreeviewSelect>>", self._show_graph)
        self.g_plot = PlotPane(self.tab_graphs, figsize=(9, 6.5))
        self.g_plot.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        self._scan_graphs()

    def _scan_graphs(self):
        t = self.g_tree
        t.delete(*t.get_children())
        self.g_paths = {}
        for root_dir in GRAPH_ROOTS:
            if not os.path.isdir(root_dir):
                continue
            top = t.insert("", "end", text=os.path.basename(root_dir), open=True)
            for sub in sorted(os.listdir(root_dir)):
                d = os.path.join(root_dir, sub)
                if not os.path.isdir(d):
                    continue
                pngs = sorted(f for f in os.listdir(d) if f.lower().endswith(".png"))
                if not pngs:
                    continue
                node = t.insert(top, "end", text=f"{sub}  ({len(pngs)})", open=False)
                for f in pngs:
                    iid = t.insert(node, "end", text=f[:-4])
                    self.g_paths[iid] = os.path.join(d, f)
        ax = self.g_plot.new_axes(); ax.axis("off")
        ax.text(0.5, 0.5, "Select a graph on the left", ha="center", color="#666", transform=ax.transAxes)
        self.g_plot.draw()

    def _show_graph(self, _e=None):
        sel = self.g_tree.selection()
        path = self.g_paths.get(sel[0]) if sel else None
        if not path:
            return
        import matplotlib.image as mpimg
        ax = self.g_plot.new_axes()
        ax.imshow(mpimg.imread(path))
        ax.axis("off")
        ax.set_title(os.path.relpath(path, os.path.dirname(HERE)), fontsize=9, color="#555")
        self.g_plot.draw()


if __name__ == "__main__":
    App().mainloop()
