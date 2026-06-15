import tkinter as tk
from tkinter import messagebox
import numpy as np
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d import Axes3D
import sympy as sp
import re

BG = "#F5F7FA"
PANEL = "#FFFFFF"
ACCENT = "#4A90D9"
BTN_TXT = "#FFFFFF"
ENTRY_BG = "#EEF2F7"
LABEL_FG = "#2C3E50"
HINT_FG = "#7F8C9A"
RESET_BG = "#E8F0FE"
RESET_FG = "#3A6BC4"

SYMPY_LOCALS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "e": sp.E,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "pi": sp.pi,
    "abs": sp.Abs,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
}

DEFAULT_ELEV = 28
DEFAULT_AZIM = -55


# ── helpers ───────────────────────────────────────────────────────────────────
def preprocess(expr: str) -> str:
    expr = expr.replace("^", "**")
    expr = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", expr)
    expr = re.sub(r"\)(\()", r")*\1", expr)
    return expr


def safe_eval(expr_str, syms):
    sym_expr = sp.sympify(preprocess(expr_str), locals=SYMPY_LOCALS)
    return sp.lambdify(syms, sym_expr, modules=["numpy"])


def clip(arr, limit=1e4):
    return np.where(np.abs(arr) > limit, np.nan, arr)


def build_surface(raw, x_min, x_max, y_min, y_max):
    x_sym, y_sym = sp.symbols("x y")
    xs = np.linspace(x_min, x_max, 120)
    ys = np.linspace(y_min, y_max, 120)
    X, Y = np.meshgrid(xs, ys)
    raw = raw.strip()

    if re.match(r"^[zZ]\s*=", raw):
        rhs = raw.split("=", 1)[1].strip()
        f = safe_eval(rhs, (x_sym, y_sym))
        return X, Y, clip(f(X, Y).astype(float)), f"z = {rhs}"

    if "=" in raw:
        lhs_s, rhs_s = [s.strip() for s in raw.split("=", 1)]
        fl = safe_eval(lhs_s, (x_sym, y_sym))
        fr = safe_eval(rhs_s, (x_sym, y_sym))
        return X, Y, clip((fl(X, Y) - fr(X, Y)).astype(float)), f"{lhs_s} − {rhs_s}"

    expr_str = preprocess(raw)
    sym_expr = sp.sympify(expr_str, locals=SYMPY_LOCALS)
    if y_sym in sym_expr.free_symbols:
        f = sp.lambdify((x_sym, y_sym), sym_expr, modules=["numpy"])
        return X, Y, clip(f(X, Y).astype(float)), f"z = {raw}"
    else:
        f = sp.lambdify(x_sym, sym_expr, modules=["numpy"])
        z_line = clip(f(xs).astype(float))
        Z = np.tile(z_line, (len(ys), 1))
        return X, Y, Z, f"z = {raw}  (extruded along y)"


# ── main window ───────────────────────────────────────────────────────────────
class MathGrapher3D(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("3-D Math Expression Grapher")
        self.configure(bg=BG)
        self.geometry("1050x780")
        self.minsize(800, 620)
        self.resizable(True, True)
        self._build_ui()

    def _mini_entry(self, parent, default, width=6):
        e = tk.Entry(
            parent,
            font=("Segoe UI", 9),
            bg=ENTRY_BG,
            fg=LABEL_FG,
            relief="flat",
            width=width,
            insertbackground=ACCENT,
        )
        e.insert(0, default)
        e.pack(side="left", ipady=5, ipadx=4, padx=2)
        return e

    def _build_ui(self):
        # ── top control panel ─────────────────────────────────────────────────
        top = tk.Frame(self, bg=PANEL, padx=20, pady=14)
        top.pack(fill="x", padx=12, pady=(12, 0))

        tk.Label(
            top,
            text="📐  3-D Math Expression Grapher",
            font=("Segoe UI", 15, "bold"),
            bg=PANEL,
            fg=LABEL_FG,
        ).pack(anchor="w")
        tk.Label(
            top,
            text="Enter an expression in x and y  •  drag to rotate  •  scroll to zoom",
            font=("Segoe UI", 9),
            bg=PANEL,
            fg=HINT_FG,
        ).pack(anchor="w", pady=(2, 10))

        # expression row
        row1 = tk.Frame(top, bg=PANEL)
        row1.pack(fill="x")
        tk.Label(
            row1, text="f(x, y) =", font=("Segoe UI", 11, "bold"), bg=PANEL, fg=LABEL_FG
        ).pack(side="left", padx=(0, 8))
        self.entry = tk.Entry(
            row1,
            font=("Segoe UI", 12),
            bg=ENTRY_BG,
            fg=LABEL_FG,
            relief="flat",
            insertbackground=ACCENT,
        )
        self.entry.pack(
            side="left", fill="x", expand=True, ipady=7, ipadx=8, padx=(0, 12)
        )
        self.entry.insert(0, "sin(x)*cos(y)")
        self.entry.bind("<Return>", lambda _e: self._plot())
        tk.Button(
            row1,
            text="  Plot 3-D  ",
            font=("Segoe UI", 11, "bold"),
            bg=ACCENT,
            fg=BTN_TXT,
            relief="flat",
            cursor="hand2",
            activebackground="#357ABD",
            activeforeground=BTN_TXT,
            command=self._plot,
        ).pack(side="left", ipady=7, ipadx=14)

        # range + colormap row
        row2 = tk.Frame(top, bg=PANEL)
        row2.pack(anchor="w", pady=(10, 2))
        tk.Label(
            row2, text="x  from", font=("Segoe UI", 9), bg=PANEL, fg=LABEL_FG
        ).pack(side="left")
        self.x_min = self._mini_entry(row2, "-6")
        tk.Label(row2, text="to", font=("Segoe UI", 9), bg=PANEL, fg=LABEL_FG).pack(
            side="left", padx=(0, 2)
        )
        self.x_max = self._mini_entry(row2, "6")
        tk.Label(
            row2, text="     y  from", font=("Segoe UI", 9), bg=PANEL, fg=LABEL_FG
        ).pack(side="left")
        self.y_min = self._mini_entry(row2, "-6")
        tk.Label(row2, text="to", font=("Segoe UI", 9), bg=PANEL, fg=LABEL_FG).pack(
            side="left", padx=(0, 2)
        )
        self.y_max = self._mini_entry(row2, "6")
        tk.Label(
            row2, text="     Colormap:", font=("Segoe UI", 9), bg=PANEL, fg=LABEL_FG
        ).pack(side="left")
        self.cmap_var = tk.StringVar(value="viridis")
        cm = tk.OptionMenu(
            row2,
            self.cmap_var,
            "viridis",
            "plasma",
            "coolwarm",
            "inferno",
            "RdYlBu",
            "ocean",
            "spring",
            "turbo",
        )
        cm.config(
            font=("Segoe UI", 9),
            bg=ENTRY_BG,
            fg=LABEL_FG,
            relief="flat",
            highlightthickness=0,
            bd=0,
        )
        cm.pack(side="left", padx=(4, 0))
        tk.Label(
            row2,
            text="     e.g.  sin(x)*cos(y)  |  x**2+y**2  |  e**(-x**2-y**2)  |  x**2+y**2=9",
            font=("Segoe UI", 8),
            bg=PANEL,
            fg=HINT_FG,
        ).pack(side="left", padx=(12, 0))

        # ── figure: created ONCE, two fixed axes (3-D plot + colorbar) ────────
        # We use gridspec to give the 3-D plot a fixed fraction and colorbar a
        # narrow fixed column — this way the colorbar update never shifts the
        # main axes position.
        self.fig = plt.figure(facecolor=PANEL)
        from matplotlib.gridspec import GridSpec

        gs = GridSpec(
            1,
            2,
            figure=self.fig,
            width_ratios=[20, 1],  # plot : colorbar
            left=0.05,
            right=0.93,
            top=0.92,
            bottom=0.08,
            wspace=0.05,
        )

        self.ax = self.fig.add_subplot(gs[0, 0], projection="3d")
        self.cax = self.fig.add_subplot(gs[0, 1])  # dedicated colorbar axes
        self.ax.set_facecolor("#EEF4FB")

        canvas_outer = tk.Frame(self, bg=BG)
        canvas_outer.pack(fill="both", expand=True, padx=12, pady=(8, 0))

        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_outer)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # ── bottom bar: status + reset button ─────────────────────────────────
        bot = tk.Frame(self, bg=BG, padx=12, pady=6)
        bot.pack(fill="x")

        self.status = tk.Label(
            bot,
            text="Ready  —  type an expression and press Plot",
            font=("Segoe UI", 9),
            bg=BG,
            fg=HINT_FG,
            anchor="w",
        )
        self.status.pack(side="left", fill="x", expand=True)

        tk.Button(
            bot,
            text="⟳  Reset View",
            font=("Segoe UI", 9, "bold"),
            bg=RESET_BG,
            fg=RESET_FG,
            relief="flat",
            cursor="hand2",
            activebackground="#C5D8FC",
            activeforeground=RESET_FG,
            command=self._reset_view,
        ).pack(side="right", ipady=5, ipadx=12)

        # draw default
        self._plot()

    # ── reset view ────────────────────────────────────────────────────────────
    def _reset_view(self):
        self.ax.view_init(elev=DEFAULT_ELEV, azim=DEFAULT_AZIM)
        self.canvas.draw()

    # ── plot ──────────────────────────────────────────────────────────────────
    def _plot(self):
        raw = self.entry.get().strip()
        if not raw:
            return

        try:
            x_min = float(self.x_min.get())
            x_max = float(self.x_max.get())
            y_min = float(self.y_min.get())
            y_max = float(self.y_max.get())
            if x_min >= x_max or y_min >= y_max:
                raise ValueError("min must be less than max")
        except ValueError as ve:
            messagebox.showerror("Range Error", f"Invalid range values:\n{ve}")
            return

        try:
            X, Y, Z, title = build_surface(raw, x_min, x_max, y_min, y_max)
        except Exception as err:
            messagebox.showerror(
                "Parse Error",
                f"Could not understand the expression:\n{err}\n\n"
                "Use x and y as variables, e.g.  sin(x)*cos(y)",
            )
            self.status.config(text=f"Error: {err}")
            return

        # preserve current viewing angle
        try:
            elev = self.ax.elev
            azim = self.ax.azim
        except Exception:
            elev, azim = DEFAULT_ELEV, DEFAULT_AZIM

        # clear ONLY the 3-D axes content — never touch the figure itself
        self.ax.cla()
        self.ax.set_facecolor("#EEF4FB")

        surf = self.ax.plot_surface(
            X,
            Y,
            Z,
            cmap=self.cmap_var.get(),
            edgecolor="none",
            alpha=0.93,
            antialiased=True,
        )

        # update colorbar in its dedicated axes — no layout shift
        self.cax.cla()
        self.fig.colorbar(surf, cax=self.cax)
        self.cax.tick_params(labelsize=7)

        self.ax.set_xlabel("x", color=LABEL_FG, fontsize=9, labelpad=8)
        self.ax.set_ylabel("y", color=LABEL_FG, fontsize=9, labelpad=8)
        self.ax.set_zlabel("z", color=LABEL_FG, fontsize=9, labelpad=8)
        self.ax.set_title(title, color=LABEL_FG, fontsize=11, fontweight="bold", pad=14)
        self.ax.tick_params(labelsize=7, colors="#546E7A")
        self.ax.view_init(elev=elev, azim=azim)

        self.canvas.draw()
        self.status.config(
            text=f"Plotted: {title}   |   left-drag = rotate  •  scroll = zoom  •  right-drag = pan"
        )


# ── run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = MathGrapher3D()
    app.mainloop()
