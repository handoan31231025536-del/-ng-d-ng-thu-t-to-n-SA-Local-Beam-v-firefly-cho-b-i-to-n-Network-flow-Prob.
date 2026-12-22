"""
gui.py  --  THE WINDOW (PySide6)

Only draws the form and calls the algorithm files. No algorithm logic here.
Run:  python main.py
"""
import json

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QPlainTextEdit,
                               QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout,
                               QWidget)

from benchmark import benchmark
from exact import max_flow_value, solve_exact
from firefly import firefly
from generator import generate_network
from models import Network
from sa_beam import sa_local_beam

EXACT = "Exact (Edmonds-Karp)"
COLORS = {EXACT: "#1b7f5c", "SA + Local Beam": "#c9501c", "Firefly": "#6a4fb3"}


def spin(lo, hi, val, step=1):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setValue(val)
    w.setSingleStep(step)
    return w


def dspin(lo, hi, val, step=0.1):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setValue(val)
    w.setSingleStep(step)
    w.setDecimals(3)
    return w


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Maximum Network Flow - SA + Local Beam vs Firefly")
        self.resize(1280, 800)
        self.net = generate_network(15, 60, seed=2, max_cap=8, tight=False)
        self.results = {}
        self._build_ui()
        self._refresh_table()
        self.draw_graph()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        left = QVBoxLayout()
        h.addLayout(left, 0)

        # --- 1. graph / data ---
        g1 = QGroupBox("1. Do thi / du lieu")
        f1 = QFormLayout(g1)
        self.sp_n = spin(3, 40, 15)
        self.sp_m = spin(3, 400, 60)
        self.sp_seed = spin(0, 99999, 2)
        self.sp_cap = spin(1, 100, 8)
        self.ck_tight = QPushButton("Capacity chat: TAT")
        self.ck_tight.setCheckable(True)
        self.ck_tight.toggled.connect(
            lambda c: self.ck_tight.setText("Capacity chat: " + ("BAT" if c else "TAT")))
        for lbl, w in (("So dinh n", self.sp_n), ("So canh m", self.sp_m),
                       ("Seed", self.sp_seed), ("Capacity toi da", self.sp_cap)):
            f1.addRow(lbl, w)
        f1.addRow(self.ck_tight)
        row = QHBoxLayout()
        b = QPushButton("Sinh ngau nhien")
        b.clicked.connect(self.on_generate)
        b2 = QPushButton("Ap dung bang canh")
        b2.clicked.connect(self.on_apply_table)
        row.addWidget(b)
        row.addWidget(b2)
        f1.addRow(row)
        row = QHBoxLayout()
        b3 = QPushButton("Mo file JSON")
        b3.clicked.connect(self.on_load)
        b4 = QPushButton("Luu JSON")
        b4.clicked.connect(self.on_save)
        row.addWidget(b3)
        row.addWidget(b4)
        f1.addRow(row)
        left.addWidget(g1)

        # --- 2. SA + Local Beam parameters ---
        g2 = QGroupBox("2. SA + Local Beam")
        f2 = QFormLayout(g2)
        self.sa_beam = spin(1, 100, 8)
        self.sa_nbrs = spin(1, 100, 6)
        self.sa_iters = spin(10, 5000, 300, 10)
        self.sa_cool = dspin(0.5, 0.9999, 0.985, 0.005)
        self.k_paths = spin(5, 500, 40, 5)
        for lbl, w in (("Beam (so trang thai)", self.sa_beam),
                       ("Lang gieng / trang thai", self.sa_nbrs),
                       ("So vong lap", self.sa_iters),
                       ("He so lam nguoi", self.sa_cool),
                       ("K duong (cho ca 2 thuat toan)", self.k_paths)):
            f2.addRow(lbl, w)
        left.addWidget(g2)

        # --- 3. Firefly parameters ---
        g3 = QGroupBox("3. Firefly")
        f3 = QFormLayout(g3)
        self.ff_n = spin(3, 300, 30)
        self.ff_iters = spin(10, 5000, 250, 10)
        self.ff_alpha = dspin(0.0, 2.0, 0.6, 0.05)
        self.ff_beta = dspin(0.0, 3.0, 1.0, 0.1)
        self.ff_gamma = dspin(0.0, 10.0, 0.3, 0.05)
        for lbl, w in (("So con dom dom", self.ff_n), ("So vong lap", self.ff_iters),
                       ("alpha (ngau nhien)", self.ff_alpha),
                       ("beta0 (hap dan)", self.ff_beta),
                       ("gamma (hap thu anh sang)", self.ff_gamma)):
            f3.addRow(lbl, w)
        left.addWidget(g3)

        # --- 4. run ---
        g4 = QGroupBox("4. Chay")
        v4 = QVBoxLayout(g4)
        for text, fn in (("Chay Exact (Edmonds-Karp)", self.run_exact),
                         ("Chay SA + Local Beam", self.run_sa),
                         ("Chay Firefly", self.run_ff),
                         ("Chay ca 3 va so sanh", self.run_all)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            v4.addWidget(b)
        self.sp_runs = spin(2, 100, 10)
        r = QHBoxLayout()
        r.addWidget(QLabel("So lan chay benchmark:"))
        r.addWidget(self.sp_runs)
        v4.addLayout(r)
        b = QPushButton("Benchmark nhieu lan (thong ke)")
        b.clicked.connect(self.run_benchmark)
        v4.addWidget(b)
        b = QPushButton("Benchmark theo kich thuoc do thi")
        b.clicked.connect(self.run_scaling)
        v4.addWidget(b)
        left.addWidget(g4)
        left.addStretch(1)

        # --- right side: tabs ---
        self.tabs = QTabWidget()
        h.addWidget(self.tabs, 1)

        self.fig_graph = Figure(figsize=(6, 5))
        self.cv_graph = Canvas(self.fig_graph)
        self.tabs.addTab(self.cv_graph, "Do thi & luong")

        self.fig_conv = Figure(figsize=(6, 5))
        self.cv_conv = Canvas(self.fig_conv)
        self.tabs.addTab(self.cv_conv, "Hoi tu")

        self.fig_bench = Figure(figsize=(6, 5))
        self.cv_bench = Canvas(self.fig_bench)
        w = QWidget()
        lay = QVBoxLayout(w)
        self.tbl_res = QTableWidget(0, 7)
        self.tbl_res.setHorizontalHeaderLabels(
            ["Thuat toan", "Luong (cang lon cang tot)", "Hop le", "Thoi gian (s)",
             "So lan danh gia", "Gap vs Exact", "Ghi chu"])
        self.tbl_res.setMaximumHeight(200)
        lay.addWidget(self.tbl_res)
        lay.addWidget(self.cv_bench, 1)
        self.tabs.addTab(w, "So sanh")

        self.tbl_edges = QTableWidget(0, 4)
        self.tbl_edges.setHorizontalHeaderLabels(["#", "u", "v", "capacity"])
        self.tabs.addTab(self.tbl_edges, "Bang canh (sua duoc)")

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.tabs.addTab(self.log, "Nhat ky")

    # ------------------------------------------------------------ data
    def say(self, s):
        self.log.appendPlainText(s)

    def _refresh_table(self):
        e = self.net.edges
        self.tbl_edges.setRowCount(len(e))
        for i, (u, v, c) in enumerate(e):
            for j, val in enumerate((i, u, v, c)):
                it = QTableWidgetItem(str(val))
                if j == 0:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.tbl_edges.setItem(i, j, it)
        self.sp_n.setValue(self.net.n)
        self.sp_m.setValue(len(e))

    def on_generate(self):
        self.net = generate_network(
            self.sp_n.value(), self.sp_m.value(), seed=self.sp_seed.value(),
            max_cap=self.sp_cap.value(), tight=self.ck_tight.isChecked())
        self.results = {}
        self._refresh_table()
        self.draw_graph()
        self.say(f"Da sinh do thi: n={self.net.n}, m={len(self.net.edges)}, "
                 f"luong cuc dai that su = {max_flow_value(self.net)}")

    def on_apply_table(self):
        try:
            edges = []
            for r in range(self.tbl_edges.rowCount()):
                edges.append(tuple(int(self.tbl_edges.item(r, c).text()) for c in range(1, 4)))
            n = self.sp_n.value()
            for (u, v, c) in edges:
                if not (0 <= u < n and 0 <= v < n) or c < 0:
                    raise ValueError("dinh nam ngoai [0,n) hoac capacity am")
            net = Network(n, 0, n - 1, edges)
            if max_flow_value(net) == 0:
                raise ValueError("Khong co duong nao tu s (0) den t (n-1).")
            self.net = net
        except Exception as ex:
            QMessageBox.critical(self, "Loi bang canh", str(ex))
            return
        self.results = {}
        self._refresh_table()
        self.draw_graph()
        self.say("Da ap dung bang canh moi (nguon s=0, dich t=n-1).")

    def on_save(self):
        p, _ = QFileDialog.getSaveFileName(self, "Luu do thi", "network.json", "JSON (*.json)")
        if p:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self.net.to_dict(), f, indent=1)

    def on_load(self):
        p, _ = QFileDialog.getOpenFileName(self, "Mo do thi", "", "JSON (*.json)")
        if p:
            try:
                with open(p, encoding="utf-8") as f:
                    self.net = Network.from_dict(json.load(f))
            except Exception as ex:
                QMessageBox.critical(self, "Loi file", str(ex))
                return
            self.results = {}
            self._refresh_table()
            self.draw_graph()

    # ------------------------------------------------------- drawing the graph
    def _layout(self):
        n = self.net.n
        pos = np.zeros((n, 2))
        pos[self.net.s] = (-1.25, 0)   # source on the left
        pos[self.net.t] = (1.25, 0)    # target on the right
        others = [i for i in range(n) if i not in (self.net.s, self.net.t)]
        for k, i in enumerate(others):
            a = np.pi * (k + 1) / (len(others) + 1)
            pos[i] = (np.cos(np.pi - a) * 0.95,
                      (1 if k % 2 == 0 else -1) * np.sin(a) * 0.95)
        return pos

    def draw_graph(self, key=None):
        fig = self.fig_graph
        fig.clear()
        ax = fig.add_subplot(111)
        ax.set_axis_off()
        pos = self._layout()
        ef = self.results[key].edge_flow if key in self.results else None
        top = max(ef) if ef else 1
        for i, (u, v, c) in enumerate(self.net.edges):
            p, q = pos[u], pos[v]
            f = ef[i] if ef else 0
            over = ef is not None and f > c
            col = "#d62728" if over else ("#c9501c" if f > 0 else "#b8b8b8")
            ax.annotate("", xy=q, xytext=p, arrowprops=dict(
                arrowstyle="-|>", color=col, lw=1.0 + (1.6 * f / max(1, top) if ef else 0),
                shrinkA=11, shrinkB=11, connectionstyle="arc3,rad=0.08",
                alpha=0.9 if f else 0.55))
            mid = (p + q) / 2
            lab = f"{f}/{c}" if ef is not None else f"{c}"
            if ef is None or f > 0 or self.net.n <= 10:
                ax.text(mid[0], mid[1], lab, fontsize=6.5 if self.net.n > 10 else 8,
                        color=col if f else "#777", ha="center", va="center",
                        bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.8))
        for i in range(self.net.n):
            ax.scatter(*pos[i], s=420, c="#1b7f5c" if i == self.net.s else
                       ("#2860a8" if i == self.net.t else "#eeeeee"),
                       edgecolors="#444", zorder=3)
            ax.text(pos[i][0], pos[i][1], "s" if i == self.net.s else
                    ("t" if i == self.net.t else str(i)), ha="center", va="center",
                    zorder=4, color="white" if i in (self.net.s, self.net.t) else "black",
                    fontsize=9, fontweight="bold")
        title = (f"n={self.net.n}, m={len(self.net.edges)}   "
                 f"(nhan canh: luong/capacity)" if ef else
                 f"n={self.net.n}, m={len(self.net.edges)}   (nhan canh: capacity)")
        if key in self.results:
            r = self.results[key]
            title = f"{key}: luong s->t = {r.value:.0f}, hop le = {'co' if r.feasible else 'KHONG'}"
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.3, 1.3)
        self.cv_graph.draw()

    # ------------------------------------------------------- running algorithms
    def sa_kwargs(self):
        return dict(beam=self.sa_beam.value(), nbrs=self.sa_nbrs.value(),
                    iters=self.sa_iters.value(), cooling=self.sa_cool.value(),
                    K=self.k_paths.value())

    def ff_kwargs(self):
        return dict(n_fire=self.ff_n.value(), iters=self.ff_iters.value(),
                    alpha=self.ff_alpha.value(), beta0=self.ff_beta.value(),
                    gamma=self.ff_gamma.value(), K=self.k_paths.value())

    def _busy(self, on):
        if on:
            QApplication.setOverrideCursor(Qt.WaitCursor)
        else:
            QApplication.restoreOverrideCursor()
        QApplication.processEvents()

    def _store(self, res):
        self.results[res.name] = res
        self.say(f"[{res.name}] luong={res.value:.0f} hop le={res.feasible} "
                 f"t={res.time:.3f}s evals={res.evals} {res.extra}")

    def run_exact(self):
        self._store(solve_exact(self.net))
        self.after_run(EXACT)

    def run_sa(self):
        self._busy(True)
        try:
            self._store(sa_local_beam(self.net, **self.sa_kwargs()))
        finally:
            self._busy(False)
        self.after_run("SA + Local Beam")

    def run_ff(self):
        self._busy(True)
        try:
            self._store(firefly(self.net, **self.ff_kwargs()))
        finally:
            self._busy(False)
        self.after_run("Firefly")

    def run_all(self):
        self._busy(True)
        try:
            self._store(solve_exact(self.net))
            self._store(sa_local_beam(self.net, **self.sa_kwargs()))
            self._store(firefly(self.net, **self.ff_kwargs()))
        finally:
            self._busy(False)
        self.after_run("SA + Local Beam")
        self.tabs.setCurrentIndex(2)

    def after_run(self, key):
        self.draw_graph(key)
        self.draw_convergence()
        self.fill_result_table()

    def draw_convergence(self):
        fig = self.fig_conv
        fig.clear()
        ax = fig.add_subplot(111)
        for name, r in self.results.items():
            if name == EXACT:
                continue
            ax.plot(r.history, label=name, color=COLORS[name], lw=1.8)
        if EXACT in self.results:
            ax.axhline(self.results[EXACT].value, color=COLORS[EXACT], ls="--",
                       label="Luong cuc dai (Exact)")
        ax.set_xlabel("Vong lap")
        ax.set_ylabel("Luong tot nhat (da tru phat qua tai)")
        ax.set_title("Duong hoi tu (cang cao cang tot)")
        ax.grid(alpha=0.3)
        ax.legend()
        self.cv_conv.draw()

    def fill_result_table(self):
        ex = self.results.get(EXACT)
        self.tbl_res.setRowCount(len(self.results))
        for i, (name, r) in enumerate(self.results.items()):
            gap = ("" if not ex or not r.feasible
                   else f"{(ex.value - r.value) / max(ex.value, 1) * 100:.2f}%")
            vals = [name, f"{r.value:.0f}", "co" if r.feasible else "KHONG",
                    f"{r.time:.4f}", str(r.evals), gap, r.extra]
            for j, v in enumerate(vals):
                self.tbl_res.setItem(i, j, QTableWidgetItem(v))
        self.tbl_res.resizeColumnsToContents()

    # ------------------------------------------------------------ benchmark
    def run_benchmark(self):
        self._busy(True)
        try:
            ex, rows = benchmark(self.net, runs=self.sp_runs.value(),
                                 sa_params=self.sa_kwargs(), ff_params=self.ff_kwargs())
        finally:
            self._busy(False)
        self.say(f"=== Benchmark {self.sp_runs.value()} lan, luong cuc dai = {ex.value:.0f} ===")
        for r in rows:
            self.say("{name:20s} best={best:.0f} mean={mean:.1f} std={std:.1f} gap={gap:.2f}% "
                     "dat_cuc_dai={hit:.0f}% hop_le={feasible:.0f}% t={time:.3f}s".format(**r))
        fig = self.fig_bench
        fig.clear()
        a1, a2 = fig.add_subplot(121), fig.add_subplot(122)
        names = [r["name"] for r in rows]
        cols = [COLORS[n] for n in names]
        short = ["Exact", "SA+LB", "Firefly"]
        a1.bar(short, [r["mean"] for r in rows], yerr=[r["std"] for r in rows],
               color=cols, capsize=4)
        a1.set_title("Luong TB +- std (cao = tot)", fontsize=9)
        a2.bar(short, [r["time"] for r in rows], color=cols)
        a2.set_title("Thoi gian TB (s)", fontsize=9)
        fig.tight_layout()
        self.cv_bench.draw()
        self.tbl_res.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [r["name"], f"{r['mean']:.1f} (best {r['best']:.0f})",
                    f"{r['feasible']:.0f}%", f"{r['time']:.4f}", "-",
                    f"{r['gap']:.2f}%", f"dat cuc dai {r['hit']:.0f}% lan, std={r['std']:.1f}"]
            for j, v in enumerate(vals):
                self.tbl_res.setItem(i, j, QTableWidgetItem(v))
        self.tbl_res.resizeColumnsToContents()
        self.tabs.setCurrentIndex(2)

    def run_scaling(self):
        """Compare the algorithms on several graph sizes."""
        sizes = [(6, 12), (10, 30), (15, 50), (20, 80)]
        runs = max(2, min(5, self.sp_runs.value()))
        labels, gaps_sa, gaps_ff, t_sa, t_ff = [], [], [], [], []
        self._busy(True)
        try:
            for (n, m) in sizes:
                net = generate_network(n, m, seed=self.sp_seed.value(),
                                       max_cap=self.sp_cap.value(),
                                       tight=self.ck_tight.isChecked())
                ex, rows = benchmark(net, runs=runs, sa_params=self.sa_kwargs(),
                                     ff_params=self.ff_kwargs())
                labels.append(f"n={n}\nm={len(net.edges)}\nmax={ex.value:.0f}")
                gaps_sa.append(np.nan_to_num(rows[1]["gap"]))
                gaps_ff.append(np.nan_to_num(rows[2]["gap"]))
                t_sa.append(rows[1]["time"])
                t_ff.append(rows[2]["time"])
                self.say(f"n={n} m={m}: max={ex.value:.0f} | "
                         f"SA+LB gap={rows[1]['gap']:.2f}% valid={rows[1]['feasible']:.0f}% | "
                         f"Firefly gap={rows[2]['gap']:.2f}% valid={rows[2]['feasible']:.0f}%")
        finally:
            self._busy(False)
        fig = self.fig_bench
        fig.clear()
        a1, a2 = fig.add_subplot(121), fig.add_subplot(122)
        x = np.arange(len(labels))
        a1.bar(x - 0.2, gaps_sa, 0.4, label="SA + Local Beam", color=COLORS["SA + Local Beam"])
        a1.bar(x + 0.2, gaps_ff, 0.4, label="Firefly", color=COLORS["Firefly"])
        a1.set_xticks(x)
        a1.set_xticklabels(labels, fontsize=7)
        a1.set_title("Gap duoi cuc dai (%), thap = tot", fontsize=9)
        a1.legend()
        a2.bar(x - 0.2, t_sa, 0.4, color=COLORS["SA + Local Beam"])
        a2.bar(x + 0.2, t_ff, 0.4, color=COLORS["Firefly"])
        a2.set_xticks(x)
        a2.set_xticklabels(labels, fontsize=7)
        a2.set_title("Thoi gian TB (s)", fontsize=9)
        fig.tight_layout()
        self.cv_bench.draw()
        self.tabs.setCurrentIndex(2)
