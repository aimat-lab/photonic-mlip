"""When does the NPU beat one CPU core? A cost model of one MD step of a cosine student, calibrated on measured CPU
times (scripts/step_compare.py output) and on CPU microbenchmarks run here (float32 matmul rate, cos + sin), with the
NPU described by two numbers: the fixed time per call t_c and the effective throughput R (MAC/s).

One trajectory, N atoms (n_k of element k), descriptor width D, projection to K, h cosines:
  CPU:              T_cpu  = N tau_rest + 2 N D K / R_cpu + 2 N K h / R_cpu + N h tau_trig
  NPU, placement A  (today: W and W^T on the NPU; projection, cos/sin and the rest on the host):
                    T_npu  = N tau_rest + 2 N D K / R_cpu + N h tau_trig + n_calls t_c + 2 N K h / R
  NPU, placement H  (the dense head on the NPU, chained: P, W, cos/sin, W^T, P^T; the host keeps neighbor list,
                    descriptor, Jacobian, core and integrator):
                    T_npu  = N tau_rest + n_calls t_c + (2 N D K + 2 N K h) / R
  n_calls = 2 per element (one forward and one backward call each).
  NPU, placement F  (full matrix offload as run on today's NPU: every dense product P, W, W^T, P^T is a call of its
                    own, cos/sin on the host):
                    T_npu  = N tau_rest + N h tau_trig + n_calls t_c + (2 N D K + 2 N K h) / R,  n_calls = 4 per element
  NPU, placement N  (perspective: the whole network on the NPU, including the periodic nonlinearity (cos, and sin as a
                    phase-shifted cos) and the elementwise product, which today's NPU offers as separate operations; one
                    call for the forward and one for the backward pass per element, intermediates kept on the NPU; the
                    host keeps neighbor list, descriptor, its derivative and the chain rule, core and integrator):
                    T_npu  = N tau_rest + n_calls t_c + (2 N D K + 2 N K h + nonlinear and elementwise ops) / R,
                    n_calls = 2 per element; each cos, sin and elementwise product counted as one MAC
Two cosine layers (--h2 > 0; E = a.cos(W2 cos(W y + b) + b2) + a1.cos(W y + b)): the CPU adds 2 N h h2 MAC,
N h2 cos + sin and the elementwise product of the backward pass (N h multiply-adds); placement A puts W, W2 and both transposes on the NPU (4 calls per element); placement H chains the
forward pass (P, W, cos, W2, cos, with sin of the first layer as a second output) and the backward pass in two parts,
because the force needs the elementwise product (W2^T (a sin z2) + a1) * sin z1 of two data-dependent vectors, which a
fixed-weight photonic matmul cannot form: W2^T on the NPU, the product on the host (N h multiply-adds), W^T and P^T on
the NPU (3 calls per element); placement F makes every product a call of its own (P, W, W2 forward, W2^T, W^T, P^T
backward: 6 calls per element) with cos/sin and the elementwise product on the host. A committee of M members shares descriptor and projection; their first layers stack
into one W of M h rows, their second layers are M separate h2 x h blocks (counted as M h h2 MAC, i.e. the NPU is
assumed to run the blocks without the zero blocks).
tau_rest is the measured host part per atom (optimized CPU path, step_compare2.py; or, for step_compare.py
output, the measured step minus its matmuls and cos/sin). Break-even: T_npu = T_cpu, so
  R* = MAC_npu / (T_cpu - T_host - n_calls t_c)  and, for R -> inf, t_c* = (T_cpu - T_host) / n_calls;
speed-up ceiling (R -> inf, t_c -> 0): T_cpu / T_host. The fp32 CPU baseline is the one at equal accuracy.
Usage: python scripts/breakeven.py results/mlip/step_compare/step_compare_*.json --out results/mlip/breakeven
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

NPU_TODAY = dict(t_c=12.6e-3, R=0.5e9)  # measured, cluster path A the project notes
NPU_MARKS = [("today", 0.5e9, 12.6e-3, (7, 2), "left"), ("driver without\nthe 5 ms sleeps", 0.5e9, 2.5e-3, (7, -3), "left"),
             ("and 12×\nthroughput", 6e9, 2.5e-3, (0, 14), "center")]


def best_time(fn, reps=7, inner=3):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        for _ in range(inner):
            fn()
        ts.append((time.perf_counter() - t) / inner)
    return min(ts)


def measure(rows_grid, shapes):
    """float32 matmul rate (MAC/s) per (rows, shape), forward x @ A and backward g @ A^T together, and cos + sin time
    per element."""
    rng = np.random.default_rng(0)
    rate = {}
    for name, (a, b) in shapes.items():
        A = rng.standard_normal((a, b)).astype(np.float32)
        At = np.ascontiguousarray(A.T)
        for n in rows_grid:
            x = rng.standard_normal((n, a)).astype(np.float32)
            g = rng.standard_normal((n, b)).astype(np.float32)
            t = best_time(lambda: (x @ A, g @ At))
            rate[f"{name}:{n}"] = 2 * n * a * b / t
    z = rng.uniform(-30, 30, (256, 1024)).astype(np.float32)
    trig = best_time(lambda: (np.cos(z), np.sin(z))) / z.size
    g, c = rng.standard_normal((2, 256, 1024)).astype(np.float32)
    mul = best_time(lambda: np.multiply(g + c[0], z, out=g)) / z.size
    return dict(rate=rate, trig=trig, mul=mul, rows=list(rows_grid), shapes={k: list(v) for k, v in shapes.items()},
                cpu=platform.processor() or platform.machine())


class Rates:
    def __init__(self, m):
        self.m = m
        self.rows = np.array(m["rows"], float)

    def __call__(self, name, n):
        """matmul rate for `n` rows (log-interpolated; constant outside the measured range)"""
        r = np.array([self.m["rate"][f"{name}:{int(k)}"] for k in self.rows])
        return float(np.interp(np.log(max(n, 1)), np.log(self.rows), r))


class Case:
    """One system and model on the CPU and on the NPU (placement "A", "H", "F" or "N")."""

    def __init__(self, label, N, frac, D, K, h, tau_rest, rates, proj_shape, net_shape, h2=0, M=1):
        self.label, self.N, self.frac, self.D, self.K, self.h = label, N, np.asarray(frac, float), D, K, h
        self.tau_rest, self.rates, self.ps, self.ns, self.h2, self.M = tau_rest, rates, proj_shape, net_shape, h2, M

    def parts(self):
        n = self.N * self.frac
        n = n[n > 0]
        M, h, h2 = self.M, self.h, self.h2
        proj = sum(2 * k * self.D * self.K / self.rates(self.ps, k) for k in n)
        net = M * sum(2 * k * self.K * h / self.rates(self.ns, k) for k in n)
        if h2:
            net += M * sum(2 * k * h * h2 / self.rates("W2", k) for k in n)
        trig = self.N * M * (h + h2) * self.rates.m["trig"]
        mac = 2 * self.N * M * (self.K * h + h * h2)
        return dict(rest=self.N * self.tau_rest, proj=proj, net=net, trig=trig,
                    mul=self.N * M * h * self.rates.m["mul"] if h2 else 0.0,
                    n_calls_A=(4 if h2 else 2) * len(n), n_calls_H=(3 if h2 else 2) * len(n),
                    n_calls_F=(6 if h2 else 4) * len(n), n_calls_N=2 * len(n),
                    mac_A=mac, mac_H=mac + 2 * self.N * self.K * self.D, mac_F=mac + 2 * self.N * self.K * self.D,
                    mac_N=mac + 2 * self.N * self.K * self.D + self.N * M * (2 * (h + h2) + (h if h2 else 0)))

    def T_cpu(self):
        """CPU-only step: host part, dense products, cos/sin and (two layers) the elementwise product of the backward
        pass (added 2026-11-26; before, the CPU baseline left it out although the NPU placements paid it on the host)"""
        p = self.parts()
        return p["rest"] + p["proj"] + p["net"] + p["trig"] + p["mul"]

    def host(self, place):
        p = self.parts()
        if place == "N":
            return p["rest"]
        return p["rest"] + p["mul"] + {"A": p["proj"] + p["trig"], "F": p["trig"], "H": 0.0}[place]

    def T_npu(self, place, R, t_c):
        p = self.parts()
        return self.host(place) + p[f"n_calls_{place}"] * t_c + p[f"mac_{place}"] / R

    def margin(self, place):
        return self.T_cpu() - self.host(place)

    def R_star(self, place, t_c):
        p = self.parts()
        m = self.margin(place) - p[f"n_calls_{place}"] * t_c
        return p[f"mac_{place}"] / m if m > 0 else np.inf

    def tc_star(self, place, R=np.inf):
        p = self.parts()
        return (self.margin(place) - p[f"mac_{place}"] / R) / p[f"n_calls_{place}"]

    def ceiling(self, place):
        return self.T_cpu() / self.host(place)

    def scaled(self, label, N=None, h=None, M=None):
        return Case(label, N or self.N, self.frac, self.D, self.K, h or self.h, self.tau_rest, self.rates, self.ps,
                    self.ns, self.h2, M or self.M)


HOST_PARTS = ("neighbor list", "density", "power spectrum", "power spectrum backward", "density backward + core")


def cases_from(step, rates, h2=0, set_K=None):
    """Cases for the measured systems. With per-part times (step_compare2.py, the optimized CPU path), tau_rest is the
    measured host part (neighbor list, descriptor, its backward, core) per atom, and the dense head is the ideal-BLAS
    time from the microbenchmark: the CPU baseline is then at most as slow as measured (conservative for the NPU).
    Without them (step_compare.py), tau_rest = measured step - modeled matmuls - cos/sin, per atom."""
    out = {}
    for s in step:
        T = s["T"]
        frac = np.array(s["rows"], float) / s["N"]
        proj_shape = "P1524" if s["D"] > 1000 else "P402"
        K = next((k for pre, k in (set_K or {}).items() if s["name"].startswith(pre)), s["K"])  # the student's K
        c = Case(s["name"], s["N"], frac, s["D"], K, s["h"], 0.0, rates, proj_shape, "W")
        p = c.parts()
        if "T_parts" in s:
            rest = sum(s["T_parts"][k] for k in HOST_PARTS) * 1e-3
        else:
            rest = T["full step (FastStudent)"] * 1e-3 - p["proj"] - p["net"] - p["trig"]
        c.h2 = h2  # the host part does not depend on the dense head
        c.tau_rest = rest / s["N"]
        c.measured = T["full step (FastStudent)"] * 1e-3
        out[s["name"]] = c
    return out


def plot(cases, extra, rates, out, h2=0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    COL = {"cluster": "#2a78d6", "argyrodite x1": "#eb6834", "argyrodite x8": "#1baf7a", "argyrodite x64": "#eda100",
           "cluster M8": "#e87ba4", "argyrodite x64 M8": "#008300"}
    NAME = {"cluster": "H$^+$(H$_2$O)$_{21}$, 64 atoms", "argyrodite x1": "Li$_6$PS$_5$Cl, 52 atoms",
            "argyrodite x8": "Li$_6$PS$_5$Cl, 416 atoms", "argyrodite x64": "Li$_6$PS$_5$Cl, 3328 atoms (model)",
            "cluster M8": "H$^+$(H$_2$O)$_{21}$, committee of 8",
            "argyrodite x64 M8": "Li$_6$PS$_5$Cl, 3328 atoms, committee of 8 (model)"}
    cases = {**cases, "argyrodite x64": cases["argyrodite x8"].scaled("argyrodite x64", N=3328),
             "cluster M8": cases["cluster"].scaled("cluster M8", M=8),
             "argyrodite x64 M8": cases["argyrodite x8"].scaled("argyrodite x64 M8", N=3328, M=8)}
    LS = {"A": "-", "H": (0, (4, 2))}
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.linewidth": 0.8, "font.family": "DejaVu Sans"})
    fig, axs = plt.subplots(2, 2, figsize=(9.2, 7.8), gridspec_kw=dict(hspace=0.3, wspace=0.28))
    (a, b), (c, d) = axs
    for ax in axs.flat:
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xscale("log")
        ax.set_yscale("log")
    R = np.logspace(8, 12.5, 400)
    R_cpu = rates("W", 4096)

    # (a) break-even map
    for key, cs in cases.items():
        if key not in COL:
            continue
        for place in ("A", "H"):
            tc = np.array([cs.tc_star(place, r) for r in R])
            ok = tc > 0
            a.plot(R[ok] / 1e9, tc[ok] * 1e3, color=COL[key], ls=LS[place], lw=1.6)
    for lab, r, t, off, ha in NPU_MARKS:
        a.plot(r / 1e9, t * 1e3, marker="*" if lab == "today" else "o", ms=10 if lab == "today" else 6,
               color=INK, mec="white", mew=1.2, zorder=5, ls="none")
        a.annotate(lab, (r / 1e9, t * 1e3), textcoords="offset points", xytext=off, fontsize=7.5, color=INK2,
                   va="center", ha=ha)
    a.axvline(R_cpu / 1e9, color=MUTED, lw=0.9, ls=":")
    a.annotate("one CPU core's\nmatmul rate", (R_cpu / 1e9, 3e-3), textcoords="offset points", xytext=(5, 0),
               fontsize=7.5, color=INK2, va="center")
    a.set_xlim(0.1, 3000)
    a.set_ylim(1e-3, 100)
    a.set_xlabel("NPU throughput R (GMAC/s)")
    a.set_ylabel("NPU time per call $t_c$ (ms)")

    # (b) speed-up vs throughput, t_c -> 0
    for key, cs in cases.items():
        if key not in COL:
            continue
        for place in ("A", "H"):
            S = cs.T_cpu() / np.array([cs.T_npu(place, r, 0.0) for r in R])
            b.plot(R / 1e9, S, color=COL[key], ls=LS[place], lw=1.6)
    b.axhline(1, color=INK2, lw=0.9)
    b.axvline(R_cpu / 1e9, color=MUTED, lw=0.9, ls=":")
    b.set_xlim(0.1, 3000)
    b.set_ylim(3e-3, 30)
    b.set_xlabel("NPU throughput R (GMAC/s)")
    b.set_ylabel("speed-up over one CPU core")
    b.annotate("break-even", (0.12, 1), textcoords="offset points", xytext=(0, 3), fontsize=7.5, color=INK2)

    # (c) required throughput vs system size, placement H
    Ns = np.logspace(np.log10(30), 5, 200)
    for key, base in (("cluster", cases["cluster"]), ("argyrodite x8", cases["argyrodite x8"])):
        for t_c, ls in ((0.1e-3, "-"), (2.5e-3, "-.")):
            Rs = np.array([base.scaled("", N=int(n)).R_star("H", t_c) for n in Ns])
            c.plot(Ns, Rs / 1e9, color=COL[key], ls=ls, lw=1.6)
    for key in ("cluster", "argyrodite x1", "argyrodite x8"):
        cs = cases[key]
        c.plot(cs.N, cs.R_star("H", 0.1e-3) / 1e9, "o", color=COL[key], ms=5, mec="white", mew=1)
    c.axhline(R_cpu / 1e9, color=MUTED, lw=0.9, ls=":")
    c.set_ylim(10, 3000)
    c.set_xlabel("atoms per MD step N")
    c.set_ylabel("NPU throughput for break-even (GMAC/s)")
    c.annotate("$t_c$ = 0.1 ms", (40, 160), fontsize=7.5, color=INK2, ha="left")
    c.annotate("$t_c$ = 2.5 ms", (1.1e3, 700), fontsize=7.5, color=INK2, ha="left")
    c.annotate("one CPU core's\nmatmul rate", (1e5, R_cpu / 1e9), textcoords="offset points", xytext=(-2, 3),
               fontsize=7.5, color=INK2, ha="right", va="bottom")

    # (d) speed-up ceiling vs committee size: M members of the student's width (h = 1024 each) on one shared
    # descriptor and projection, stacked into one W of M h rows (a single wider network gave no accuracy gain)
    Ms = np.logspace(0, np.log10(32), 100)
    top = 1.0
    for key, base in (("cluster", cases["cluster"]), ("argyrodite x8", cases["argyrodite x8"])):
        for place in ("A", "H"):
            ys = [base.scaled("", M=M).ceiling(place) for M in Ms]
            top = max(top, max(ys))
            d.plot(Ms, ys, color=COL[key], ls=LS[place], lw=1.6)
    d.axvline(8, color=MUTED, lw=0.9, ls=":")
    d.annotate("M = 8, as trained in\neach active-learning round", (8, 0.6 * 10 ** np.ceil(np.log10(top * 1.2))),
               textcoords="offset points", xytext=(-4, 0), fontsize=7.5, color=INK2, va="center", ha="right")
    d.set_xticks([1, 2, 4, 8, 16, 32], labels=["1", "2", "4", "8", "16", "32"])
    d.minorticks_off()
    d.set_xlim(1, 32)
    d.set_xlabel(f"committee size M ({base.h}{f' + {h2}' if h2 else ''} cosines per member)")
    d.set_ylabel("speed-up ceiling (R → ∞, $t_c$ → 0)")
    d.set_ylim(1, 10 ** np.ceil(np.log10(top * 1.2)))
    for ax, letter in zip(axs.flat, "abcd"):  # panel letters only; what each panel shows goes in the caption
        ax.text(-0.14, 1.02, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK, va="bottom")

    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=COL[k], lw=2, label=NAME[k]) for k in COL]
    if h2:
        handles += [Line2D([], [], color=INK2, lw=1.6, ls=LS["A"], label="A: W, W$_2$ and transposes on the NPU"),
                    Line2D([], [], color=INK2, lw=1.6, ls=LS["H"],
                           label="H: dense head on the NPU (host: one elementwise product)")]
    else:
        handles += [Line2D([], [], color=INK2, lw=1.6, ls=LS["A"], label="A: W, W$^T$ on the NPU (today)"),
                    Line2D([], [], color=INK2, lw=1.6, ls=LS["H"], label="H: whole dense head on the NPU")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.8,
               bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(bottom=0.155, top=0.96, left=0.08, right=0.98)
    fig.savefig(out, dpi=200)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", help="scripts/step_compare.py output (same CPU as this run)")
    ap.add_argument("--rates", help="microbenchmark JSON from an earlier run (default: measure here; shapes or the "
                                    "elementwise-product time it lacks are measured here and added)")
    ap.add_argument("--h2", type=int, default=0, help="width of a second cosine layer (0: one layer)")
    ap.add_argument("--set-K", nargs="*", default=[], metavar="PREFIX=K",
                    help="projection width of the student for the cases whose name starts with PREFIX (the host part "
                         "does not depend on K), e.g. argyrodite=512 for the electrolyte student of the paper")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    step = json.loads(pathlib.Path(args.step).read_text())
    grid = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    shapes = {"W": (256, 1024), "P402": (402, 256), "P1524": (1524, 256)}
    if args.h2:
        shapes["W2"] = (1024, args.h2)
    if args.rates:
        m = json.loads(pathlib.Path(args.rates).read_text())
        missing = {k: v for k, v in shapes.items() if k not in m["shapes"]}
        if missing or (args.h2 and "mul" not in m):
            extra_m = measure(m["rows"], missing)
            m["rate"].update(extra_m["rate"])
            m["shapes"].update(extra_m["shapes"])
            m.setdefault("mul", extra_m["mul"])
            m["added_on"] = extra_m["cpu"]
            (out / "rates.json").write_text(json.dumps(m, indent=1))
    else:
        m = measure(grid, shapes)
        (out / "rates.json").write_text(json.dumps(m, indent=1))
    m.setdefault("mul", 0.0)
    rates = Rates(m)
    print(f"CPU ({m['cpu']}): matmul " + ", ".join(f"{k} {v / 1e9:.0f}" for k, v in m["rate"].items()
                                                 if k.endswith((":16", ":64", ":256", ":4096"))) + " GMAC/s; "
          f"cos+sin {m['trig'] * 1e9:.2f} ns per element")
    cases = cases_from(step, rates, args.h2, {a.split("=")[0]: int(a.split("=")[1]) for a in args.set_K})
    cl, a8 = cases["cluster"], cases["argyrodite x8"]
    extra = {"bulk-like water, 1536 atoms (cluster per-atom costs)": cl.scaled("water1536", N=1536),
             "cluster, committee of 8": cl.scaled("cluster M8", M=8),
             "argyrodite 3328 atoms": a8.scaled("argy3328", N=3328),
             "argyrodite 3328, committee of 8": a8.scaled("argy3328 M8", N=3328, M=8),
             "argyrodite 416, h 2048": a8.scaled("argy h2048", h=2048),
             "argyrodite 416, committee of 8": a8.scaled("argy M8", M=8)}
    rows = []
    hdr = (f"{'case':48s} {'T_cpu':>7s} {'model':>7s} | {'pl':2s} {'host':>7s} {'ceil':>5s} {'R*(0)':>6s} "
           f"{'R*(.1ms)':>8s} {'R*(2.5)':>7s} {'tc*(inf)':>8s} {'S today':>8s}")
    print(hdr)
    for lab, cs in list(cases.items()) + list(extra.items()):
        for place in ("A", "H", "F", "N"):
            r = dict(case=lab, place=place, N=cs.N, h=cs.h, h2=cs.h2, M=cs.M, D=cs.D, T_cpu_ms=cs.T_cpu() * 1e3,
                     measured_ms=getattr(cs, "measured", np.nan) * 1e3, host_ms=cs.host(place) * 1e3,
                     ceiling=cs.ceiling(place), R0=cs.R_star(place, 0.0) / 1e9, R01=cs.R_star(place, 1e-4) / 1e9,
                     R25=cs.R_star(place, 2.5e-3) / 1e9, tc_inf_ms=cs.tc_star(place) * 1e3,
                     S_today=cs.T_cpu() / cs.T_npu(place, NPU_TODAY["R"], NPU_TODAY["t_c"]),
                     parts_ms={k: v * 1e3 if isinstance(v, float) else v for k, v in cs.parts().items()})
            rows.append(r)
            print(f"{lab[:48]:48s} {r['T_cpu_ms']:7.2f} {r['measured_ms']:7.2f} | {place:2s} {r['host_ms']:7.2f} "
                  f"{r['ceiling']:5.2f} {r['R0']:6.0f} {r['R01']:8.0f} {r['R25']:7.0f} {r['tc_inf_ms']:8.3f} "
                  f"{r['S_today']:8.4f}")
    (out / "breakeven.json").write_text(json.dumps(dict(rates=m, npu_today=NPU_TODAY, rows=rows), indent=1))
    plot(cases, extra, rates, out / "breakeven.png", args.h2)


if __name__ == "__main__":
    main()
