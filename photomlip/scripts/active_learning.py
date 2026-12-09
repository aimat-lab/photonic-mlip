"""Active-learning (on-policy distillation) rounds on one node, for either system.

Round r:
  1. train a committee of students (different seeds) on the base data plus all frames labelled in rounds < r;
  2. student MD with each member (the protocols in the config), started from equilibrated structures;
  3. stability check of every trajectory (contacts below --dmin), and its structure against the teacher's
     (scripts/observables.py);
  4. query by committee: per trajectory the frames where the members disagree most, plus a few random ones;
  5. teacher labels for them (frames with teacher forces above fmax are skipped);
  6. on-policy error: the committee on the frames its own MD visited, before anyone trained on them;
  7. a summary (summary.json and one printed block) per round.
The config (JSON) and this script are re-read at the start of every round, so settings can be changed between
rounds, and steps whose outputs exist are skipped (a cancelled job can be resubmitted). All work is pinned to the
node's cores; with "gpus" in the config, training and labelling also use the node's GPUs.
Usage: python scripts/active_learning.py scripts/al/cluster.json --rounds 5
"""

import argparse
import glob
import json
import os
import pathlib
import subprocess
import sys
import time

PY = [sys.executable]


def run_pinned(jobs, cores):
    """jobs: list of (cmd, n_cores, log path or None). Runs them with at most len(cores) cores busy; returns codes."""
    free, running, codes, queue = list(cores), [], {}, list(enumerate(jobs))
    while queue or running:
        while queue and len(free) >= min(queue[0][1][1], len(cores)):
            k, (cmd, n, log) = queue.pop(0)
            mine, free = free[:n], free[n:]
            env = {**os.environ, "OMP_NUM_THREADS": str(n), "MKL_NUM_THREADS": str(n)}
            out = open(log, "w") if log else subprocess.DEVNULL
            p = subprocess.Popen(["taskset", "-c", ",".join(map(str, mine))] + cmd, env=env, stdout=out,
                                 stderr=subprocess.STDOUT)
            running.append((k, p, mine, out))
        time.sleep(2)
        for item in list(running):
            k, p, mine, out = item
            if p.poll() is not None:
                codes[k] = p.returncode
                free += mine
                running.remove(item)
                if out is not subprocess.DEVNULL:
                    out.close()
    return [codes[k] for k in range(len(jobs))]


def labelled_so_far(work, r):
    return sorted(f for q in range(r) for f in glob.glob(str(work / f"r{q:02d}" / "lab" / "*.extxyz")))


def one_round(cfg, r, cores):
    work = pathlib.Path(cfg["workdir"])
    rd = work / f"r{r:02d}"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "config.json").write_text(json.dumps(cfg, indent=1))
    summary = {"round": r, "t_start": time.strftime("%Y-%m-%d %H:%M")}
    M, tpm = cfg["committee"], cfg["threads"]
    gpus = cfg.get("gpus", 0)  # > 0: training and teacher labels on GPUs (round robin), student MD on the CPU cores

    # 1. committee
    t = cfg["train"]
    extra = labelled_so_far(work, r)
    summary["n_onpolicy_files"] = len(extra)
    margs = t.get("member_args", [])  # optional per-member arguments after "args" (e.g. a committee of mixed widths)
    jobs = []
    for m in range(M):
        out = rd / f"m{m}"
        if (out / "result.json").exists():
            continue
        cmd = PY + ["-m", "photomlip.train", "--data", *t["data"], "--holdout", *t["holdout"],
                    "--train-only", *t.get("train_only", []), *extra, *t["args"],
                    *(margs[m] if m < len(margs) else []), "--threads", str(tpm),
                    "--seed", str(m), "--out", str(out)] + (["--device", f"cuda:{m % gpus}"] if gpus else [])
        jobs.append((cmd, tpm, rd / f"train_m{m}.log"))
    run_pinned(jobs, cores)
    members = [rd / f"m{m}" for m in range(M) if (rd / f"m{m}" / "result.json").exists()]
    if len(members) < 2:
        raise SystemExit(f"round {r}: only {len(members)} committee members trained")
    hold = {}
    for m in members:
        res = json.loads((m / "result.json").read_text())
        h = res["holdout"]
        n = sum(v["n"] for v in h.values())
        hold[m.name] = dict(n_train=res["n"]["train"], K=res["args"]["K"], h=res["args"]["h"],
                            E=sum(v["E_rmse"] ** 2 * v["n"] for v in h.values()) / n if n else None,
                            F=sum(v["F_rmse"] ** 2 * v["n"] for v in h.values()) / n if n else None)
        for k in ("E", "F"):
            hold[m.name][k] = hold[m.name][k] ** 0.5 if hold[m.name][k] is not None else None
    summary["holdout"] = hold
    models = [str(m / "model.pt") for m in members]

    # 2. student MD
    md = cfg["md"]
    mdir = rd / "md"
    jobs = []
    for i, m in enumerate(models):
        for j in range(md["per_member"]):
            spec = md["runs"][(i * md["per_member"] + j) % len(md["runs"])]
            seed = 100000 + 1000 * r + 10 * i + j
            cmd = PY + ["scripts/student_md.py", "--model", m, *md["args"], *spec, "--seed", str(seed),
                        "--out", str(mdir)]
            jobs.append((cmd, 1, None))
    if not (mdir / "DONE").exists():
        run_pinned(jobs, cores)
        (mdir / "DONE").touch()
    trajs = sorted(mdir.glob("*.extxyz"))

    # 3. stability
    st = subprocess.run(PY + ["scripts/stability.py", *map(str, trajs), "--frame-fs", str(md["frame_fs"])],
                        capture_output=True, text=True).stdout
    (rd / "stability.txt").write_text(st)
    lines = [ln for ln in st.splitlines() if "first contact" in ln]
    summary["stability"] = dict(n=len(lines), collapsed=sum("never" not in ln for ln in lines))
    ob = subprocess.run(PY + ["scripts/observables.py", "--system", cfg["system"], *map(str, trajs), "--json",
                              str(rd / "observables.json")], capture_output=True, text=True).stdout
    (rd / "observables.txt").write_text(ob)
    if (rd / "observables.json").exists():
        summary["structure"] = json.loads((rd / "observables.json").read_text())["aggregate"]

    # 4. query by committee
    s = cfg["select"]
    sdir = rd / "sel"
    sdir.mkdir(exist_ok=True)
    jobs = [(PY + ["scripts/select_frames.py", str(f), "--models", *models, "--top", str(s["top"]), "--random",
                   str(s["random"]), "--gap", str(s["gap"]), "--skip", str(s["skip"]), "--seed", str(r),
                   "--out", str(sdir / f.name)], 1, sdir / (f.stem + ".log"))
            for f in trajs if not (sdir / f.name).exists()]
    run_pinned(jobs, cores)
    sig = []
    for log in sorted(sdir.glob("*.log")):
        sig += [ln for ln in log.read_text().splitlines() if "sigma_F" in ln]
    (rd / "sigma.txt").write_text("\n".join(sig) + "\n")
    med = sorted(float(ln.split("median ")[1].split()[0]) for ln in sig)
    summary["sigma_F_median_meV"] = med[len(med) // 2] if med else None

    # 5. teacher labels
    lab = cfg["label"]
    ldir = rd / "lab"
    ldir.mkdir(exist_ok=True)
    todo = [f for f in sorted(sdir.glob("*.extxyz")) if not list(ldir.glob(f.stem + "_*.extxyz"))]
    jobs = [(PY + ["scripts/label.py", str(f), "--teacher", cfg["teacher"], "--fmax", str(lab["fmax"]), "--dmin",
                   str(lab["dmin"]), "--threads", str(lab["threads"]), "--out", str(ldir)]
             + (["--device", f"cuda:{k % gpus}"] if gpus else []), lab["threads"], ldir / (f.stem + ".log"))
            for k, f in enumerate(todo)]
    run_pinned(jobs, cores)
    labelled = sorted(ldir.glob("*.extxyz"))
    count = lambda files: sum(1 for f in files for ln in open(f) if ln.strip().isdigit())  # noqa: E731
    summary["n_selected"] = count(sorted(sdir.glob("*.extxyz")))
    summary["n_labelled"] = count(labelled)  # the rest had contacts below dmin or teacher forces above fmax

    # 6. on-policy error of the committee on its own frames
    ev = subprocess.run(PY + ["scripts/eval_frames.py", *map(str, labelled), "--models", *models, "--threads",
                              str(min(len(cores), 16)), "--json", str(rd / "onpolicy.json")],
                        capture_output=True, text=True).stdout
    (rd / "onpolicy.txt").write_text(ev)
    res = json.loads((rd / "onpolicy.json").read_text()) if (rd / "onpolicy.json").exists() else {}
    n = sum(v["n"] for v in res.values())
    if n:
        F2 = sum(v["n"] * sum(e["F_rmse"] ** 2 for e in v["models"].values()) / len(v["models"]) for v in res.values())
        T2 = sum(v["n"] * v["F_rms_teacher"] ** 2 for v in res.values())
        summary["onpolicy"] = dict(n=n, F_rmse=(F2 / n) ** 0.5, F_rel=(F2 / T2) ** 0.5)
    summary["t_end"] = time.strftime("%Y-%m-%d %H:%M")
    (rd / "summary.json").write_text(json.dumps(summary, indent=1))
    hF = [v["F"] for v in hold.values() if v["F"] is not None]
    print(f"== round {r} ({summary['t_start']} - {summary['t_end']}): holdout F {min(hF):.0f}-{max(hF):.0f} meV/A "
          f"over {len(hF)} members; MD collapsed {summary['stability']['collapsed']}/{summary['stability']['n']}; "
          f"sigma_F median {summary['sigma_F_median_meV']} meV/A; labelled {summary['n_labelled']} of "
          f"{summary['n_selected']}; on-policy "
          + (f"F {summary['onpolicy']['F_rmse']:.0f} meV/A ({100 * summary['onpolicy']['F_rel']:.0f} %)"
             if "onpolicy" in summary else "n/a")
          + "; structure " + json.dumps({k: round(v, 3) if isinstance(v, float) else v
                                         for k, v in summary.get("structure", {}).items()}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--first", type=int, default=None, help="first round (default: after the last finished one)")
    args = ap.parse_args()
    cores = sorted(os.sched_getaffinity(0))
    cfg = json.loads(pathlib.Path(args.config).read_text())
    work = pathlib.Path(cfg["workdir"])
    first = args.first
    if first is None:
        done = [int(p.parent.name[1:]) for p in work.glob("r*/summary.json")]
        first = max(done) + 1 if done else 0
    use = cores[: cfg.get("cores", len(cores))]
    print(f"round {first}: {len(use)} cores ({use[0]}-{use[-1]})", flush=True)
    one_round(cfg, first, use)
    if args.rounds > 1:  # restart for the next round, so that edits to this script take effect too
        os.execv(sys.executable, [sys.executable, __file__, args.config, "--rounds", str(args.rounds - 1),
                                  "--first", str(first + 1)])


if __name__ == "__main__":
    main()
