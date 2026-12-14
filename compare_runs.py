#!/usr/bin/env python3
"""Summary of a restart run against its no-restart baseline (same layout and definitions as make_paper_table.py).

usage: compare_runs.py NORESTART_DIR RESTART_DIR [--T 2000] [--mode restart_each]
                       [--fzn-dir benchmarks/mznc2024/fzn] [--list]

Counts, over the instances present in both folders:
  objective   restart better / worse / equal than no restart (direction from the fzn: minimize / maximize);
              an objective found on one side only counts as better / worse for that side
  solved      solved by both, by restart only, by no restart only, by neither
              (solved = search completed: optimum / unsatisfiability proven, satisfaction instance solved)
  restarts    instances where at least one restart was triggered (enr_restarts > 0), and on them the
              nodes/s speedup (restart / no restart): arithmetic mean, geometric mean, median, min, max
--list prints the instances behind every count.
"""
import math, os, re, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_paper_table import load, arg          # noqa: E402
from analyze_mznc_results import solve_kind     # noqa: E402


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    nr_dir, r_dir = sys.argv[1:3]
    T = int(arg("--T", "2000"))
    fzn_dir = arg("--fzn-dir", "benchmarks/mznc2024/fzn")
    mode = arg("--mode", None)
    show = "--list" in sys.argv
    if mode is None:
        found = sorted({m.group(1) for _, _, fs in os.walk(r_dir) for f in fs
                        for m in [re.match(rf"T{T}_(restart\w*)\.log$", f)] if m})
        if not found:
            sys.exit(f"no T{T}_restart*.log in {r_dir}")
        mode = found[0]

    dirs = lambda d: {i for i in os.listdir(d) if os.path.isdir(os.path.join(d, i))}
    insts = sorted(dirs(nr_dir) & dirs(r_dir))
    obj = {"better": [], "worse": [], "equal": []}
    sol = {"both": [], "restart only": [], "no restart only": [], "neither": []}
    trig, sp_trig, sp_all, missing = [], [], [], []
    for inst in insts:
        kind = solve_kind(os.path.join(fzn_dir, inst + ".fzn"))
        a = load(os.path.join(nr_dir, inst, f"T{T}_norestart.log"), kind, T)
        b = load(os.path.join(r_dir, inst, f"T{T}_{mode}.log"), kind, T)
        if a is None or b is None:
            missing.append(inst)
            continue

        # objective
        if kind in ("minimize", "maximize") and (a["obj"] is not None or b["obj"] is not None):
            if a["obj"] is None:
                obj["better"].append(inst)
            elif b["obj"] is None:
                obj["worse"].append(inst)
            elif a["obj"] == b["obj"]:
                obj["equal"].append(inst)
            else:
                better = b["obj"] < a["obj"] if kind == "minimize" else b["obj"] > a["obj"]
                obj["better" if better else "worse"].append(inst)

        # solved
        sol["both" if a["solved"] and b["solved"] else "restart only" if b["solved"]
            else "no restart only" if a["solved"] else "neither"].append(inst)

        # restarts and speedup
        sp = b["nps"] / a["nps"] if (a["nps"] and b["nps"]) else None
        if sp:
            sp_all.append(sp)
        if b["restarts"]:
            trig.append(inst)
            if sp:
                sp_trig.append((sp, inst))

    def stats(xs):
        if not xs:
            return "no data"
        g = math.exp(sum(map(math.log, xs)) / len(xs))
        return (f"arithmetic mean x{statistics.mean(xs):.3f} | geometric mean x{g:.3f} | median x{statistics.median(xs):.3f}"
                f" | min x{min(xs):.3f} | max x{max(xs):.3f}  (n={len(xs)})")

    def L(names):
        if show and names:
            for n in names:
                print(f"      {n}")

    print(f"no restart: {nr_dir}   restart: {r_dir} ({mode})   timeout {T} s")
    print(f"instances in both folders: {len(insts) - len(missing)}" + (f"   (log missing for {len(missing)})" if missing else ""))
    print("\nbest objective, restart vs no restart (optimisation instances):")
    for k in ("better", "worse", "equal"):
        print(f"  {k:<6} {len(obj[k]):>4}")
        L(obj[k])
    print("\nsolved (search completed):")
    for k in sol:
        print(f"  {k:<16} {len(sol[k]):>4}")
        L(sol[k])
    print(f"  => restart solves {len(sol['both']) + len(sol['restart only'])}, no restart "
          f"{len(sol['both']) + len(sol['no restart only'])}: net {len(sol['restart only']) - len(sol['no restart only']):+d}")
    print(f"\nrestarts triggered (enr_restarts > 0): {len(trig)} instances")
    if show:
        for sp, n in sorted(sp_trig, reverse=True):
            print(f"      x{sp:8.3f}  {n}")
    print(f"  nodes/s speedup on them:     {stats([s for s, _ in sp_trig])}")
    print(f"  nodes/s speedup, all instances: {stats(sp_all)}")


if __name__ == "__main__":
    main()
