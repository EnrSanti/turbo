#!/usr/bin/env python3
"""Summary table (LaTeX + CSV): one row per (restart mode, initial subproblems), each vs its own no-restart baseline.

usage: make_restart_summary_table.py OUT_PREFIX [--T 2000] [--logs logs] [--fzn-dir benchmarks/mznc2024/fzn]
                                     [--label NAME] [--exclude-subproblems 256[,N...]]
                                     [--only-subproblems 512,4096,65536] [--min-search S]
                                     [--speedup-min-search S2]

Finds the folders by name (layout made when the MeluXina jobs are split):
  --only-subproblems     keep only the rows with these initial subproblem counts
  --exclude-subproblems  leave out the rows with these initial subproblem counts (e.g. 256)
  --min-search S         leave out the instances whose NO-RESTART search (solveTime - initTime) is < S s
                         (same cut as the black dots of plot_restart_bound.R); runs without a search time
                         (crashes) are kept
  --speedup-min-search S2  (default 5) extra Speedup column: same geometric mean, but only over the restarted
                         instances whose NO-RESTART search is >= S2 s (0 = no extra column)
  restart runs  LOGS/restart{_each,5,10,...}_<T>s_sub<F>_job<J>/<instance>/T<T>_<mode>.log
  baseline      LOGS/baseline/norestart_<T>s_sub<F>_job<J>/<instance>/T<T>_norestart.log   (same F)
If several baselines exist for one F, the one with the most logs is used (ties: the highest job id).
Initial subproblems = most frequent eps_num_subproblems in the restart logs (the smoke test is not read).

Columns (same definitions as make_paper_table.py, whose load() is reused):
  proved nr / proved r   instances whose search completed (OPTIMAL, UNSAT, or satisfaction solved before T)
  better (worse)         optimisation instances where the restart run's best objective is strictly better
                         (worse) than the no-restart one; having a solution when the other has none counts too
  w/ restart             instances whose restart run applied >= 1 restart (enr_restarts)
  speedup                geometric mean, unweighted (every instance counts once), over the instances with
                         >= 1 restart, of  nodes/s(restart) / nodes/s(no restart),
                         nodes/s = distinct tree nodes / (solveTime - initTime)
The CSV also has the arithmetic mean and the median of the same speedups and the instances behind each count.
"""
import csv, math, os, re, statistics, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_mznc_results import solve_kind  # noqa: E402
from make_paper_table import load, tex  # noqa: E402

MODE_ORDER = {"restart_each": 0}  # then restart5, restart10, ... by percentage


def arg(name, default):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


def mode_key(m):
    if m in MODE_ORDER:
        return (MODE_ORDER[m], 0)
    p = re.match(r"restart(\d+)$", m)
    return (1, int(p.group(1))) if p else (2, 0)


def mode_name(m):
    if m == "restart_each":
        return "each"
    p = re.match(r"restart(\d+)$", m)
    return f"{p.group(1)}\\%" if p else tex(m)


def n_logs(d, T, mode):
    return sum(1 for i in os.listdir(d) if os.path.isfile(os.path.join(d, i, f"T{T}_{mode}.log")))


def num_subproblems(d, T, mode):
    c = Counter()
    for i in os.listdir(d):
        p = os.path.join(d, i, f"T{T}_{mode}.log")
        if os.path.isfile(p):
            for line in open(p, errors="replace"):
                m = re.search(r"eps_num_subproblems=(\d+)", line)
                if m:
                    c[int(m.group(1))] += 1
                    break
    return c.most_common(1)[0][0] if c else None


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    out = sys.argv[1]
    T = int(arg("--T", "2000"))
    logs = arg("--logs", "logs")
    fzn_dir = arg("--fzn-dir", "benchmarks/mznc2024/fzn")
    label = arg("--label", os.path.basename(out))
    min_search = float(arg("--min-search", "0"))
    sp_min = float(arg("--speedup-min-search", "5"))
    gm = lambda v: math.exp(sum(map(math.log, v)) / len(v)) if v else None

    # baselines per subfactor
    bdir = os.path.join(logs, "baseline")
    base = {}
    for d in sorted(os.listdir(bdir)) if os.path.isdir(bdir) else []:
        m = re.match(rf"norestart_{T}s_sub(\d+)_job(\d+)$", d)
        if m:
            p = os.path.join(bdir, d)
            key = (n_logs(p, T, "norestart"), int(m.group(2)))
            F = int(m.group(1))
            if F not in base or key > base[F][0]:
                base[F] = (key, p)

    configs = []
    for d in sorted(os.listdir(logs)):
        m = re.match(rf"(restart\w*?)_{T}s_sub(\d+)_job(\d+)$", d)
        if not m:
            continue
        mode, F = m.group(1), int(m.group(2))
        p = os.path.join(logs, d)
        if n_logs(p, T, mode) == 0:
            print(f"skip {d}: no T{T}_{mode}.log"); continue
        if F not in base:
            print(f"skip {d}: no baseline/norestart_{T}s_sub{F}_job*"); continue
        configs.append((mode, F, p, base[F][1]))

    rows = []
    for mode, F, rdir, bdir_ in configs:
        insts = sorted({i for d in (rdir, bdir_) for i in os.listdir(d) if os.path.isdir(os.path.join(d, i))})
        proved_a, proved_b, better, worse, with_r, sp = [], [], [], [], [], []
        n_fast = 0
        for inst in insts:
            kind = solve_kind(os.path.join(fzn_dir, inst + ".fzn"))
            a = load(os.path.join(bdir_, inst, f"T{T}_norestart.log"), kind, T)
            b = load(os.path.join(rdir, inst, f"T{T}_{mode}.log"), kind, T)
            if min_search > 0 and a and a["search"] is not None and a["search"] < min_search:
                n_fast += 1
                continue
            if a and a["solved"]: proved_a.append(inst)
            if b and b["solved"]: proved_b.append(inst)
            if a and b and kind in ("minimize", "maximize"):
                oa, ob = a["obj"], b["obj"]
                sign = -1 if kind == "minimize" else 1
                if ob is not None and (oa is None or sign * (ob - oa) > 0): better.append(inst)
                elif oa is not None and (ob is None or sign * (oa - ob) > 0): worse.append(inst)
            if b and (b["restarts"] or 0) >= 1:
                with_r.append(inst)
                if a and a["nps"] and b["nps"]:
                    sp.append((inst, b["nps"] / a["nps"], a["search"]))
        v = [s for _, s, _ in sp]
        v_long = [s for _, s, t in sp if t is not None and t >= sp_min]
        rows.append(dict(mode=mode, F=F, subproblems=num_subproblems(rdir, T, mode), rdir=rdir, bdir=bdir_,
                         n=len(insts) - n_fast, proved_nr=proved_a, proved_r=proved_b, better=better, worse=worse,
                         with_restart=with_r, n_speedup=len(v),
                         gmean=gm(v), n_speedup_long=len(v_long), gmean_long=gm(v_long),
                         amean=sum(v) / len(v) if v else None, median=statistics.median(v) if v else None))
    excl = {int(x) for x in arg("--exclude-subproblems", "").split(",") if x}
    only = {int(x) for x in arg("--only-subproblems", "").split(",") if x}
    rows = [r for r in rows if r["subproblems"] not in excl and (not only or r["subproblems"] in only)]
    rows.sort(key=lambda r: (mode_key(r["mode"]), r["subproblems"] or 0))

    with open(out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "subfactor", "initial_subproblems", "instances", "proved_norestart", "proved_restart",
                    "better_obj", "worse_obj", "with_restart", "speedup_n", "speedup_geomean", "speedup_mean",
                    "speedup_median", f"speedup_n_search_ge_{sp_min:g}s",
                    f"speedup_geomean_search_ge_{sp_min:g}s", "restart_dir", "baseline_dir", "better_list", "worse_list"])
        for r in rows:
            w.writerow([r["mode"], r["F"], r["subproblems"], r["n"], len(r["proved_nr"]), len(r["proved_r"]),
                        len(r["better"]), len(r["worse"]), len(r["with_restart"]), r["n_speedup"],
                        r["gmean"], r["amean"], r["median"],
                        r["n_speedup_long"], r["gmean_long"], r["rdir"], r["bdir"],
                        " ".join(r["better"]), " ".join(r["worse"])])

    L = []
    P = L.append
    P("% generated by make_restart_summary_table.py   plain tabular, no extra package")
    for r in rows:
        P(f"% {r['mode']} sub{r['F']}: {r['rdir']}  vs  {r['bdir']}")
    P("\\begin{table}[t]")
    P("\\centering")
    P("\\small")
    P("\\setlength{\\tabcolsep}{4pt}")
    P(f"\\caption{{MiniZinc Challenge 2024 ({rows[0]['n'] if rows else 100} instances), timeout {T}\\,s, "
      "216 blocks: restart modes vs.\\ no restart with the same initial subproblems. "
      "Proved: search completed (optimum or unsatisfiability proven). "
      "Better (worse): instances where the restart run found a strictly better (worse) objective, "
      "or a solution when the other run found none. "
      "Restarted: instances with at least one restart. "
      "Speedup: geometric mean, over the restarted instances, of the distinct nodes per second "
      "of search with restarts divided by the same without restarts"
      + (f"; Speedup $\\geq${sp_min:g}\\,s: the same, only over the restarted instances whose search "
         f"without restarts takes at least {sp_min:g}\\,s (n in brackets)." if sp_min > 0 else ".") + "}")
    P(f"\\label{{tab:{label}}}")
    P("\\begin{tabular}{l r r r r r r" + (" r}" if sp_min > 0 else "}"))
    P("\\hline")
    P("Restart & Initial subpb. & Proved no rst. & Proved rst. & Better (worse) & Restarted & Speedup"
      + (f" & Speedup $\\geq${sp_min:g}\\,s" if sp_min > 0 else "") + " \\\\")
    P("\\hline")
    for r in rows:
        g = f"$\\times${r['gmean']:.2f}" if r["gmean"] else "--"
        if sp_min > 0:
            g += (f" & $\\times${r['gmean_long']:.2f} ({r['n_speedup_long']})" if r["gmean_long"] else " & --")
        sub = f"{r['subproblems']:,}".replace(",", "\\,") if r["subproblems"] else "?"
        P(f"{mode_name(r['mode'])} & {sub} & {len(r['proved_nr'])} & {len(r['proved_r'])} & "
          f"{len(r['better'])} ({len(r['worse'])}) & {len(r['with_restart'])} & {g} \\\\")
    P("\\hline")
    P("\\end{tabular}")
    P("\\end{table}")
    with open(out + ".tex", "w") as f:
        f.write("\n".join(L) + "\n")

    for r in rows:
        print(f"{r['mode']:13s} sub{r['F']:<4d} {r['subproblems']!s:>6} subpb: proved {len(r['proved_nr'])}/{len(r['proved_r'])}, "
              f"better {len(r['better'])} worse {len(r['worse'])}, restarted {len(r['with_restart'])}, "
              f"speedup geo {r['gmean'] or float('nan'):.3f} mean {r['amean'] or float('nan'):.3f} "
              f"median {r['median'] or float('nan'):.3f} (n={r['n_speedup']}); "
              f"search>={sp_min:g}s geo {r['gmean_long'] or float('nan'):.3f} (n={r['n_speedup_long']})")
    print(f"wrote {out}.tex and {out}.csv")


if __name__ == "__main__":
    main()
