#!/usr/bin/env python3
"""Idle-time table for grouped barplots (R): MZNC2024, A100 216 blocks, T=2000 s.

One group per number of initial subproblems (512, 4096, 8192), one bar per mode:
no restart, restart 10%, restart 5%, each block.
Instance set (per subproblem count): instances that restarted (enr_restarts > 0)
in EVERY restart mode and have statistics in all four modes (crashes dropped),
so all bars of a group average over the same instances.

Writes:
  tables/idle_barplot.csv               subproblems,mode,n,idle_pct_mean,idle_pct_sd,
                                        idle_s_mean,idle_s_sd,kernel_s_mean,idle_pct_pooled
  tables/idle_barplot_per_instance.csv  subproblems,mode,instance,idle_pct,idle_s,
                                        kernel_s,restarts,search_norestart_s
idle_pct = enr_pct_idle (idle % of num_blocks x kernel time);
idle_s   = idle_pct/100 x enr_kernel_time_sec (avg idle seconds per block).
idle_pct_mean   = mean_i idle_pct_i                   (unweighted: every instance counts the same)
idle_s_mean     = mean_i idle_pct_i/100 x kernel_i    (implicitly weighted by kernel time)
idle_pct_pooled = 100 x sum_i idle_s_i / sum_i kernel_i = 100 x idle_s_mean / kernel_s_mean
                = kernel-time-weighted mean of idle_pct (same weighting as idle_s_mean)
Usage: python3 make_idle_barplot_table.py [LOGS_DIR] [--set union] [--min-search S]
  --set union: instances that restarted in AT LEAST one restart mode instead.
  --min-search S: keep only the instances whose NO-RESTART search (solveTime - initTime)
                  is >= S s (same cut as the "Speedup >=5 s" column of tbl_5_sec);
                  output files get the suffix _ge<S>s.
"""
import csv, glob, os, re, statistics as st, sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
LOGS = args[0] if args else "logs"
UNION = "--set" in sys.argv and sys.argv[sys.argv.index("--set") + 1] == "union"
MIN_SEARCH = float(sys.argv[sys.argv.index("--min-search") + 1]) if "--min-search" in sys.argv else 0.0
args = [a for a in args if a != "union" and a != (sys.argv[sys.argv.index("--min-search") + 1]
                                                  if "--min-search" in sys.argv else None)]
LOGS = args[0] if args else "logs"
OUT = "tables"
MODES = ["no restart", "restart 10%", "restart 5%", "each block"]
# subproblems -> mode -> directory (4096 baseline = 5552151, same job as r5/r10,
# as in tbl_5_sec)
RUNS = {
    512: {"no restart":  "baseline/norestart_2000s_sub2_job5519290",
          "restart 10%": "restart10_2000s_sub2_job5542916",
          "restart 5%":  "restart5_2000s_sub2_job5542916",
          "each block":  "restart_each_2000s_sub2_job5519290"},
    4096: {"no restart":  "baseline/norestart_2000s_sub18_job5552151",
           "restart 10%": "restart10_2000s_sub18_job5552151",
           "restart 5%":  "restart5_2000s_sub18_job5552151",
           "each block":  "restart_each_2000s_sub18_job5514818"},
    8192: {"no restart":  "baseline/norestart_2000s_sub30_job5492785",
           "restart 10%": "restart10_2000s_sub30_job5542917",
           "restart 5%":  "restart5_2000s_sub30_job5487426",
           "each block":  "restart_each_2000s_sub30_job5487426"},
}
STAT = re.compile(r"^%%%mzn-stat: (\w+)=(.*)$")

def read(path):
    d = {}
    for line in open(path, errors="replace"):
        m = STAT.match(line.strip())
        if m:
            try: d[m.group(1)] = float(m.group(2))
            except ValueError: pass
    return d

def load(d):  # instance -> stats; crashed runs (no stats) dropped
    out = {}
    for f in sorted(glob.glob(os.path.join(LOGS, d, "*", "T2000_*.log"))):
        r = read(f)
        if "enr_pct_idle" in r:
            out[os.path.basename(os.path.dirname(f))] = r
    if not out: sys.exit(f"no logs in {os.path.join(LOGS, d)}")
    return out

sd = lambda xs: st.stdev(xs) if len(xs) > 1 else 0.0
os.makedirs(OUT, exist_ok=True)
summ, per = [], []
for subpb, modes in RUNS.items():
    data = {m: load(d) for m, d in modes.items()}
    rst = [{k for k, r in data[m].items() if r.get("enr_restarts", 0) > 0}
           for m in MODES[1:]]
    keep = set.union(*rst) if UNION else set.intersection(*rst)
    keep &= set.intersection(*(set(data[m]) for m in MODES))
    base = data["no restart"]
    keep = {k for k in keep
            if base[k].get("solveTime", 0) - base[k].get("initTime", 0) >= MIN_SEARCH}
    print(f"{subpb}: restarted per mode {[len(s) for s in rst]} -> kept {len(keep)}",
          file=sys.stderr)
    for m in MODES:
        R = [(k, data[m][k]) for k in sorted(keep)]
        pct = [r["enr_pct_idle"] for _, r in R]
        sec = [r["enr_pct_idle"] / 100 * r["enr_kernel_time_sec"] for _, r in R]
        ker = [r["enr_kernel_time_sec"] for _, r in R]
        summ.append([subpb, m, len(R), f"{st.mean(pct):.4f}", f"{sd(pct):.4f}",
                     f"{st.mean(sec):.4f}", f"{sd(sec):.4f}", f"{st.mean(ker):.4f}",
                     f"{100 * sum(sec) / sum(ker):.4f}"])
        for (k, r), p, s in zip(R, pct, sec):
            per.append([subpb, m, k, f"{p:.4f}", f"{s:.4f}",
                        f"{r['enr_kernel_time_sec']:.4f}", int(r.get("enr_restarts", 0)),
                        f"{base[k]['solveTime'] - base[k]['initTime']:.4f}"])

suf = ("_union" if UNION else "") + (f"_ge{MIN_SEARCH:g}s" if MIN_SEARCH > 0 else "")
with open(f"{OUT}/idle_barplot{suf}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["subproblems", "mode", "n", "idle_pct_mean", "idle_pct_sd",
                "idle_s_mean", "idle_s_sd", "kernel_s_mean", "idle_pct_pooled"])
    w.writerows(summ)
with open(f"{OUT}/idle_barplot{suf}_per_instance.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["subproblems", "mode", "instance", "idle_pct", "idle_s",
                "kernel_s", "restarts", "search_norestart_s"])
    w.writerows(per)
print(f"wrote {OUT}/idle_barplot{suf}.csv, {OUT}/idle_barplot{suf}_per_instance.csv",
      file=sys.stderr)
