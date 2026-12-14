#!/usr/bin/env python3
"""Average idle time of the 2000 s MZNC2024 restart runs (A100, 216 blocks).

For every run directory (one config) reads all <instance>/T2000_*.log files and
takes these %%%mzn-stat lines:
  enr_pct_idle              idle % of (num_blocks x kernel time), barrier waits included
  enr_kernel_time_sec       kernel time
  enr_restarts              number of restarts
  enr_restart_drain_ms_avg  avg time of one restart (flag raised -> all blocks restarted)
Prints, per config: mean idle % over all instances, mean idle % over the
instances that restarted at least once, mean idle seconds per block, and the
total time spent inside restarts.
"""
import glob, os, re, statistics as st, sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
LOGS = args[0] if args else "logs"
# --restarted-only: keep only the instances with >= 1 restart in that config; the
# "no restart" baseline is then averaged on the same instances (baseline col.)
ONLY_RESTARTED = "--restarted-only" in sys.argv
# (subproblems, mode, directory)
RUNS = [
    (512,  "no restart", "baseline/norestart_2000s_sub2_job5519290"),
    (512,  "restart 10%", "restart10_2000s_sub2_job5542916"),
    (512,  "restart 5%",  "restart5_2000s_sub2_job5542916"),
    (512,  "each block",  "restart_each_2000s_sub2_job5519290"),
    (4096, "no restart", "baseline/norestart_2000s_sub18_job5514817"),
    (4096, "each block",  "restart_each_2000s_sub18_job5514818"),
    (8192, "no restart", "baseline/norestart_2000s_sub30_job5492785"),
    (8192, "restart 10%", "restart10_2000s_sub30_job5542917"),
    (8192, "restart 5%",  "restart5_2000s_sub30_job5487426"),
    (8192, "each block",  "restart_each_2000s_sub30_job5487426"),
]
STAT = re.compile(r"^%%%mzn-stat: (\w+)=(.*)$")

def read(path):
    d = {}
    for line in open(path, errors="replace"):
        m = STAT.match(line.strip())
        if m:
            try: d[m.group(1)] = float(m.group(2))
            except ValueError: pass
    return d

mean = lambda xs: st.mean(xs) if xs else float("nan")

def load(d):  # instance -> stats, crashed runs (no stats) dropped
    out = {}
    for f in sorted(glob.glob(os.path.join(LOGS, d, "*", "T2000_*.log"))):
        r = read(f)
        if "enr_pct_idle" in r:
            out[os.path.basename(os.path.dirname(f))] = r
    return out

idle_s = lambda r: r["enr_pct_idle"] / 100 * r["enr_kernel_time_sec"]
base = {}
if ONLY_RESTARTED:
    print(f"{'subpb':>5} {'mode':<11} {'n':>3} {'idle%':>6} {'idle s/blk':>10} "
          f"{'base idle%':>10} {'base s/blk':>10} {'n<10s':>5} {'idle%<10s':>9} "
          f"{'n>=10s':>6} {'idle%>=10s':>10} {'restarts':>8} {'drain ms':>8} {'restart ms/run':>14}")
else:
    print(f"{'subpb':>5} {'mode':<11} {'n':>3} {'idle% all':>9} {'idle s/blk':>10} "
          f"{'n restarted':>11} {'idle% restarted':>15} {'restarts avg':>12} "
          f"{'drain ms':>8} {'restart ms/run':>14}")
for subpb, mode, d in RUNS:
    runs = load(d)
    if mode == "no restart":
        base[subpb] = runs
        if ONLY_RESTARTED: continue
    rs = {k: r for k, r in runs.items() if r.get("enr_restarts", 0) > 0}
    R = list(rs.values())
    drain = [r["enr_restart_drain_ms_avg"] for r in R]
    tot = [r["enr_restarts"] * r["enr_restart_drain_ms_avg"] for r in R]
    if ONLY_RESTARTED:
        b = [base[subpb][k] for k in rs if k in base[subpb]]
        sh = [r for r in R if r["enr_kernel_time_sec"] < 10]
        lo = [r for r in R if r["enr_kernel_time_sec"] >= 10]
        print(f"{subpb:>5} {mode:<11} {len(R):>3} {mean([r['enr_pct_idle'] for r in R]):>6.2f} "
              f"{mean([idle_s(r) for r in R]):>10.1f} {mean([r['enr_pct_idle'] for r in b]):>10.2f} "
              f"{mean([idle_s(r) for r in b]):>10.1f} {len(sh):>5} {mean([r['enr_pct_idle'] for r in sh]):>9.2f} "
              f"{len(lo):>6} {mean([r['enr_pct_idle'] for r in lo]):>10.2f} "
              f"{mean([r['enr_restarts'] for r in R]):>8.1f} {mean(drain):>8.3f} {mean(tot):>14.1f}")
    else:
        A = list(runs.values())
        print(f"{subpb:>5} {mode:<11} {len(A):>3} {mean([r['enr_pct_idle'] for r in A]):>9.2f} "
              f"{mean([idle_s(r) for r in A]):>10.1f} {len(R):>11} "
              f"{mean([r['enr_pct_idle'] for r in R]):>15.2f} "
              f"{mean([r['enr_restarts'] for r in R]):>12.1f} {mean(drain):>8.3f} {mean(tot):>14.1f}")
