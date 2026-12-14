#!/usr/bin/env python3
"""Paper table (whole MiniZinc Challenge 2024): no restart vs restart, one row per instance.

usage: make_paper_table.py NORESTART_DIR RESTART_DIR OUT_PREFIX [--T 2000] [--mode restart_each]
                           [--fzn-dir benchmarks/mznc2024/fzn]
                           [--font scriptsize] [--name-width 2.7cm] [--label NAME] [--no-family-rows]

  NORESTART_DIR  folder with <instance>/T<T>_norestart.log      (run_restart_series.sh layout)
  RESTART_DIR    folder with <instance>/T<T>_<mode>.log         (may be the same folder)
  --mode         restart log name (default: the first T<T>_restart* found in RESTART_DIR)

Writes OUT_PREFIX.tex and OUT_PREFIX.csv.  The .tex is ONE longtable: LaTeX breaks it across pages by itself,
repeating the two-level header on every page; one font size everywhere (--font, default scriptsize; no scaling);
double vertical rule between the two modes; instances grouped under italic family rows; totals in the last row.
Options: --font NAME (tiny|scriptsize|footnotesize|small), --label NAME (default: basename of OUT_PREFIX),
--no-family-rows (no family rows: first column = data name only).
--name-width W (first column width, default 2.7cm: longer names wrap after an underscore).
Preamble: \\usepackage{longtable,array}.  In a twocolumn document longtable is not allowed: use \\onecolumn before it.

Columns, for each side:
  solved    Yes = search completed (optimum proven, unsatisfiability proven, or a satisfaction
            instance solved before the timeout), No otherwise
  time (s)  solveTime (whole run, preprocessing included) if solved, else T.O. (crash: "crash")
  nodes/s   distinct search-tree nodes (enr_tree_nodes, each node counted once) divided by the
            search time = solveTime - initTime (preprocessing excluded: it is the same in both modes)
  best obj  last objective printed (optimisation instances), "--" for satisfaction / none found
  idle (%)  enr_pct_idle, mean idle share of (blocks x kernel time)   [no-restart side only]
  restarts  enr_restarts, load-balancing restarts applied in the run   [restart side only]
  speedup   nodes/s (restart) / nodes/s (no restart)                  [restart side only]
The last row gives the counts of solved instances and the geometric mean of the speedups.
"""
import csv, math, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_mznc_results import parse_log, classify, solve_kind, distinct_nodes, num  # noqa: E402

DONE = ("OPTIMAL", "UNSAT", "SOLVED")


def arg(name, default):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


def load(path, kind, T):
    if not os.path.isfile(path):
        return None
    st, marker, sols, ec, wall = parse_log(path)
    status = classify(st, marker, sols, ec, kind, T)
    t, init = num(st.get("solveTime")), num(st.get("initTime")) or 0.0
    d = distinct_nodes(st)
    search = (t - init) if t is not None else None
    return dict(status=status, solved=status in DONE, crash=status.startswith("CRASH"),
                time=t, nodes=d, idle=num(st.get("enr_pct_idle")), restarts=num(st.get("restarts")),
                nps=(d / search) if (d and search and search > 0) else None, search=search,
                obj=num(st.get("objective")) if sols > 0 and kind in ("minimize", "maximize") else None)


def tex(s):
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")


def f_time(r):
    if r is None:
        return "n/a"
    if r["crash"]:
        return "crash"
    return f"{r['time']:.1f}" if r["solved"] else "T.O."


def f_num(v, nd=0):
    if v is None:
        return "--"
    if nd == 0:
        return f"{v:,.0f}".replace(",", "\\,")
    return f"{v:.{nd}f}"


def f_obj(v):
    if v is None:
        return "--"
    return f"{v:.0f}" if float(v).is_integer() else f"{v:g}"


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    nr_dir, r_dir, out = sys.argv[1:4]
    T = int(arg("--T", "2000"))
    fzn_dir = arg("--fzn-dir", "benchmarks/mznc2024/fzn")
    mode = arg("--mode", None)
    font = arg("--font", "scriptsize")                    # one font size for the whole table (no scaling)
    name_w = arg("--name-width", "2.7cm")                 # first column: long instance names wrap at "_"
    label = arg("--label", os.path.basename(out))
    family_rows = "--no-family-rows" not in sys.argv     # first column = instance data name, grouped under family rows
    if mode is None:
        found = sorted({m.group(1) for _, _, fs in os.walk(r_dir) for f in fs
                        for m in [re.match(rf"T{T}_(restart\w*)\.log$", f)] if m})
        if not found:
            sys.exit(f"no T{T}_restart*.log in {r_dir}")
        mode = found[0]

    insts = sorted({i for d in (nr_dir, r_dir) for i in os.listdir(d) if os.path.isdir(os.path.join(d, i))})
    rows, speedups = [], []
    for inst in insts:
        kind = solve_kind(os.path.join(fzn_dir, inst + ".fzn"))
        a = load(os.path.join(nr_dir, inst, f"T{T}_norestart.log"), kind, T)
        b = load(os.path.join(r_dir, inst, f"T{T}_{mode}.log"), kind, T)
        if a is None and b is None:
            continue
        sp = (b["nps"] / a["nps"]) if (a and b and a["nps"] and b["nps"]) else None
        if sp:
            speedups.append(sp)
        rows.append((inst, kind, a, b, sp))

    # ---- CSV (raw numbers)
    with open(out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "kind",
                    "nr_status", "nr_solved", "nr_time_s", "nr_distinct_nodes", "nr_nodes_per_s", "nr_best_obj", "nr_idle_pct",
                    "r_status", "r_solved", "r_time_s", "r_distinct_nodes", "r_nodes_per_s", "r_best_obj", "r_idle_pct", "r_restarts",
                    "nodes_per_s_speedup"])
        for inst, kind, a, b, sp in rows:
            def side(r):
                if r is None:
                    return [""] * 7
                return [r["status"], "Yes" if r["solved"] else "No", r["time"], r["nodes"], r["nps"], r["obj"], r["idle"]]
            w.writerow([inst, kind] + side(a) + side(b) + [b["restarts"] if b else ""] + [sp])

    # ---- LaTeX: ONE longtable, LaTeX breaks it across pages by itself (header repeated on every page).
    n_a = sum(1 for _, _, a, _, _ in rows if a and a["solved"])
    n_b = sum(1 for _, _, _, b, _ in rows if b and b["solved"])
    gm = math.exp(sum(map(math.log, speedups)) / len(speedups)) if speedups else None
    L = []
    P = L.append
    P("% generated by make_paper_table.py")
    P(f"% no restart: {nr_dir}   restart: {r_dir} ({mode})   timeout {T} s")
    P("% needs \\usepackage{longtable,array}   (one-column layout: in a twocolumn document put \\onecolumn before it)")
    caption = (f"MiniZinc Challenge 2024, timeout {T}\\,s: Turbo without restarts vs.\\ with restarts. "
               "Sol.: search completed (optimum or unsatisfiability proven). "
               "Time: solving time in seconds, T.O.\\ if the search did not complete. "
               "Nodes/s: distinct search-tree nodes per second of search (preprocessing excluded). "
               "Obj.: best objective found. Idle\\%: mean idle share of the blocks. "
               "Rst.: load-balancing restarts applied. Spd.: nodes/s speedup of the restarts.")
    head = ["\\hline",
            " & \\multicolumn{5}{c||}{No restart} & \\multicolumn{6}{c}{Restart} \\\\",
            "\\cline{2-12}",
            "Instance & Sol. & Time & Nodes/s & Obj. & Idle\\% & Sol. & Time & Nodes/s & Obj. & Rst. & Spd. \\\\",
            "\\hline\\hline"]
    def fam_row(text):
        return f"\\multicolumn{{6}}{{l||}}{{\\textit{{{text}}}}} & \\multicolumn{{6}}{{l}}{{}} \\\\"
    P("\\ifcsname LTcapwidth\\endcsname\\else\\errmessage{make_paper_table: add \\string\\usepackage{longtable,array} to the preamble}\\fi")
    P("\\ifcsname arraybackslash\\endcsname\\else\\errmessage{make_paper_table: add \\string\\usepackage{longtable,array} to the preamble}\\fi")
    P("\\begingroup")
    P(f"\\{font}")
    P("\\setlength{\\tabcolsep}{2pt}")
    P("\\setlength{\\LTcapwidth}{\\textwidth}")
    P(f"\\begin{{longtable}}{{>{{\\raggedright\\arraybackslash}}p{{{name_w}}} cr r r r || cr r r r r}}")
    P(f"\\caption{{{caption}}}\\label{{tab:{label}}} \\\\")
    L.extend(head)
    P("\\endfirsthead")
    P(f"\\caption[]{{(continued)}} \\\\")
    L.extend(head)
    P("\\endhead")
    P("\\hline \\multicolumn{12}{r}{\\emph{continued on next page}} \\\\")
    P("\\endfoot")
    P("\\hline")
    P("\\endlastfoot")
    prev_fam = None
    for inst, kind, a, b, sp in rows:
        fam, _, data = inst.partition("__")
        if family_rows and fam != prev_fam:
            P(fam_row(tex(fam))[:-2] + "\\\\*")          # \\* = no page break right after the family row
            prev_fam = fam
        def side(r, last):
            if r is None:
                return ["n/a"] * (4 + len(last))
            return ["Yes" if r["solved"] else "No", f_time(r), f_num(r["nps"]), f_obj(r["obj"])] + last
        name = data or inst                              # "family__data" -> "data" (the family is the sub-header row)
        cells = [("\\hangindent=0.6em\\hspace{0.6em}" if family_rows else "") + tex(name).replace("\\_", "\\_\\allowbreak{}")]
        cells += side(a, [f_num(a["idle"], 1) if a else "n/a"])
        cells += side(b, [f_num(b["restarts"]) if b else "n/a", f"$\\times${sp:.2f}" if sp else "--"])
        P(" & ".join(cells) + " \\\\")
    P("\\hline")
    P(f"\\textbf{{Total / geo.\\ mean}} & {n_a} & & & & & {n_b} & & & & & {("$\\times$" + f_num(gm, 2)) if gm else "--"} \\\\")
    P("\\end{longtable}")
    P("\\endgroup")
    with open(out + ".tex", "w") as f:
        f.write("\n".join(L) + "\n")

    print(f"{len(rows)} instances, mode {mode}: solved {n_a} (no restart) vs {n_b} (restart), "
          f"geo-mean nodes/s speedup {gm:.3f} over {len(speedups)} instances" if gm else f"{len(rows)} instances")
    print(f"wrote {out}.tex and {out}.csv")


if __name__ == "__main__":
    main()
