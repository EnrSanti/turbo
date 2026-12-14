#!/usr/bin/env python3
"""Scatter: number of restarts vs nodes/s speedup, one dot per instance.

usage: plot_restarts_vs_speedup.py RESTART_DIR BASELINE_DIR [--mode restart_each] [--T 2000]
                                   [--fzn-dir benchmarks/mznc2024/fzn] [-o OUT]
speedup = nodes/s(restart) / nodes/s(no restart), nodes/s = distinct tree nodes / (solveTime - initTime),
same definition as make_restart_summary_table.py (load() from make_paper_table.py).
Only instances with >= 1 restart (x axis is log). Writes OUT.png, OUT.pdf and OUT.csv
(default OUT = RESTART_DIR/restarts_vs_speedup_<mode>).
"""
import csv, math, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_paper_table import load  # noqa: E402
from analyze_mznc_results import solve_kind  # noqa: E402

BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    if len(sys.argv) < 3 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    rdir, bdir = sys.argv[1], sys.argv[2]
    mode, T = arg('--mode', 'restart_each'), int(arg('--T', '2000'))
    fzn = arg('--fzn-dir', 'benchmarks/mznc2024/fzn')
    out = arg('-o', os.path.join(rdir, f'restarts_vs_speedup_{mode}'))

    rows = []
    for inst in sorted(os.listdir(rdir)):
        if not os.path.isdir(os.path.join(rdir, inst)):
            continue
        kind = solve_kind(os.path.join(fzn, inst + '.fzn'))
        a = load(os.path.join(bdir, inst, f'T{T}_norestart.log'), kind, T)
        b = load(os.path.join(rdir, inst, f'T{T}_{mode}.log'), kind, T)
        if not (a and b and (b['restarts'] or 0) >= 1 and a['nps'] and b['nps']):
            continue
        rows.append(dict(instance=inst, restarts=int(b['restarts']), speedup=b['nps'] / a['nps'],
                         idle_base=a['idle'], idle_restart=b['idle'],
                         solved_base=a['solved'], solved_restart=b['solved']))
    if not rows:
        sys.exit('no instance with >= 1 restart')

    with open(out + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    x = [r['restarts'] for r in rows]
    y = [r['speedup'] for r in rows]
    g = math.exp(sum(map(math.log, y)) / len(y))

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    ax.axhline(1, color=INK2, lw=1, ls='--', zorder=1)
    ax.axhline(g, color=ORANGE, lw=2, zorder=1)
    ax.text(max(x) * 1.05, g, f'geo. mean ×{g:.2f}', color=INK, va='bottom', ha='right', fontsize=8)
    ax.scatter(x, y, s=36, color=BLUE, edgecolor='white', linewidth=1.2, zorder=3)
    ax.set_xscale('log'); ax.set_yscale('log')
    fmt = FuncFormatter(lambda v, _: f'{v:g}')
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel('number of restarts', color=INK)
    ax.set_ylabel('speedup (nodes/s, restart / no restart)', color=INK)
    sub = os.path.basename(os.path.normpath(rdir))
    ax.set_title(f'{mode}, {sub}  (n = {len(rows)} instances with ≥1 restart)', fontsize=9, color=INK)
    ax.grid(True, which='major', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    # label the 3 largest speedups
    for r in sorted(rows, key=lambda r: -r['speedup'])[:3]:
        ax.annotate(r['instance'].split('__')[-1], (r['restarts'], r['speedup']), xytext=(5, 3),
                    textcoords='offset points', fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(out + '.png'); fig.savefig(out + '.pdf')
    print(f'{len(rows)} instances, geo mean {g:.3f}; wrote {out}.png/.pdf/.csv')


if __name__ == '__main__':
    main()
