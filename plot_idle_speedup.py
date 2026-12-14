#!/usr/bin/env python3
"""Idle-bound plot: max throughput speedup of a restart mode vs the no-restart idle.

usage: plot_idle_speedup.py SUMMARY_CSV [--mode restart_each] [--base norestart] [-o OUT.png]
                             [--tree RDIR BDIR [--estimate-base-from EDIR]] [--norm-node-time]
  --norm-node-time  normalize by the minimum node exploration time: both runs are given the same busy time
                    per node t_min = min(t_base, t_mode), t = kernel time x (1 - idle) x blocks / nodes, so
                    speedup_norm = speedup x t_mode / t_base (= busy-time ratio (100-idle_mode)/(100-idle_base)).
                    Removes the per-node cost difference; the raw dots are drawn in grey. Output *_nodetime.png.

  --tree RDIR BDIR  count each node once: speedup = (enr_tree_nodes / kernel time) of RDIR/<inst>/*_<mode>.log
                    over the same of BDIR/<inst>/*_<base>.log (kernel time = nodes / kernel_nodes_per_s).
  --estimate-base-from EDIR  for base logs without enr_tree_nodes (older binary): tree = nodes - R, with R =
                    nodes - enr_tree_nodes of the same instance in EDIR (a no-restart run of the same build
                    settings); R comes only from the EPS dive, so it is scaled by the share of subproblems
                    handed out (solved + skipped) when the two runs differ.

Model: without restarts the blocks are busy (100 - idle)% of the time; a restart mode that keeps
every block busy at the same per-node speed gives  1 : (100 - idle) = max_speedup : 100,
i.e. max_speedup = 100 / (100 - idle). Dots: measured kernel nodes/s ratio (mode / base) per instance,
x = mean idle of the base run. Writes OUT.png and OUT.pdf.
Since 2026-11-27 summary.csv kernel_nodes_per_s counts each tree node once (analyze_mznc_results.py), so the
default mode already plots distinct nodes/s; --tree reads the logs directly and gives the same values.
"""
import csv, sys, os, re, glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

BLUE, ORANGE = '#257de0', '#f47230'          # dataviz default categorical slots 1, 2
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def stats(path):
    d = {}
    for line in open(path, errors='ignore'):
        m = re.match(r'%%%mzn-stat: (\w+)=(.*)', line)
        if m:
            d[m.group(1)] = m.group(2).strip().strip('"')
    return d


def find_log(d, inst, mode):
    g = glob.glob(os.path.join(d, inst, '*_%s.log' % mode))
    return g[0] if g else None


def tree_nodes(st, est):
    """(tree nodes, estimated?) of a run; None if impossible."""
    n = float(st['nodes'])
    for k in ('enr_tree_nodes', 'tree_nodes'):           # older logs print it without the enr_ prefix
        if k in st:
            return float(st[k]), False
    if est is None or 'enr_tree_nodes' not in est:
        return None, False
    r = float(est['nodes']) - float(est['enr_tree_nodes'])
    h = lambda x: float(x.get('eps_solved_subproblems', 0)) + float(x.get('eps_skipped_subproblems', 0))
    if h(est) > 0 and h(st) != h(est):
        r *= min(1.0, h(st) / h(est))
    return n - r, True


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    path, mode, base, out = a[0], 'restart_each', 'norestart', None
    tree, edir, norm = None, None, False
    i = 1
    while i < len(a):
        if a[i] == '--tree': tree = (a[i + 1], a[i + 2]); i += 3; continue
        if a[i] == '--estimate-base-from': edir = a[i + 1]; i += 2; continue
        if a[i] == '--norm-node-time': norm = True; i += 1; continue
        if a[i] == '--mode': mode = a[i + 1]; i += 2
        elif a[i] == '--base': base = a[i + 1]; i += 2
        elif a[i] == '-o': out = a[i + 1]; i += 2
        else: sys.exit('unknown option ' + a[i])
    out = out or os.path.join(os.path.dirname(path), 'idle_vs_speedup_%s%s%s.png' % (mode, '_tree' if tree else '', '_nodetime' if norm else ''))

    rows = {}
    for r in csv.DictReader(open(path)):
        rows.setdefault(r['instance'], {})[r['mode']] = r
    pts, skipped, n_est = [], [], 0
    for inst, d in rows.items():
        try:
            idle = float(d[base]['idle_pct'])
            s = float(d[mode]['kernel_nodes_per_s']) / float(d[base]['kernel_nodes_per_s'])
            if tree:
                rl, bl = find_log(tree[0], inst, mode), find_log(tree[1], inst, base)
                rs, bs = stats(rl), stats(bl)
                el = find_log(edir, inst, base) if edir else None
                tr, _ = tree_nodes(rs, None)
                tb, est = tree_nodes(bs, stats(el) if el else None)
                if tr is None or tb is None or tb <= 0:
                    raise ValueError
                kt_r = float(d[mode]['nodes']) / float(d[mode]['kernel_nodes_per_s'])
                kt_b = float(d[base]['nodes']) / float(d[base]['kernel_nodes_per_s'])
                s = (tr / kt_r) / (tb / kt_b)
                n_est += est
        except (KeyError, ValueError, ZeroDivisionError, TypeError):
            skipped.append(inst)
            continue
        raw = s
        if norm:
            try:
                kt = lambda r: float(r['nodes']) / float(r['kernel_nodes_per_s'])
                tpn = lambda r: kt(r) * (1 - float(r['idle_pct']) / 100) / float(r['nodes'])
                s = raw * tpn(d[mode]) / tpn(d[base])
            except (KeyError, ValueError, ZeroDivisionError, TypeError):
                skipped.append(inst)
                continue
        pts.append((idle, s, inst, raw))
    pts.sort()
    T = next(iter(rows.values()))[base]['T']

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK2)
    ax.set_yscale('log')
    ax.grid(True, which='major', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    # bound: continuous curve + the discrete idle points
    xs = [x / 10 for x in range(0, 996)]
    ax.plot(xs, [100 / (100 - x) for x in xs], color=ORANGE, linewidth=2, zorder=2,
            label='max speedup = 100 / (100 − idle)')
    if norm:
        ax.scatter([p[0] for p in pts], [p[3] for p in pts], s=14, color='#b5b5b5', edgecolor='none', zorder=3,
                   label='raw measured speedup (before normalization)')
    # measured dots
    n0 = sum(1 for p in pts if p[0] < 1)
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=34, color=BLUE, edgecolor='white',
               linewidth=1.2, zorder=4, label='%s: %s, %s ÷ %s, %d instances\n(%d of them at < 1%% idle overlap at 1.00×)%s' % (
                   'normalized' if norm else 'measured',
                   'distinct nodes/s at the minimum node time of the two runs' if norm else 'distinct nodes/s (each node counted once)', mode, base, len(pts), n0,
                   '\n%s distinct nodes estimated for %d instances (see script)' % (base, n_est) if n_est else ''))
    ax.set_xlim(-2, 102)
    ymin = min([0.8] + [p[1] * 0.85 for p in pts] + ([p[3] * 0.85 for p in pts] if norm else []))
    ax.set_ylim(ymin, 300)
    ticks = [t for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75) if t > ymin] + [1, 1.5, 2, 3, 5, 10, 20, 50, 100, 200]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: '%g×' % v))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: '%g%%' % v))
    ax.set_xlabel('mean idle without restart (% of block time)', color=INK)
    ax.set_ylabel('speedup (distinct nodes/s%s, log scale)' % (', same node time' if norm else ''), color=INK)
    ax.set_title(('Idle bound vs speedup at equal node time' if norm else 'Idle bound vs measured speedup') + ' — %s vs %s, %s s, A100 216 blocks' % (mode, base, T),
                 color=INK, fontsize=11, loc='left')
    leg = ax.legend(loc='upper left', frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(out)
    fig.savefig(os.path.splitext(out)[0] + '.pdf')

    # table to stdout
    above = [p for p in pts if p[1] > 100 / (100 - p[0]) * 1.02]
    print('written: %s (+ .pdf)%s' % (out, '  [%d base tree counts estimated]' % n_est if tree else ''))
    print('instances %d, skipped %d; above the bound (>2%%): %s' % (len(pts), len(skipped),
          ', '.join('%s %.2f vs %.2f' % (p[2].split('__')[1], p[1], 100 / (100 - p[0])) for p in above) or 'none'))
    hi = [p for p in pts if p[0] >= 10]
    if hi:
        import math
        r = [p[1] / (100 / (100 - p[0])) for p in hi]
        print('idle >= 10%%: %d instances, geomean measured/bound = %.3f, min %.2f, max %.2f' %
              (len(hi), math.exp(sum(map(math.log, r)) / len(r)), min(r), max(r)))


if __name__ == '__main__':
    main()
