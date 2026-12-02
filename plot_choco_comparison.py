#!/usr/bin/env python3
"""Plots for Turbo vs upstream Choco 4.10.18 (MZC 2024, 1200 s), from the same data as compare_choco_upstream.py.

usage: plot_choco_comparison.py CHOCO_CSV OUT_PREFIX [--exclude FAMILY ...] LABEL=SUMMARY_CSV:MODE [...]

Writes OUT_PREFIX.png and OUT_PREFIX.pdf with three panels:
  (a) proved instances (OPTIMAL/UNSAT) vs time, log x  (Turbo: time_s; Choco: solveTime)
  (b) objective quality: share of optimisation instances whose best objective is within a relative gap x of the
      best objective found by ANY config shown (no solution = never)
  (c) head to head, first Turbo config vs each Choco config: better / tie / worse objective per instance
"""
import sys, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_choco_upstream import load_choco, load_turbo, has_sol, cmp, PROVED

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']   # categorical slots 1..6, fixed order
TEXT, TEXT2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'


def main():
    a = sys.argv[1:]
    if len(a) < 3:
        sys.exit(__doc__)
    choco, prefix, rest = load_choco(a[0]), a[1], a[2:]
    excl = set()
    while rest and rest[0] == '--exclude':
        excl.add(rest[1]); rest = rest[2:]
    turbos = [load_turbo(s) for s in rest]
    insts = sorted(i for i in set().union(*[t[3] for t in turbos]) if i.split('__')[0] not in excl and i in choco)
    cfgs = [(t[0], t[3]) for t in turbos] + \
           [(c, {i: choco[i].get(c) for i in insts}) for c in ('choco1-free', 'choco1-model', 'choco64')]
    kind = {i: next(t[3][i]['kind'] for t in turbos if i in t[3]) for i in insts}

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': TEXT2, 'xtick.color': TEXT2,
                         'ytick.color': TEXT2, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={'width_ratios': [1.15, 1.15, 1]})

    # (a) proved vs time
    ends = {}
    for k, (lab, d) in enumerate(cfgs):
        ts = sorted(max(d[i]['time'] or 0.0, 0.01) for i in insts if d.get(i) and d[i]['status'] in PROVED)
        xs, ys = [0.01], [0]
        for n, t in enumerate(ts, 1):
            xs += [t, t]; ys += [n - 1, n]
        xs.append(1200); ys.append(len(ts))
        ax[0].plot(xs, ys, color=SERIES[k], lw=2, label=lab)
        ends.setdefault(len(ts), []).append(lab)
    for n, labs in ends.items():   # one end label per final count, so equal counts do not overlap
        ax[0].annotate('%s  %d' % (', '.join(labs), n), (1200, n), xytext=(4, 0), textcoords='offset points',
                       va='center', fontsize=8, color=TEXT, annotation_clip=False)
    ax[0].set_xscale('log'); ax[0].set_xlim(0.1, 1200)
    ax[0].set_xlabel('time (s, log)'); ax[0].set_ylabel('instances proved (OPTIMAL or UNSAT)')
    ax[0].set_title('(a) proofs over time', loc='left', color=TEXT)

    # (b) objective quality profile
    opt = [i for i in insts if kind[i] in ('minimize', 'maximize')]
    gaps = {lab: [] for lab, _ in cfgs}
    for i in opt:
        objs = [d[i]['obj'] for _, d in cfgs if d.get(i) and has_sol(d[i]) and d[i]['obj'] is not None]
        if not objs:
            continue
        best = min(objs) if kind[i] == 'minimize' else max(objs)
        for lab, d in cfgs:
            x = d.get(i)
            if not x or not has_sol(x) or x['obj'] is None:
                gaps[lab].append(math.inf)
            else:
                gaps[lab].append(abs(x['obj'] - best) / max(abs(best), 1))
    n_opt = len(next(iter(gaps.values())))
    grid = [0] + [10 ** (e / 20) for e in range(-80, 21)]          # 0, 1e-4 .. 10
    for k, (lab, _) in enumerate(cfgs):
        g = gaps[lab]
        ys = [100 * sum(v <= x for v in g) / n_opt for x in grid]
        ax[1].plot([1e-4] + grid[1:], ys, color=SERIES[k], lw=2, label=lab)
    ax[1].set_xscale('log'); ax[1].set_xlim(1e-4, 10); ax[1].set_ylim(0, 100)
    ax[1].set_xlabel('relative gap to the best objective found by any config (log; leftmost = gap 0)')
    ax[1].set_ylabel('%% of the %d optimisation instances' % n_opt)
    ax[1].set_title('(b) objective quality profile (higher = better)', loc='left', color=TEXT)
    ax[1].legend(frameon=False, loc='upper left', fontsize=8)

    # (c) head to head
    t0lab, t0 = cfgs[0] if len(turbos) == 1 else cfgs[len(turbos) - 1]
    rows = []
    for c in ('choco1-free', 'choco1-model', 'choco64'):
        w = t = l = 0
        for i in insts:
            r = cmp(t0.get(i), choco[i].get(c), kind[i])
            if r is None:
                continue
            w += r == 1; t += r == 0; l += r == -1
        rows.append((c, w, t, l))
    cols = [('Turbo %s better' % t0lab, SERIES[0]), ('tie', '#bdbdbd'), ('Choco better', SERIES[1])]
    for y, (c, *vals) in enumerate(rows):
        left = 0
        for (name, col), v in zip(cols, vals):
            ax[2].barh(y, v, left=left, color=col, edgecolor='white', linewidth=2, height=0.55,
                       label=name if y == 0 else None)
            if v >= 4:
                ax[2].text(left + v / 2, y, str(v), ha='center', va='center', fontsize=8,
                           color='white' if col != '#bdbdbd' else TEXT)
            left += v
    ax[2].set_yticks(range(len(rows))); ax[2].set_yticklabels([r[0] for r in rows]); ax[2].invert_yaxis()
    ax[2].set_xlabel('instances (both without a solution left out)')
    ax[2].set_title('(c) Turbo %s vs each Choco config' % t0lab, loc='left', color=TEXT)
    ax[2].legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
    for x in ax:
        x.grid(True, color=GRID, lw=0.6); x.set_axisbelow(True)
    ax[2].grid(False, axis='y')
    fig.suptitle('Turbo (A100, 216 blocks) vs upstream Choco 4.10.18 (aion EPYC), MZC 2024, 1200 s, %d instances%s'
                 % (len(insts), ' (excluded: %s)' % ', '.join(sorted(excl)) if excl else ''), color=TEXT, x=0.01,
                 ha='left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig('%s.%s' % (prefix, ext), dpi=150)
    print('written: %s.png (+ .pdf); optimisation instances in (b): %d' % (prefix, n_opt))


if __name__ == '__main__':
    main()
