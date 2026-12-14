#!/usr/bin/env python3
"""Compare several (subfactor, mode) configurations of the MZC 2024 series at one timeout.
usage: compare_subfactors.py OUT_DIR LABEL=SUMMARY_CSV:MODE [LABEL=SUMMARY_CSV:MODE ...] [--ref LABEL]
  each LABEL picks the rows of SUMMARY_CSV (an analyze_mznc_results.py summary.csv) with mode MODE
  (norestart / restart_each / restartN). Labels "nr sub30", "each sub30"... : the part after the first
  space is the subfactor group (colour), the first word the mode (line style: nr dashed, else solid).
  --ref LABEL: reference for the n/s ratio and for the better/tie/worse counts of the same mode
  (default: the last label of each mode).
Writes OUT_DIR/comparison.md, comparison.csv, subfactor_comparison.png/.pdf (figures) and report.pdf
(table page + figures + per-instance best objective of every configuration).
"""
import csv, math, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
GOOD_BG = '#e3f4e6'
PROVED = ('OPTIMAL', 'UNSAT')


def load(path, mode):
    rows = {}
    for r in csv.DictReader(open(path)):
        if r['mode'] == mode:
            rows[r['instance']] = r
    return rows


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def crashed(r):
    return r is None or r['status'].startswith('CRASH')


def cmp_obj(a, b):
    """+1 if run a is better than run b, -1 worse, 0 tie (proof first, then objective)."""
    pa, pb = a['status'] in PROVED, b['status'] in PROVED
    oa, ob = f(a['best_obj']), f(b['best_obj'])
    if oa is None and ob is None:
        return (pa > pb) - (pa < pb)
    if oa is None:
        return -1
    if ob is None:
        return 1
    if oa != ob:
        better = oa < ob if a['kind'].startswith('min') else oa > ob
        return 1 if better else -1
    if pa != pb:
        return 1 if pa else -1
    return 0


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    out = a[0]
    ref_arg = None
    if '--ref' in a:
        k = a.index('--ref'); ref_arg = a[k + 1]; del a[k:k + 2]
    cfgs = []
    for spec in a[1:]:
        label, rest = spec.split('=', 1)
        path, mode = rest.rsplit(':', 1)
        cfgs.append((label, path, mode, load(path, mode)))
    os.makedirs(out, exist_ok=True)
    labels = [c[0] for c in cfgs]
    data = {c[0]: c[3] for c in cfgs}
    kind_of = lambda l: l.split()[0]
    group_of = lambda l: l.split(' ', 1)[1] if ' ' in l else l
    groups = list(dict.fromkeys(group_of(l) for l in labels))
    color = {g: SLOTS[i % len(SLOTS)] for i, g in enumerate(groups)}
    refs = {}
    for l in labels:
        refs[kind_of(l)] = l                                   # last label of each mode
    if ref_arg:
        refs = {k: ref_arg for k in refs}
    insts = sorted(set.intersection(*[set(d) for d in data.values()]))
    ok = [i for i in insts if not any(crashed(data[l].get(i)) for l in labels)]
    nr_ref = refs.get('nr', labels[0])

    # ---- metrics per configuration
    M = []
    for l in labels:
        d = data[l]
        proved = [i for i in ok if d[i]['status'] in PROVED]
        opt = sum(d[i]['status'] == 'OPTIMAL' for i in ok)
        idle = [f(d[i]['idle_pct']) or 0.0 for i in ok]
        busy10 = sum(x > 10 for x in idle)
        ns = gmean([(f(d[i]['kernel_nodes_per_s']) or 0) / f(data[nr_ref][i]['kernel_nodes_per_s'])
                    for i in ok if f(data[nr_ref][i]['kernel_nodes_per_s'])
                    and f(d[i]['kernel_nodes_per_s'])])
        ref = refs[kind_of(l)]
        b = t = w = 0
        for i in ok:
            c = cmp_obj(d[i], data[ref][i])
            b += c > 0; t += c == 0; w += c < 0
        # best among all configs
        best = sum(all(cmp_obj(d[i], data[o][i]) >= 0 for o in labels) for i in ok)
        M.append(dict(label=l, proved=len(proved), optimal=opt, unsat=len(proved) - opt,
                      idle=sum(idle) / len(idle), idle10=busy10, ns=ns, ref=ref,
                      better=b, tie=t, worse=w, best=best,
                      times=sorted(f(d[i]['time_s']) or f(d[i]['run_s']) or 0.0 for i in proved)))

    # ---- markdown / csv
    hdr = ['config', 'proved', 'OPT', 'UNSAT', 'mean idle %', 'runs idle>10%',
           f'geomean distinct n/s vs {nr_ref}', 'obj vs ref (better/tie/worse)', 'ref', 'best of all']
    rows = [[m['label'], m['proved'], m['optimal'], m['unsat'], f"{m['idle']:.1f}", m['idle10'],
             f"{m['ns']:.3f}", f"{m['better']}/{m['tie']}/{m['worse']}", m['ref'], m['best']] for m in M]
    with open(os.path.join(out, 'comparison.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)
    md = [f'# Subfactor comparison ({len(ok)} instances, crashed ones excluded: '
          f'{len(insts) - len(ok)})', '', 'Sources:', '']
    md += [f'- **{l}**: `{p}` mode `{mo}`' for l, p, mo, _ in cfgs]
    md += ['', '| ' + ' | '.join(hdr) + ' |', '|' + '---|' * len(hdr)]
    md += ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]
    md += ['', '"proved" = OPTIMAL + UNSAT; "obj vs ref" = proof first, then best objective, against the '
           'reference of the same mode; "best of all" = instances where this config is at least as good as '
           'every other one; n/s = distinct tree nodes / kernel time.', '']
    # pairwise matrix
    md += ['## Pairwise better/worse (row vs column)', '',
           '| | ' + ' | '.join(labels) + ' |', '|' + '---|' * (len(labels) + 1)]
    for l in labels:
        cells = []
        for o in labels:
            if o == l:
                cells.append('–'); continue
            c = [cmp_obj(data[l][i], data[o][i]) for i in ok]
            cells.append(f'{sum(x > 0 for x in c)}/{sum(x < 0 for x in c)}')
        md.append(f'| {l} | ' + ' | '.join(cells) + ' |')
    # proved sets
    md += ['', '## Proved instances (OPTIMAL/UNSAT) not proved by every config', '']
    allp = [i for i in ok if all(data[l][i]['status'] in PROVED for l in labels)]
    some = [i for i in ok if any(data[l][i]['status'] in PROVED for l in labels) and i not in allp]
    md += ['| instance | ' + ' | '.join(labels) + ' |', '|' + '---|' * (len(labels) + 1)]
    for i in some:
        md.append(f'| {i} | ' + ' | '.join(
            (f"{f(data[l][i]['time_s']):.0f} s" if data[l][i]['status'] in PROVED else '·') for l in labels) + ' |')
    md += ['', f'Proved by all {len(labels)} configs: {len(allp)} instances.', '']
    # differing objectives
    md += ['## Instances where the best objective differs between configs', '',
           '| instance | kind | ' + ' | '.join(labels) + ' |', '|' + '---|' * (len(labels) + 2)]
    diff = []
    for i in ok:
        objs = [data[l][i]['best_obj'] for l in labels]
        if len(set(objs)) > 1:
            diff.append(i)
            md.append(f"| {i} | {data[labels[0]][i]['kind'][:3]} | " + ' | '.join(
                (('**%g**' if all(cmp_obj(data[l][i], data[o][i]) >= 0 for o in labels) else '%g') % f(data[l][i]['best_obj']))
                if f(data[l][i]['best_obj']) is not None else '–' for l in labels) + ' |')
    open(os.path.join(out, 'comparison.md'), 'w').write('\n'.join(md) + '\n')

    # ---- figures
    def style(ax):
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)

    fig = plt.figure(figsize=(11.7, 8.3))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.3, left=0.06, right=0.98, top=0.9, bottom=0.12)
    T = max(max(m['times'] or [0]) for m in M)
    T = max(T, max(f(data[labels[0]][i]['run_s']) or 0 for i in ok))
    ax = fig.add_subplot(gs[0, :2]); style(ax)
    for m in M:
        ts = [max(t, 0.05) for t in m['times']]
        xs = [0.05] + ts + [T]
        ys = [0] + list(range(1, len(ts) + 1)) + [len(ts)]
        ax.step(xs, ys, where='post', color=color[group_of(m['label'])], lw=2,
                ls='--' if kind_of(m['label']) == 'nr' else '-', label=m['label'])
    ax.set_xscale('log'); ax.set_xlim(0.05, T * 1.1)
    ax.set_xlabel('time (s, log)', fontsize=8, color=INK2); ax.set_ylabel('instances proved', fontsize=8, color=INK2)
    ax.set_title('(a) instances proved (OPTIMAL + UNSAT) vs time', fontsize=10, color=INK, loc='left')
    ax.legend(fontsize=7, frameon=False, ncol=2, loc='upper left')

    def bars(ax, key, title, fmt, ylab, ref_line=None):
        style(ax)
        x, w = range(len(groups)), 0.38
        for k, (kd, hatch) in enumerate((('nr', None), ('each', None))):
            for gi, g in enumerate(groups):
                m = next((m for m in M if m['label'] == f'{kd} {g}'), None)
                if m is None:
                    continue
                v = m[key]
                xx = gi + (k - 0.5) * w
                ax.bar(xx, v, w * 0.92, color=color[g], alpha=0.45 if kd == 'nr' else 1.0,
                       edgecolor=color[g], lw=1)
                ax.text(xx, v, fmt % v, ha='center', va='bottom', fontsize=7, color=INK)
        ax.set_xticks(list(x)); ax.set_xticklabels(groups, fontsize=8)
        ax.set_title(title, fontsize=10, color=INK, loc='left'); ax.set_ylabel(ylab, fontsize=8, color=INK2)
        if ref_line is not None:
            ax.axhline(ref_line, color=INK2, lw=0.8, ls=':')

    ax = fig.add_subplot(gs[0, 2]); bars(ax, 'proved', '(b) proved', '%d', 'instances')
    ax = fig.add_subplot(gs[1, 0]); bars(ax, 'idle', '(c) mean idle', '%.1f', '% of block time')
    ax = fig.add_subplot(gs[1, 1]); bars(ax, 'ns', f'(d) geomean distinct n/s vs {nr_ref}', '%.2f', 'ratio', 1.0)
    ax = fig.add_subplot(gs[1, 2]); style(ax); ax.grid(False)
    yl = [m['label'] for m in M if m['label'] != m['ref']]
    for k, l in enumerate(yl):
        m = next(m for m in M if m['label'] == l)
        left = 0
        for v, c, lab in ((m['better'], '#008a17', 'better'), (m['tie'], '#d0d0d0', 'tie'), (m['worse'], '#ec4647', 'worse')):
            ax.barh(k, v, left=left, color=c, height=0.7, edgecolor='white', lw=2, label=lab if k == 0 else None)
            if v >= 4:
                ax.text(left + v / 2, k, str(v), ha='center', va='center', fontsize=7,
                        color='white' if c != '#d0d0d0' else INK)
            left += v
    ax.set_yticks(range(len(yl))); ax.set_yticklabels([f"{l}\nvs {next(m['ref'] for m in M if m['label']==l)}" for l in yl], fontsize=7)
    ax.invert_yaxis(); ax.set_xlabel('instances', fontsize=8, color=INK2)
    ax.set_title('(e) result vs same-mode reference', fontsize=10, color=INK, loc='left')
    ax.legend(fontsize=7, frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.24))
    fig.suptitle(f'Subfactor comparison, {len(ok)} MZC 2024 instances (crashes excluded); '
                 'light/dashed = no restart, solid = restart_each', fontsize=11, color=INK, x=0.06, ha='left')
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'subfactor_comparison.{ext}'), dpi=150)

    # ---- report.pdf: table page, figure, per-instance pages
    with PdfPages(os.path.join(out, 'report.pdf')) as pdf:
        tf = plt.figure(figsize=(11.7, 8.3)); tf.text(0.05, 0.94, f'Subfactor comparison — {len(ok)} instances', fontsize=14, color=INK)
        tf.text(0.05, 0.9, '\n'.join(f'{l}: {p} [{mo}]' for l, p, mo, _ in cfgs), fontsize=7, color=INK2, va='top')
        ax = tf.add_axes([0.03, 0.35, 0.94, 0.4]); ax.axis('off')
        tb = ax.table(cellText=rows, colLabels=hdr, loc='upper center', cellLoc='center')
        tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.5)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor(GRID)
            if r == 0:
                cell.set_text_props(weight='bold')
        tf.text(0.05, 0.3, md[-len(md):][0] if False else
                '"proved" = OPTIMAL + UNSAT; "obj vs ref": proof first, then best objective, against the same-mode reference;\n'
                '"best of all": instances where the config is at least as good as every other one; n/s = distinct tree nodes / kernel time.',
                fontsize=8, color=INK2, va='top')
        pdf.savefig(tf); plt.close(tf)
        pdf.savefig(fig); plt.close(fig)
        per = 34
        allrows = []
        for i in ok:
            r = [i[:48], data[labels[0]][i]['kind'][:3]]
            for l in labels:
                d = data[l][i]; o = f(d['best_obj'])
                s = '–' if o is None else ('%g' % o)
                if d['status'] in PROVED:
                    s += ' ✓' if d['status'] == 'OPTIMAL' else ' unsat'
                r.append(s)
            allrows.append((i, r))
        for s in range(0, len(allrows), per):
            pf = plt.figure(figsize=(11.7, 8.3))
            pf.text(0.03, 0.96, 'Best objective per configuration (✓ = proved optimal; green = best of all, '
                    'only where configs differ)', fontsize=10, color=INK)
            ax = pf.add_axes([0.01, 0.02, 0.98, 0.92]); ax.axis('off')
            chunk = allrows[s:s + per]
            tb = ax.table(cellText=[r for _, r in chunk], colLabels=['instance', 'kind'] + labels,
                          loc='upper center', cellLoc='right', colWidths=[0.3, 0.04] + [0.66 / len(labels)] * len(labels))
            tb.auto_set_font_size(False); tb.set_fontsize(6.5); tb.scale(1, 1.25)
            for (r, c), cell in tb.get_celld().items():
                cell.set_edgecolor(GRID)
                if r == 0:
                    cell.set_text_props(weight='bold'); continue
                if c == 0:
                    cell._loc = 'left'
                inst = chunk[r - 1][0]
                if c >= 2 and inst in diff:
                    l = labels[c - 2]
                    if all(cmp_obj(data[l][inst], data[o][inst]) >= 0 for o in labels):
                        cell.set_facecolor(GOOD_BG)
            pdf.savefig(pf); plt.close(pf)
    print('\n'.join(md[:len(cfgs) + 8 + len(rows)]))
    print('written:', out)


if __name__ == '__main__':
    main()
