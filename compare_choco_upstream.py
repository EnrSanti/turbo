#!/usr/bin/env python3
"""Compare our Turbo MZC 2024 runs with Talbot's upstream Choco results (lattice-land/bench).

usage: compare_choco_upstream.py CHOCO_CSV OUT_DIR [--exclude FAMILY:REASON ...] LABEL=SUMMARY_CSV:MODE [...]

  CHOCO_CSV  upstream campaign csv, e.g. benchmarks/campaign/aion/org.choco.choco-v4.10.18-mzn2024.csv
  LABEL=SUMMARY_CSV:MODE  one Turbo configuration: rows of SUMMARY_CSV (written by analyze_mznc_results.py)
             whose `mode` column equals MODE, e.g. nr=logs/restart10_.../summary.csv:norestart
  --exclude FAMILY:REASON  leave a problem family out of every count (still listed per instance, marked *).
Writes OUT_DIR/comparison.md and OUT_DIR/comparison.csv.
"""
import csv, os, sys, collections

PROVED = ('OPTIMAL', 'UNSAT')


def num(x):
    try:
        return float(str(x).replace(',', ''))
    except (TypeError, ValueError):
        return None


def choco_name(r):
    if r['problem'] == 'word-equations':  # one .mzn per instance, data = empty.dzn
        stem = os.path.basename(r['model'])
    else:
        stem = os.path.basename(r['data_file'] or r['model'])
    for ext in ('.dzn', '.json', '.mzn'):
        if stem.endswith(ext):
            stem = stem[:-len(ext)]
    return r['problem'] + '__' + stem


def choco_status(r):
    s = r['status']
    if s == 'OPTIMAL_SOLUTION':
        return 'OPTIMAL'
    if s == 'UNSATISFIABLE':
        return 'UNSAT'
    if s == 'SATISFIED':
        return 'SOLVED' if r['method'] == 'satisfy' else 'SAT(timeout)'
    return s or 'UNKNOWN'


def load_choco(path):
    out = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r['threads'] == '64':
            cfg = 'choco64'
        else:
            cfg = 'choco1-' + ('free' if r['search'] == 'free' else 'model')
        st = choco_status(r)
        obj = num(r['objective']) if st not in ('UNKNOWN', 'UNSAT') else None
        out[choco_name(r)][cfg] = dict(status=st, obj=obj, time=num(r['solveTime']), kind=r['method'],
                                       timeout=num(r['timeout_ms']))
    return out


def load_turbo(spec):
    label, rest = spec.split('=', 1)
    path, mode = rest.rsplit(':', 1)
    d = {}
    for r in csv.DictReader(open(path)):
        if r['mode'] != mode:
            continue
        st = r['status']
        obj = num(r['best_obj']) if st not in ('UNKNOWN', 'UNSAT') and not st.startswith('CRASH') else None
        d[r['instance']] = dict(status=st, obj=obj, time=num(r['time_s']), kind=r['kind'],
                                obj_time=num(r['best_obj_time_s']))
    return label, path, mode, d


def has_sol(x):
    return x is not None and (x['obj'] is not None or x['status'] in ('SOLVED', 'OPTIMAL') and x['kind'] == 'satisfy')


def cmp(a, b, kind):
    """+1 if a better than b, -1 if worse, 0 if equal, None if not comparable."""
    sa, sb = has_sol(a), has_sol(b)
    if not sa and not sb:
        return None
    if sa != sb:
        return 1 if sa else -1
    if kind not in ('minimize', 'maximize') or a['obj'] == b['obj']:
        return 0
    return 1 if (a['obj'] < b['obj']) == (kind == 'minimize') else -1


def fmt(x):
    if x is None:
        return '–'
    st = x['status']
    short = {'OPTIMAL': 'OPT', 'SAT(timeout)': 'SAT', 'UNKNOWN': 'UNK', 'UNSAT': 'UNSAT', 'SOLVED': 'SOLVED'}.get(st, st)
    if x['obj'] is not None and x['kind'] != 'satisfy':
        o = x['obj']
        return '%s %s' % (short, int(o) if o == int(o) else o)
    return short


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    choco = load_choco(sys.argv[1])
    out_dir = sys.argv[2]
    rest, excl = sys.argv[3:], {}
    while rest and rest[0] == '--exclude':
        fam, why = rest[1].split(':', 1)
        excl[fam] = why
        rest = rest[2:]
    turbos = [load_turbo(s) for s in rest]
    os.makedirs(out_dir, exist_ok=True)
    ccfgs = ['choco1-free', 'choco1-model', 'choco64']
    tl = [t[0] for t in turbos]
    all_insts = sorted(set().union(*[t[3].keys() for t in turbos]))
    insts = [i for i in all_insts if i.split('__')[0] not in excl]
    missing = [i for i in insts if i not in choco]

    def kind_of(i):
        for t in turbos:
            if i in t[3]:
                return t[3][i]['kind']
        return '?'

    md = []
    md.append('# Turbo (MeluXina A100, 216 blocks) vs upstream Choco 4.10.18 (aion CPU), MZC 2024')
    md.append('')
    md.append('Choco: `%s` (Talbot, lattice-land/bench; timeout %s s; choco1-free = 1 thread free search, '
              'choco1-model = 1 thread model search annotations, choco64 = 64 threads model search). '
              'Different hardware (aion: 2x AMD EPYC ROME 7H12, 128 cores) and the instances are flattened by '
              'MiniZinc with Choco\'s own mzn_lib, so global constraints differ from our fzn.' %
              (os.path.basename(sys.argv[1]),
               '/'.join(sorted({'%g' % (c['timeout'] / 1000) for v in choco.values() for c in v.values() if c['timeout']}))))
    md.append('')
    for t in turbos:
        md.append('- Turbo **%s**: `%s` (mode `%s`, %d instances)' % (t[0], t[1], t[2], len(t[3])))
    if missing:
        md.append('- not in the Choco csv: %s' % ', '.join(missing))
    for fam, why in excl.items():
        n = sum(i.split('__')[0] == fam for i in all_insts)
        md.append('- **excluded from all counts: %s (%d instances)**: %s' % (fam, n, why))
    md.append('- counts below over %d instances' % len(insts))
    md.append('')

    # status counts
    md.append('## Outcome counts')
    md.append('')
    cols = tl + ccfgs
    allst = ['OPTIMAL', 'UNSAT', 'SOLVED', 'SAT(timeout)', 'UNKNOWN']
    get = {}
    for t in turbos:
        for i in insts:
            get[(t[0], i)] = t[3].get(i)
    for c in ccfgs:
        for i in insts:
            get[(c, i)] = choco.get(i, {}).get(c)
    counts = {c: collections.Counter((get[(c, i)] or {'status': 'missing'})['status'] for i in insts) for c in cols}
    extra = sorted({s for c in cols for s in counts[c]} - set(allst))
    md.append('| status | ' + ' | '.join(cols) + ' |')
    md.append('|---|' + '---|' * len(cols))
    for s in allst + extra:
        md.append('| %s | %s |' % (s, ' | '.join(str(counts[c][s]) for c in cols)))
    md.append('| **proved (OPT+UNSAT+SOLVED)** | %s |' % ' | '.join(
        str(counts[c]['OPTIMAL'] + counts[c]['UNSAT'] + counts[c]['SOLVED']) for c in cols))
    md.append('| with a solution | %s |' % ' | '.join(str(sum(has_sol(get[(c, i)]) for i in insts)) for c in cols))
    md.append('')

    # head to head
    md.append('## Head to head: Turbo config vs Choco config')
    md.append('')
    md.append('Per instance: better = better objective, or a solution where the other has none; '
              'equal objective counted as tie. "proved only" = OPTIMAL/UNSAT/SOLVED by one side only.')
    md.append('')
    md.append('| Turbo | Choco | Turbo better | tie | Choco better | proved only by Turbo | proved only by Choco | both proved |')
    md.append('|---|---|---|---|---|---|---|---|')
    for t in tl:
        for c in ccfgs:
            w = l = e = pt = pc = pb = 0
            for i in insts:
                a, b = get[(t, i)], get[(c, i)]
                if a is None or b is None:
                    continue
                r = cmp(a, b, kind_of(i))
                w += r == 1; e += r == 0; l += r == -1
                ap, bp = a['status'] in PROVED + ('SOLVED',), b['status'] in PROVED + ('SOLVED',)
                pt += ap and not bp; pc += bp and not ap; pb += ap and bp
            md.append('| %s | %s | %d | %d | %d | %d | %d | %d |' % (t, c, w, e, l, pt, pc, pb))
    md.append('')

    # best of each side
    md.append('## Best Turbo config vs best Choco config, per instance')
    md.append('')
    md.append('Best objective over the Turbo configs vs best over the 3 Choco configs.')
    md.append('')
    w = l = e = 0
    for i in insts:
        def best(cs):
            b = None
            for c in cs:
                x = get[(c, i)]
                if x is None:
                    continue
                if b is None or cmp(x, b, kind_of(i)) == 1 or (cmp(x, b, kind_of(i)) == 0 and x['status'] in PROVED and b['status'] not in PROVED):
                    b = x
            return b
        a, b = best(tl), best(ccfgs)
        if a is None or b is None:
            continue
        r = cmp(a, b, kind_of(i))
        w += r == 1; e += r == 0; l += r == -1
    md.append('Turbo better **%d**, tie %d, Choco better **%d**.' % (w, e, l))
    md.append('')

    # consistency checks
    md.append('## Consistency checks (possible bugs)')
    md.append('')
    issues = []
    for i in insts:
        k = kind_of(i)
        xs = [(c, get[(c, i)]) for c in cols if get[(c, i)] is not None]
        unsat = [c for c, x in xs if x['status'] == 'UNSAT']
        sol = [c for c, x in xs if has_sol(x)]
        if unsat and sol:
            issues.append('- **%s**: UNSAT for %s but a solution for %s' % (i, ', '.join(unsat), ', '.join(sol)))
        opts = [(c, x) for c, x in xs if x['status'] == 'OPTIMAL' and x['obj'] is not None]
        for c, x in opts:
            for c2, y in xs:
                if y['obj'] is None or c2 == c:
                    continue
                if (k == 'minimize' and y['obj'] < x['obj']) or (k == 'maximize' and y['obj'] > x['obj']):
                    issues.append('- **%s**: %s claims OPTIMAL %g but %s found %g' % (i, c, x['obj'], c2, y['obj']))
    md += issues or ['none']
    md.append('')

    # per instance
    md.append('## Per instance')
    md.append('')
    md.append('| instance | kind | ' + ' | '.join(cols) + ' |')
    md.append('|---|---|' + '---|' * len(cols))
    rows = []
    for t in turbos:
        for i in all_insts:
            get[(t[0], i)] = t[3].get(i)
    for c in ccfgs:
        for i in all_insts:
            get[(c, i)] = choco.get(i, {}).get(c)
    for i in all_insts:
        mark = ' *' if i not in insts else ''
        md.append('| %s%s | %s | %s |' % (i, mark, kind_of(i)[:3], ' | '.join(fmt(get[(c, i)]) for c in cols)))
        row = {'instance': i, 'kind': kind_of(i)}
        for c in cols:
            x = get[(c, i)] or {}
            row[c + '_status'] = x.get('status', '')
            row[c + '_obj'] = '' if x.get('obj') is None else x['obj']
            row[c + '_time_s'] = '' if x.get('time') is None else x['time']
        rows.append(row)
    open(os.path.join(out_dir, 'comparison.md'), 'w').write('\n'.join(md) + '\n')
    with open(os.path.join(out_dir, 'comparison.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print('written: %s/comparison.md, comparison.csv' % out_dir)


if __name__ == '__main__':
    main()
