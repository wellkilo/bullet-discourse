#!/usr/bin/env python3
"""Coordinate and subordinate relations at the joints of explanatory answers (descriptive, defined after labelling).

Groups the seven round-1 labels by nuclearity in Rhetorical Structure Theory: parallel (P), sequence (S) and contrast
(X) relate co-equal units (multinuclear, here "coordinate"); elaboration (E) and implication-bearing relations (I)
relate a satellite to its nucleus ("subordinate"); N and U are neither. The grouping was not part of the
preregistered rules, which concern I only.

1. Label shares at each kind of boundary: model list items and model prose sentences with the sampling weights
   (answer-level, as in the preregistered estimand, and boundary-level, as sums over boundaries need), the GUM
   anchors labelled by our annotators (unweighted), and GUM's own eRST labels for every bullet and sentence boundary
   of its written documents (results/gum_relation_vs_connective.json). Intervals: stratified bootstrap of the labelled
   boundaries, 95% percentile.
2. The composition of the joints of answers, period by period: of all boundaries between list items and between
   prose sentences in the sampling frame of answer_link_budget.py, the expected share that is coordinate and the
   share that is implication-bearing, from the pooled boundary-level rates. Within-item sentence boundaries are not
   labelled; they are left out, and a sensitivity variant gives them the prose distribution. As the rates are pooled
   over periods, changes over time come from answer structure alone. Intervals join the label bootstrap with a
   bootstrap of conversations (2026: prompts); changes between periods use the same label draw in both periods.
3. The same composition for each 2026 model on the shared prompts (point estimates).
Usage (in analysis_pivot/):
  python3 -I scripts/relation_structure.py data_raw data_frozen/arena_140k_2026-11-03/arena_all.jsonl.gz \
      model_boundary_annotation adjudication_app/saved/adjudication.csv results/relation_structure.json [--boot 1000]"""
import collections, json, operator, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import answer_link_budget as A                     # noqa: E402
import score_boundary_annotation as S              # noqa: E402

SEED = 20261123
CLASSES = ('P', 'S', 'X', 'E', 'I', 'N', 'U')
PRED = {'coordinate': lambda l: l in ('P', 'S', 'X'), 'subordinate': lambda l: l in ('E', 'I'),
        **{c: (lambda l, c=c: l == c) for c in CLASSES}}
GUM_CLASS = {'independent': 'P', 'sequence': 'S', 'contrast': 'X', 'elaboration': 'E', 'implication': 'I'}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(q * (len(xs) - 1) + (0.999 if q > 0.5 else 0))))]


def iv(v, reps, scale=100, nd=1):
    return [round(scale * v, nd), round(scale * pct(reps, 0.025), nd), round(scale * pct(reps, 0.975), nd)]


def label_rows(ann_dir, adj_path, est):
    key = {c['case']: c for c in json.load(open(os.path.join(ann_dir, 'boundary_key_RESEARCHER_ONLY.json')))['cases']}
    W = json.load(open(os.path.join(ann_dir, 'sample_weights.json')))
    return S.wrows(key, W, A.consensus(ann_dir, adj_path), est), W


def shares(rows, W, est):
    """{(kind, group): share} for model items, model sentences (weighted) and GUM anchors (unweighted)."""
    out = {}
    for kind in ('item', 'sentence'):
        rs = [r for r in rows if r['kind'] == kind]
        for g, p in PRED.items():
            out[(kind, g)] = S.wshare(rs, W, est, p)[0]
    gum = [r for r in rows if r['kind'] == 'gum']
    for g, p in PRED.items():
        out[('gum', g)] = sum(p(r['lab']) for r in gum) / len(gum)
    return out


def draws(rows, W, est, R, seed):
    by = collections.defaultdict(list)
    for r in rows:
        by[r['stratum']].append(r)
    rnd = random.Random(seed); out = []
    for _ in range(R):
        rr = [rs[rnd.randrange(len(rs))] for rs in by.values() for _ in rs]
        out.append(shares(rr, W, est))
    return out


def comp(ni, npr, nw, r):
    """Shares of joints from totals of item (ni), prose (npr) and within-item (nw) boundaries and rates r."""
    J = ni + npr; Jw = J + nw
    return dict(item_share=ni / J,
                coordinate=(r['ci'] * ni + r['cp'] * npr) / J, implication=(r['ri'] * ni + r['rp'] * npr) / J,
                coordinate_within_as_prose=(r['ci'] * ni + r['cp'] * (npr + nw)) / Jw,
                implication_within_as_prose=(r['ri'] * ni + r['rp'] * (npr + nw)) / Jw)


def main():
    argv = list(sys.argv[1:]); R = 1000
    if '--boot' in argv:
        i = argv.index('--boot'); R = int(argv[i + 1]); del argv[i:i + 2]
    root, frozen, ann_dir, adj_path, outp = argv[:5]
    res = dict(note=__doc__.split('Usage')[0].strip(), boot=R, seed=SEED)

    # 1. label shares at each kind of boundary
    for est, nb in (('answer', 2000), ('boundary', R)):
        rows, W = label_rows(ann_dir, adj_path, est)
        pt = shares(rows, W, est); dr = draws(rows, W, est, nb, SEED + (0 if est == 'answer' else 1))
        res['shares_' + est] = {k: {g: iv(pt[(k, g)], [d[(k, g)] for d in dr]) for g in PRED}
                                for k in ('item', 'sentence', 'gum')}
        res['shares_' + est]['n'] = {k: sum(r['kind'] == k for r in rows) for k in ('item', 'sentence', 'gum')}
        if est == 'boundary':
            bpt, bdr = pt, dr
    g = json.load(open(os.path.join(os.path.dirname(outp), 'gum_relation_vs_connective.json')))['by_boundary']
    ge = {}
    for k, name in (('item-bullet', 'bullet'), ('sentence', 'sentence')):
        v = g[k]; ge[name] = dict(n=v['n'], **{GUM_CLASS[c]: v[c]['share'] for c in GUM_CLASS})
        # from the counts, not from the rounded shares (summing rounded shares gave 92.1% for 185/201 = 92.0%)
        cnt = {GUM_CLASS[c]: v[c]['n'] for c in GUM_CLASS}
        assert sum(cnt.values()) == v['n']
        ge[name]['coordinate'] = round(100.0 * sum(cnt[c] for c in 'PSX') / v['n'], 1)
        ge[name]['subordinate'] = round(100.0 * sum(cnt[c] for c in 'EI') / v['n'], 1)
        u = v['unmarked']; ge[name + '_unmarked'] = dict(n=u['n'], **{GUM_CLASS[c]: u[c] for c in GUM_CLASS})
        ge[name + '_unmarked']['coordinate'] = round(sum(ge[name + '_unmarked'][c] for c in 'PSX'), 1)
    res['gum_erst'] = ge

    # 2. composition of the joints of answers, by period
    rate = lambda s: dict(ci=s[('item', 'coordinate')], cp=s[('sentence', 'coordinate')],
                          ri=s[('item', 'I')], rp=s[('sentence', 'I')])
    rp0 = rate(bpt); rd = [rate(d) for d in bdr]
    C = A.corpus(root, frozen)
    rnd = random.Random(SEED + 2); reps = {}; point = {}
    for per in A.PERIODS:
        cl = collections.defaultdict(lambda: [0, 0, 0])
        for a in C[per]:
            v = cl[a['cluster']]; v[0] += a['item'] + a['item_x']; v[1] += a['prose']; v[2] += a['within']
        cols = list(zip(*cl.values())); n = len(cols[0])
        point[per] = comp(sum(cols[0]), sum(cols[1]), sum(cols[2]), rp0)
        reps[per] = []
        for b in range(R):
            ig = operator.itemgetter(*[rnd.randrange(n) for _ in range(n)])
            reps[per].append(comp(sum(ig(cols[0])), sum(ig(cols[1])), sum(ig(cols[2])), rd[b]))
        # list answers and prose answers apart (point)
        for lab, sel in (('list_answers', True), ('prose_answers', False)):
            xs = [a for a in C[per] if a['list'] == sel]
            point[per][lab] = comp(sum(a['item'] + a['item_x'] for a in xs), sum(a['prose'] for a in xs),
                                   sum(a['within'] for a in xs), rp0) if xs else None
    keys = ('item_share', 'coordinate', 'implication', 'coordinate_within_as_prose', 'implication_within_as_prose')
    res['joints'] = {per: {**{k: iv(point[per][k], [x[k] for x in reps[per]]) for k in keys},
                           **{lab: {k: round(100 * point[per][lab][k], 1) for k in keys} if point[per][lab] else None
                              for lab in ('list_answers', 'prose_answers')}}
                     for per in A.PERIODS}
    res['joints_change_vs_2023'] = {per: {k: iv(point[per][k] - point['2023'][k],
                                               [x[k] - y[k] for x, y in zip(reps[per], reps['2023'])])
                                          for k in keys if k != 'item_share'} for per in A.PERIODS[1:]}

    # 3. each 2026 model on the shared prompts (point)
    pm = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    for a in C['2026']:
        v = pm[a['model']]; v[0] += a['item'] + a['item_x']; v[1] += a['prose']; v[2] += a['within']; v[3] += 1; v[4] += a['list']
    res['models_2026'] = {m: dict(answers=v[3], list_share=round(100 * v[4] / v[3], 1),
                                  item_joints_per_answer=round(v[0] / v[3], 2), prose_joints_per_answer=round(v[1] / v[3], 2),
                                  **{k: round(100 * x, 1) for k, x in comp(v[0], v[1], v[2], rp0).items()})
                          for m, v in sorted(pm.items())}
    res['rates_boundary_level'] = {k: round(100 * x, 2) for k, x in rp0.items()}
    with open(outp, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ('shares_answer', 'gum_erst', 'joints', 'joints_change_vs_2023',
                                          'rates_boundary_level')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
