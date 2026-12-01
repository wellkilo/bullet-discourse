#!/usr/bin/env python3
"""How many implication relations an explanation states, list answers against prose answers: the round-1 human rates
(model_boundary_annotation, consensus labels) applied to the boundary counts of every answer in the sampling frame.

Every answer to an explanatory question (why, how-mech, explain; 25 words or more; Arena 2023-2025 and the 2026 API
answers, as build_model_boundary_sample.py selects them) is split into its adjacent-unit boundaries:
  item      two sister list items, both without nested items and of three words or more (the frame of the item rate)
  item_x    other sister-item boundaries (an item with nested items, or one under three words): no rate of their own;
            the item rate is assumed
  within    two adjacent sentences inside one list item, both of three words or more: NOT LABELLED YET; scenarios
  prose     two adjacent sentences of a prose paragraph outside lists, headings, tables and code (the frame of the
            sentence rate)
Expected implication relations of an answer = sum over its boundaries of the rate for that kind. Rates are
boundary-level (each boundary counts once, as the sum needs): item and prose from the round-1 labels with the
sampling weights; within-item boundaries under three scenarios: 0 (no implication inside items), the item rate, and
the prose rate. Intervals join a stratified bootstrap of the labelled boundaries (rates) with a bootstrap of
conversations (Arena) or prompts (2026) in the corpus; 95% percentile intervals.
A list answer holds two or more item lines (temporal_profile.feats, as in Figure 3b).
Descriptive; the rates are estimated on the sampled strata and assumed to hold for every boundary of the same kind.
Usage (in analysis_pivot/):
  python3 -I scripts/answer_link_budget.py data_raw data_frozen/arena_140k_2026-11-03/arena_all.jsonl.gz \
      model_boundary_annotation adjudication_app/saved/adjudication.csv results/answer_link_budget.json [--boot 1000]"""
import collections, csv, json, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_model_boundary_sample as B            # noqa: E402
import ling_profile as lp                          # noqa: E402
import score_boundary_annotation as S              # noqa: E402
import temporal_profile as tp                      # noqa: E402

PERIODS = ('2023', '2024', '2025', '2026')
KINDS = ('item', 'item_x', 'within', 'prose')
SEED = 20261121


def sentence_pairs(text):
    ss = [x.strip() for x in B.SPLIT.split(text) if x.strip()]
    return sum(B.nwords(a) >= 3 and B.nwords(b) >= 3 for a, b in zip(ss, ss[1:]))


def counts(resp):
    """Boundary counts of one answer by kind, its words, and whether it is a list answer."""
    lists, clean = lp.md_lists(resp)
    c = dict.fromkeys(KINDS, 0)
    for ls in lists:
        its = ls['items']
        for a, b in zip(its, its[1:]):
            ok = not a['children'] and not b['children'] and \
                B.nwords(' '.join(a['text'])) >= 3 and B.nwords(' '.join(b['text'])) >= 3
            c['item' if ok else 'item_x'] += 1
        for it in its:
            c['within'] += sentence_pairs(' '.join(it['text']))
    for ss in B.prose_paragraphs(clean, [(x['start'], x['end']) for x in lists]):
        c['prose'] += sum(B.nwords(a) >= 3 and B.nwords(b) >= 3 for a, b in zip(ss, ss[1:]))
    c['words'] = len(resp.split()); c['list'] = bool(tp.feats(resp)['list'])
    return c


def corpus(root, frozen):
    P = B.period_rows(root, frozen); P['2026'] = B.api2026_rows(root)
    out = {}
    for per in PERIODS:
        seen, ans = set(), []
        for r in P[per]:
            k = (r['id'], r['side'])
            if k in seen:
                continue
            seen.add(k)
            q = lp.qtype(r['prompt'])
            if q not in ('why', 'how-mech', 'explain') or len(r['resp'].split()) < 25:
                continue
            ans.append(dict(cluster=str(r['id']), qtype=q, model=r['model'], **counts(r['resp'])))
        out[per] = ans
    return out


def consensus(ann_dir, adj_path):
    a1 = S.read(os.path.join(ann_dir, '..', 'annotation_app', 'saved1', 'annotator1_main.csv'))
    a2 = S.read(os.path.join(ann_dir, '..', 'annotation_app', 'saved2', 'annotator2_main.csv'))
    adj = {int(r['case']): r['label'].strip().upper() for r in csv.DictReader(open(adj_path, encoding='utf-8-sig'))
           if (r.get('label') or '').strip()}
    return {c: a1[c][0] if a1[c][0] == a2[c][0] else adj[c] for c in a1 if a1[c][0] == a2[c][0] or c in adj}


def rate_draws(ann_dir, adj_path, R):
    """Point and R joint bootstrap draws of the boundary-level item and prose implication rates (fractions)."""
    key = {c['case']: c for c in json.load(open(os.path.join(ann_dir, 'boundary_key_RESEARCHER_ONLY.json')))['cases']}
    W = json.load(open(os.path.join(ann_dir, 'sample_weights.json')))
    cons = consensus(ann_dir, adj_path)
    rows = [r for r in S.wrows(key, W, cons, 'boundary') if r['kind'] != 'gum']
    isI = lambda l: l == 'I'
    pt = S.wstats(rows, W, 'boundary', isI)
    by = collections.defaultdict(list)
    for r in rows:
        by[r['stratum']].append(r)
    rnd = random.Random(SEED); draws = []
    for _ in range(R):
        rr = [rs[rnd.randrange(len(rs))] for rs in by.values() for _ in rs]
        s = S.wstats(rr, W, 'boundary', isI); draws.append((s['list_I'], s['sent_I']))
    # exploratory: prose rate in list answers and in prose answers apart (unweighted, small samples)
    sent = [c for c in key.values() if c.get('unit') == 'sentence' and c['case'] in cons]
    split = {str(h): dict(n=len(g), I=sum(cons[c['case']] == 'I' for c in g)) for h in (True, False)
             for g in [[c for c in sent if bool(c.get('has_list')) == h]]}
    return (pt['list_I'], pt['sent_I']), draws, split


def scen(ri, rp):
    return {'within=0': (ri, 0.0, rp), 'within=item rate': (ri, ri, rp), 'within=prose rate': (ri, rp, rp)}


COLS = ('ln', 'lw', 'li', 'lwi', 'lp', 'pn', 'pw', 'pi', 'pwi', 'pp', 'pair', 'd1', 'd2', 'd3', 'e1', 'e2', 'e3')


def cluster_table(ans):
    """One row per conversation (2026: prompt) with the sums the measures need, so that a bootstrap draw only sums
    columns: list answers (ln answers, lw words, li item, lwi within, lp prose boundaries), the same for prose answers,
    and, for clusters with both kinds, the list-minus-prose differences in boundaries per 100 words (d) and per answer (e)."""
    g = collections.defaultdict(list)
    for a in ans:
        g[a['cluster']].append(a)
    T = {c: [] for c in COLS}
    for k, xs in g.items():
        L = [a for a in xs if a['list']]; P = [a for a in xs if not a['list']]
        v = dict(ln=len(L), lw=sum(a['words'] for a in L), li=sum(a['item'] + a['item_x'] for a in L),
                 lwi=sum(a['within'] for a in L), lp=sum(a['prose'] for a in L),
                 pn=len(P), pw=sum(a['words'] for a in P), pi=sum(a['item'] + a['item_x'] for a in P),
                 pwi=sum(a['within'] for a in P), pp=sum(a['prose'] for a in P), pair=int(bool(L and P)))
        for n, (x, y) in enumerate((('li', 'pi'), ('lwi', 'pwi'), ('lp', 'pp')), 1):
            v['d%d' % n] = 100 * (v[x] / v['lw'] - v[y] / v['pw']) if v['pair'] else 0.0
            v['e%d' % n] = (v[x] / v['ln'] - v[y] / v['pn']) if v['pair'] else 0.0
        for c in COLS:
            T[c].append(v[c])
    return T


def measures(s, ri, rp):
    """All reported quantities from column sums s, for the three within-item scenarios."""
    out = {}
    for sn, r in scen(ri, rp).items():
        dot = lambda a, b, c: r[0] * s[a] + r[1] * s[b] + r[2] * s[c]
        ll, pl = dot('li', 'lwi', 'lp'), dot('pi', 'pwi', 'pp')
        m = dict(list_per_answer=ll / s['ln'], prose_per_answer=pl / s['pn'],
                 list_per_100w=100 * ll / s['lw'], prose_per_100w=100 * pl / s['pw'],
                 all_per_100w=100 * (ll + pl) / (s['lw'] + s['pw']))
        m['list_minus_prose_per_100w'] = m['list_per_100w'] - m['prose_per_100w']
        m['list_over_prose_per_100w'] = m['list_per_100w'] / m['prose_per_100w']
        m['list_minus_prose_per_answer'] = m['list_per_answer'] - m['prose_per_answer']
        if s['pair']:
            m['within_prompt_list_minus_prose_per_100w'] = dot('d1', 'd2', 'd3') / s['pair']
            m['within_prompt_list_minus_prose_per_answer'] = dot('e1', 'e2', 'e3') / s['pair']
        out[sn] = m
    return out


def summarise(C, rates, draws, R):
    import operator
    rnd = random.Random(SEED + 1)
    res = dict(structure={}, links={}, change_vs_2023={})
    keep = {}                                   # per period: replicate values of all_per_100w, for changes across periods
    for per in PERIODS:
        A = C[per]; L = [a for a in A if a['list']]; Pr = [a for a in A if not a['list']]
        def struct(g):
            n = len(g); w = sum(a['words'] for a in g)
            return dict(answers=n, words_mean=round(w / n, 1), words_median=st.median(a['words'] for a in g),
                        **{'per_answer_' + k: round(sum(a[k] for a in g) / n, 2) for k in KINDS},
                        **{'per_100w_' + k: round(100 * sum(a[k] for a in g) / w, 2) for k in KINDS},
                        answers_with_within_pct=round(100 * sum(a['within'] > 0 for a in g) / n, 1))
        res['structure'][per] = dict(list_share=round(100 * len(L) / len(A), 1), clusters=len({a['cluster'] for a in A}),
                                     list_answers=struct(L), prose_answers=struct(Pr))
        # within-item implication rate at which list answers would match prose answers (point rates)
        ri, rp = rates; nl, npr = len(L), len(Pr)
        li = sum(a['item'] + a['item_x'] for a in L) / nl; lw_ = sum(a['within'] for a in L) / nl
        lpz = sum(a['prose'] for a in L) / nl; ppz = sum(a['prose'] for a in Pr) / npr
        wl, wp = sum(a['words'] for a in L) / nl, sum(a['words'] for a in Pr) / npr
        res.setdefault('thresholds', {})[per] = dict(
            within_I_pct_for_equal_relations_per_answer=round(100 * (rp * ppz - ri * li - rp * lpz) / lw_, 1),
            within_I_pct_for_equal_relations_per_100w=round(100 * (rp * ppz / wp * wl - ri * li - rp * lpz) / lw_, 1),
            within_share_of_list_answer_boundaries_pct=round(100 * lw_ / (li + lw_ + lpz), 1),
            list_over_prose_words=round(wl / wp, 2))
        T = cluster_table(A); n = len(T['ln'])
        point = measures({c: sum(T[c]) for c in COLS}, *rates)
        reps = collections.defaultdict(list)
        for b in range(R):
            ig = operator.itemgetter(*[rnd.randrange(n) for _ in range(n)])
            for sn, m in measures({c: sum(ig(T[c])) for c in COLS}, *draws[b]).items():
                for k, v in m.items():
                    reps[(sn, k)].append(v)
        keep[per] = ({sn: m['all_per_100w'] for sn, m in point.items()},
                     {sn: reps[(sn, 'all_per_100w')] for sn in point})
        out = {}
        for sn, m in point.items():
            out[sn] = {}
            for k, v in m.items():
                xs = sorted(reps[(sn, k)])
                out[sn][k] = [round(v, 3), round(xs[int(0.025 * (len(xs) - 1))], 3), round(xs[int(0.975 * (len(xs) - 1) + 0.999)], 3)]
            out[sn]['within_prompt_pairs'] = sum(T['pair'])
        res['links'][per] = out
    # the same rate draw b is used in every period, so the ratio of two periods carries only the uncertainty that
    # does not cancel; the rates are pooled over periods, so these changes come from answer structure alone
    for per in PERIODS[1:]:
        res['change_vs_2023'][per] = {}
        for sn in keep[per][0]:
            v = keep[per][0][sn] / keep['2023'][0][sn]
            xs = sorted(x / y for x, y in zip(keep[per][1][sn], keep['2023'][1][sn]))
            res['change_vs_2023'][per][sn] = dict(ratio_all_per_100w=[round(v, 3), round(xs[int(0.025 * (len(xs) - 1))], 3),
                                                                      round(xs[int(0.975 * (len(xs) - 1) + 0.999)], 3)])
    return res


def main():
    argv = list(sys.argv[1:]); R = 1000
    if '--boot' in argv:
        i = argv.index('--boot'); R = int(argv[i + 1]); del argv[i:i + 2]
    root, frozen, ann_dir, adj_path, outp = argv[:5]
    rates, draws, split = rate_draws(ann_dir, adj_path, R)
    C = corpus(root, frozen)
    res = summarise(C, rates, draws, R)
    ri_lo, ri_hi = sorted(d[0] for d in draws)[int(.025 * R)], sorted(d[0] for d in draws)[int(.975 * R) - 1]
    rp_lo, rp_hi = sorted(d[1] for d in draws)[int(.025 * R)], sorted(d[1] for d in draws)[int(.975 * R) - 1]
    doc = dict(note=__doc__.split('Usage')[0].strip(),
               rates=dict(item=[round(100 * rates[0], 2), round(100 * ri_lo, 2), round(100 * ri_hi, 2)],
                          prose=[round(100 * rates[1], 2), round(100 * rp_lo, 2), round(100 * rp_hi, 2)],
                          unit='percent of boundaries, boundary-level, consensus labels',
                          exploratory_prose_I_by_answer_type_unweighted=split),
               boot=R, seed=SEED, **res)
    with open(outp, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    print(json.dumps(dict(rates=doc['rates'], structure={p: {k: v for k, v in doc['structure'][p].items() if k != 'all'}
                                                         for p in PERIODS}), ensure_ascii=False, indent=1))
    for per in PERIODS:
        for sn, v in doc['links'][per].items():
            print(per, sn, {k: v[k] for k in ('list_per_100w', 'prose_per_100w', 'list_over_prose_per_100w',
                                             'list_per_answer', 'prose_per_answer',
                                             'within_prompt_list_minus_prose_per_100w',
                                             'within_prompt_list_minus_prose_per_answer', 'within_prompt_pairs')})


if __name__ == '__main__':
    main()
