#!/usr/bin/env python3
"""Where explicit causal marking sits in explanatory answers: list answers against prose answers, and inside list
items against the prose around them.

A surface check beside the relation labels. It counts causal connectives (the lexicon of arena_causal_density.py:
because, therefore, thus, hence, as a result, consequently, which/this/that means, lead(s) to, leading to, led to,
causes, causing, caused, result(s) in, resulting in, due to, in turn, thereby, so that, that's/that is/this is why)
anywhere in an answer, inside a sentence or at its start. Connectives miss most implications at sentence and item
boundaries (GUM: fewer than one in five), so the counts say where explicit marking sits, not how many relations an
answer states.

Frame as answer_link_budget.py: answers of at least 25 words to why, how-mechanism and explain questions, Arena
2023-2025 and the 2026 API answers; a list answer holds two or more item lines. "Inside items" is the text of list
items (lp.md_lists); "prose" is the prose paragraphs outside lists, headings, tables and code (as the boundary
counts). Intervals: bootstrap of conversations (2026: prompts), 95% percentile; within-prompt differences average
over conversations with both a list and a prose answer.
Usage (in analysis_pivot/):
  python3 -I scripts/connective_location.py data_raw data_frozen/arena_140k_2026-11-03/arena_all.jsonl.gz \
      results/connective_location.json [--boot 1000]"""
import collections, json, math, operator, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_model_boundary_sample as B            # noqa: E402
import ling_profile as lp                          # noqa: E402
import temporal_profile as tp                      # noqa: E402
from arena_causal_density import CAUSAL            # noqa: E402

PERIODS = ('2023', '2024', '2025', '2026')
SEED = 20261124
COLS = ('ln', 'lw', 'lc', 'lwi', 'lci', 'lwp', 'lcp', 'pn', 'pw', 'pc', 'pair', 'd', 'e')
PAIR = ('GPT-5.4', 'GPT-6 Luna')


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(q * (len(xs) - 1) + (0.999 if q > 0.5 else 0))))]


def iv(v, reps, nd=2):
    return [round(v, nd), round(pct(reps, 0.025), nd), round(pct(reps, 0.975), nd)]


def answer(resp):
    lists, clean = lp.md_lists(resp)
    it = ' '.join(' '.join(i['text']) for ls in lists for i in ls['items'])
    pr = ' '.join(' '.join(s) for s in B.prose_paragraphs(clean, [(x['start'], x['end']) for x in lists]))
    return dict(w=len(resp.split()), c=len(CAUSAL.findall(resp)), wi=len(it.split()), ci=len(CAUSAL.findall(it)),
                wp=len(pr.split()), cp=len(CAUSAL.findall(pr)), list=bool(tp.feats(resp)['list']))


def corpus(root, frozen):
    P = B.period_rows(root, frozen); P['2026'] = B.api2026_rows(root)
    out = {}
    for per in PERIODS:
        seen, xs = set(), []
        for r in P[per]:
            k = (r['id'], r['side'])
            if k in seen:
                continue
            seen.add(k)
            if lp.qtype(r['prompt']) not in ('why', 'how-mech', 'explain') or len(r['resp'].split()) < 25:
                continue
            xs.append(dict(cluster=str(r['id']), model=r['model'], **answer(r['resp'])))
        out[per] = xs
    return out


def table(xs):
    g = collections.defaultdict(list)
    for a in xs:
        g[a['cluster']].append(a)
    T = {c: [] for c in COLS}
    for k, ys in g.items():
        L = [a for a in ys if a['list']]; P = [a for a in ys if not a['list']]
        v = dict(ln=len(L), lw=sum(a['w'] for a in L), lc=sum(a['c'] for a in L), lwi=sum(a['wi'] for a in L),
                 lci=sum(a['ci'] for a in L), lwp=sum(a['wp'] for a in L), lcp=sum(a['cp'] for a in L),
                 pn=len(P), pw=sum(a['w'] for a in P), pc=sum(a['c'] for a in P), pair=int(bool(L and P)))
        v['d'] = 100 * (v['lc'] / v['lw'] - v['pc'] / v['pw']) if v['pair'] else 0.0
        v['e'] = (v['lc'] / v['ln'] - v['pc'] / v['pn']) if v['pair'] else 0.0
        for c in COLS:
            T[c].append(v[c])
    return T


def measures(s):
    return dict(list_per_100w=100 * s['lc'] / s['lw'], prose_per_100w=100 * s['pc'] / s['pw'],
                all_per_100w=100 * (s['lc'] + s['pc']) / (s['lw'] + s['pw']),
                list_over_prose_per_100w_pct=100 * (s['lc'] / s['lw']) / (s['pc'] / s['pw']),
                list_per_answer=s['lc'] / s['ln'], prose_per_answer=s['pc'] / s['pn'],
                list_share_of_words_in_items=100 * s['lwi'] / s['lw'], list_share_of_connectives_in_items=100 * s['lci'] / s['lc'],
                list_items_per_100w=100 * s['lci'] / s['lwi'], list_prose_parts_per_100w=100 * s['lcp'] / s['lwp'],
                within_prompt_list_minus_prose_per_100w=s['d'] / s['pair'], within_prompt_list_minus_prose_per_answer=s['e'] / s['pair'])


def pearson(x, y):
    mx, my = st.mean(x), st.mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


def fisher(r, n):
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return [round(r, 2), round(math.tanh(z - 1.96 * se), 2), round(math.tanh(z + 1.96 * se), 2)]


def main():
    argv = list(sys.argv[1:]); R = 1000
    if '--boot' in argv:
        i = argv.index('--boot'); R = int(argv[i + 1]); del argv[i:i + 2]
    root, frozen, outp = argv[:3]
    C = corpus(root, frozen); rnd = random.Random(SEED)
    res = dict(note=__doc__.split('Usage')[0].strip(), boot=R, seed=SEED, periods={})
    for per in PERIODS:
        T = table(C[per]); n = len(T['ln']); pt = measures({c: sum(T[c]) for c in COLS})
        reps = collections.defaultdict(list)
        for _ in range(R):
            ig = operator.itemgetter(*[rnd.randrange(n) for _ in range(n)])
            for k, v in measures({c: sum(ig(T[c])) for c in COLS}).items():
                reps[k].append(v)
        res['periods'][per] = dict(answers=len(C[per]), list_answers=sum(T['ln']), prose_answers=sum(T['pn']),
                                   pairs=sum(T['pair']), **{k: iv(v, reps[k]) for k, v in pt.items()})
    # 2026 models on the shared prompts
    by = collections.defaultdict(list)
    for a in C['2026']:
        by[a['model']].append(a)
    M = {}
    for m, xs in sorted(by.items()):
        w = sum(a['w'] for a in xs); c = sum(a['c'] for a in xs); lw = [a for a in xs if a['list']]
        M[m] = dict(answers=len(xs), list_share=round(100 * len(lw) / len(xs), 1), per_100w=round(100 * c / w, 3),
                    per_answer=round(c / len(xs), 3),
                    share_in_items=round(100 * sum(a['ci'] for a in xs) / c, 1) if c else None)
    ls = [M[m]['list_share'] for m in M]
    res['models_2026'] = M
    res['models_2026_correlation'] = dict(models=len(M), note='Pearson r across models, 95% Fisher interval',
                                          list_share_vs_per_100w=fisher(pearson(ls, [M[m]['per_100w'] for m in M]), len(M)),
                                          list_share_vs_per_answer=fisher(pearson(ls, [M[m]['per_answer'] for m in M]), len(M)))
    # GPT-5.4 against GPT-6 Luna on the prompts both answered
    da = {a['cluster']: a for a in by[PAIR[0]]}; db = {a['cluster']: a for a in by[PAIR[1]]}
    both = sorted(set(da) & set(db))
    def pm(ids):
        sa = [da[i] for i in ids]; sb = [db[i] for i in ids]
        f = lambda xs: (100 * sum(a['c'] for a in xs) / sum(a['w'] for a in xs), sum(a['c'] for a in xs) / len(xs))
        (a1, a2), (b1, b2) = f(sa), f(sb)
        return dict(a_per_100w=a1, b_per_100w=b1, a_per_answer=a2, b_per_answer=b2, diff_per_100w=b1 - a1, diff_per_answer=b2 - a2)
    pt = pm(both); reps = collections.defaultdict(list)
    for _ in range(R):
        for k, v in pm([both[rnd.randrange(len(both))] for _ in both]).items():
            reps[k].append(v)
    res['pair'] = dict(models=list(PAIR), prompts=len(both), **{k: iv(v, reps[k], 3) for k, v in pt.items()})
    with open(outp, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    for per in PERIODS:
        p = res['periods'][per]
        print(per, {k: p[k] for k in ('answers', 'pairs', 'list_per_100w', 'prose_per_100w', 'list_per_answer', 'prose_per_answer',
                                      'list_share_of_connectives_in_items', 'list_items_per_100w', 'list_prose_parts_per_100w',
                                      'within_prompt_list_minus_prose_per_100w', 'within_prompt_list_minus_prose_per_answer')})
    print(json.dumps(dict(corr=res['models_2026_correlation'], pair=res['pair']), indent=1))


if __name__ == '__main__':
    main()
