#!/usr/bin/env python3
"""Lists in model answers over time, 2022-2025: one set of measures (those of Figure 3b and of ling_profile.py) on every
public source of model answers (temporal_sources.py). Descriptive.

Per answer: whether it holds a list (two or more item lines, as in Figure 3b), length, the share of its words in list
lines, headings, bold spans, tables, numbered lists, label items, items of two or more sentences, item boundaries that
open with a linking connective, and causal connectives per 100 words.
Question types: the Figure 3b rule (prompt of at most 40 words that sets no format); HC3 questions, which repeat the
ELI5 title in the body, are typed by the same patterns without the length cap, as in Figure 3b.
WildChat holds scripted traffic (one templated request recurs hundreds of times in 2025), so at most three of its
answers are kept per prompt opening (first eight words). Arena data keep the Figure 3b rule unchanged.
Groups: each Arena release and HC3 by question type; WildChat by half-year; AlpacaEval and arena-hard by model, with
the model's release month; families by Arena release; and list-versus-prose votes in each Arena release.
Intervals: 95% cluster bootstrap over prompts or conversations (--boot, default 500).
Usage: python3 -I temporal_profile.py data_raw arena140k_frozen.jsonl.gz out.json [--boot 500] [--sources a,b,...]"""
import collections, json, math, os, random, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ling_profile as lp            # noqa: E402
import temporal_sources as ts        # noqa: E402

ITEM = re.compile(r'^\s{0,12}(?:[-*•+]\s+|\d{1,2}[.)]\s+)')
NUM = re.compile(r'^\s{0,12}\d{1,2}[.)]\s+')
HEAD = re.compile(r'^\s{0,3}(#{1,6}\s+\S|(\*\*|__)[^*_]{2,80}(\*\*|__):?\s*$)')
TABLE_SEP = re.compile(r'^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$')
BOLD = re.compile(r'(\*\*|__)(?=\S)(.+?)(?<=\S)\1')
EXPL = ('why', 'how-mech', 'explain')
WC_CAP = 3          # WildChat holds scripted, templated requests; keep at most three answers per prompt opening
LEN_BINS = ((25, 100), (100, 200), (200, 400), (400, 800), (800, 100000))
Q_LOOSE = [x for x in lp.Q if x[0] != 'enumerate']


def qtype_of(source, prompt):
    if not prompt:
        return None
    if source in ('hc3', 'hc3_human'):
        for n, rx in Q_LOOSE:
            if rx.search(prompt):
                return n
        return None
    return lp.qtype(prompt)


def feats(resp):
    lines, fence, clean = resp.split('\n'), False, []
    for l in lines:
        if l.strip().startswith('```'):
            fence = not fence; continue
        if not fence:
            clean.append(l)
    words = len(resp.split())
    item_lines = [l for l in clean if ITEM.match(l)]
    has_list = len(item_lines) >= 2
    list_words = sum(len(ITEM.sub('', l).split()) for l in item_lines)
    f = dict(words=words, list=has_list, numbered=sum(bool(NUM.match(l)) for l in item_lines) >= 2,
             heading=any(HEAD.match(l) for l in clean), table=any(TABLE_SEP.match(l) for l in clean),
             bold=len(BOLD.findall(resp)), list_word_share=list_words / words if words else 0.0,
             causal=len(lp.CAUSAL_IN.findall(resp.lower())))
    items = labels = multi = bounds = linked = 0
    if has_list:
        lists, _ = lp.md_lists(resp)
        for ls in lists:
            toks = [lp.tokenize(' '.join(it['text'])) for it in ls['items']]
            toks = [t for t in toks if any(map(lp.is_word, t))]
            for t in toks:
                items += 1; isl, rest, colon = lp.label_split(t); labels += isl and colon
                multi += lp.n_sentences(t) >= 2
            for a, b in zip(toks, toks[1:]):
                isl, rest, _ = lp.label_split(b)
                o = lp.opener(b) or (lp.opener(rest) if isl else None)
                bounds += 1; linked += o in lp.LINKING
    f.update(items=items, labels=labels, multi=multi, bounds=bounds, linked=linked)
    return f


def boot(clusters, num, den, B, seed=11):
    """clusters: dict id -> list of feature dicts. num/den: functions of a feature dict. Percent with 95% interval."""
    pcs = []
    for v in clusters.values():
        d = sum(den(x) for x in v)
        if d:
            pcs.append((sum(num(x) for x in v), d))
    if not pcs:
        return None
    est = 100 * sum(a for a, _ in pcs) / sum(b for _, b in pcs)
    if B <= 0 or len(pcs) < 5:
        return [round(est, 1), None, None, len(pcs)]
    rnd = random.Random(seed); vals = []
    for _ in range(B):
        s = rnd.choices(pcs, k=len(pcs)); dd = sum(b for _, b in s)
        vals.append(100 * sum(a for a, _ in s) / dd if dd else 0)
    vals.sort()
    return [round(est, 1), round(vals[int(.025 * B)], 1), round(vals[int(.975 * B) - 1], 1), len(pcs)]


def summary(rows, B):
    cl = collections.defaultdict(list)
    for r in rows:
        cl[r['cluster']].append(r)
    with_list = [r for r in rows if r['list']]
    one = lambda x: 1
    res = dict(answers=len(rows), clusters=len(cl),
               list_rate=boot(cl, lambda x: x['list'], one, B),
               numbered_rate=boot(cl, lambda x: x['numbered'], one, B),
               heading_rate=boot(cl, lambda x: x['heading'], one, B),
               table_rate=boot(cl, lambda x: x['table'], one, B),
               bold_per_100_words=boot(cl, lambda x: x['bold'], lambda x: x['words'], B),
               causal_per_100_words=boot(cl, lambda x: x['causal'], lambda x: x['words'], B),
               label_items=boot(cl, lambda x: x['labels'], lambda x: x['items'], B),
               multi_sentence_items=boot(cl, lambda x: x['multi'], lambda x: x['items'], B),
               linked_item_boundaries=boot(cl, lambda x: x['linked'], lambda x: x['bounds'], B),
               words_median=st.median([r['words'] for r in rows]) if rows else None,
               words_median_with_list=st.median([r['words'] for r in with_list]) if with_list else None,
               words_median_without_list=st.median([r['words'] for r in rows if not r['list']]) if len(with_list) < len(rows) else None,
               list_word_share_mean=round(100 * st.mean([r['list_word_share'] for r in with_list]), 1) if with_list else None,
               items_per_list_answer=round(sum(r['items'] for r in with_list) / len(with_list), 1) if with_list else None)
    bins = {}
    for lo, hi in LEN_BINS:
        T = [r for r in rows if lo <= r['words'] < hi]
        if len(T) >= 20:
            c2 = collections.defaultdict(list)
            for r in T:
                c2[r['cluster']].append(r)
            bins['%d-%d' % (lo, hi)] = boot(c2, lambda x: x['list'], one, B)
    res['list_rate_by_length'] = bins
    return res


def logit_fit(X, y, iters=25):
    """Logistic regression by Newton steps (no numpy). Returns coefficients and standard errors."""
    k = len(X[0]); b = [0.0] * k
    for _ in range(iters):
        g = [0.0] * k; H = [[0.0] * k for _ in range(k)]
        for xi, yi in zip(X, y):
            z = sum(bj * xj for bj, xj in zip(b, xi)); p = 1 / (1 + math.exp(-max(-30, min(30, z))))
            for j in range(k):
                g[j] += (yi - p) * xi[j]
                for l in range(k):
                    H[j][l] += p * (1 - p) * xi[j] * xi[l]
        inv = invert(H); step = [sum(inv[j][l] * g[l] for l in range(k)) for j in range(k)]
        b = [bj + sj for bj, sj in zip(b, step)]
        if max(abs(s) for s in step) < 1e-8:
            break
    se = [math.sqrt(max(inv[j][j], 0)) for j in range(k)]
    return b, se


def invert(M):
    n = len(M); A = [row[:] + [float(i == j) for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c])); A[c], A[p] = A[p], A[c]
        piv = A[c][c] or 1e-12
        A[c] = [v / piv for v in A[c]]
        for r in range(n):
            if r != c:
                f = A[r][c]; A[r] = [v - f * w for v, w in zip(A[r], A[c])]
    return [row[n:] for row in A]


def preference(rows, B):
    """List-versus-prose battles on explanatory prompts: share of decided votes won by the list answer, overall and by
    which answer is longer, and a logistic model of the list answer's win on log(list words / prose words)."""
    by = collections.defaultdict(dict)
    for r in rows:
        if r['pair'] and r['q'] in EXPL:
            by[r['pair']][r['side']] = r
    pairs = []
    for pid, d in by.items():
        if set(d) != {'a', 'b'}:
            continue
        a, b = d['a'], d['b']
        if a['list'] == b['list'] or a['win'] is None:
            continue
        L, P = (a, b) if a['list'] else (b, a)
        pairs.append(dict(win=L['win'], ratio=math.log(max(L['words'], 1) / max(P['words'], 1)), cl=pid))
    if not pairs:
        return None
    cl = {p['cl']: [p] for p in pairs}
    shorter = {k: v for k, v in cl.items() if v[0]['ratio'] < 0}
    longer = {k: v for k, v in cl.items() if v[0]['ratio'] > 0}
    res = dict(pairs=len(pairs), list_wins=boot(cl, lambda x: x['win'], lambda x: 1, B),
               list_longer=len(longer), list_wins_when_longer=boot(longer, lambda x: x['win'], lambda x: 1, B),
               list_shorter=len(shorter), list_wins_when_shorter=boot(shorter, lambda x: x['win'], lambda x: 1, B))
    if len(pairs) >= 30:
        b, se = logit_fit([[1.0, p['ratio']] for p in pairs], [p['win'] for p in pairs])
        p0 = 1 / (1 + math.exp(-b[0]))
        res['logit'] = dict(intercept=round(b[0], 3), intercept_se=round(se[0], 3), log_length_ratio=round(b[1], 3),
                            log_length_ratio_se=round(se[1], 3), list_win_at_equal_length=round(100 * p0, 1),
                            ci_at_equal_length=[round(100 / (1 + math.exp(-(b[0] - 1.96 * se[0]))), 1),
                                                round(100 / (1 + math.exp(-(b[0] + 1.96 * se[0]))), 1)])
    return res


def half(d):
    return d[:4] + ('H1' if d[5:7] <= '06' else 'H2') if d and len(d) >= 7 else None


def main():
    root, frozen, out = sys.argv[1], sys.argv[2], sys.argv[3]
    B = int(sys.argv[sys.argv.index('--boot') + 1]) if '--boot' in sys.argv else 500
    want = sys.argv[sys.argv.index('--sources') + 1].split(',') if '--sources' in sys.argv else None
    pq_path = os.path.join(root, 'arena_100k', 'arena-explorer-preference-100k.parquet')
    pq100 = os.path.exists(pq_path) and os.path.getsize(pq_path) == 380088205      # complete file only
    wcpq = bool([f for f in os.listdir(os.path.join(root, 'wildchat_parquet')) if f.endswith('.ok')]) \
        if os.path.isdir(os.path.join(root, 'wildchat_parquet')) else False
    loaders = [('hc3', lambda: ts.hc3(root)), ('arena55k', lambda: ts.arena55k(root)),
               ('arena100k', lambda: ts.arena100k_parquet(root) if pq100 else ts.arena100k(root)),
               ('arena140k', lambda: ts.arena140k(frozen)), ('expert5k', lambda: ts.expert5k(root)),
               ('wildchat', lambda: ts.wildchat_parquet(root) if wcpq else ts.wildchat(root)), ('alpaca', lambda: ts.alpaca(root)), ('arenahard', lambda: ts.arenahard(root))]
    ah_prompts = {}
    for ver in ('v0.1', 'v2.0'):
        qp = os.path.join(root, 'arena_hard', 'arena-hard-' + ver, 'question.jsonl')
        if os.path.exists(qp):
            for line in open(qp, encoding='utf-8'):
                q = json.loads(line)
                ah_prompts[q.get('uid') or q.get('question_id')] = ts.text_of(q.get('prompt') or (q.get('turns') or [{}])[0].get('content'))
    rows = []; seen = set(); counts = collections.Counter(); templ = collections.Counter(); capped = 0
    for name, load in loaders:
        if want and name not in want:
            continue
        for r in load():
            if r['source'].startswith('arenahard') and not r['prompt']:
                r['prompt'] = ah_prompts.get(r['cluster'].split(':', 1)[1])
            key = (r['source'], r['cluster'], r['side'], r['model'], (r['resp'] or '')[:50])
            if key in seen or not r['resp'] or len(r['resp'].split()) < 25:
                continue
            if r['source'] == 'wildchat':      # automated traffic: at most WC_CAP answers per prompt opening
                tkey = ' '.join((r['prompt'] or '').lower().split()[:8])
                templ[tkey] += 1
                if templ[tkey] > WC_CAP:
                    capped += 1; continue
            seen.add(key)
            f = feats(r['resp']); f.update({k: r[k] for k in ('source', 'cluster', 'pair', 'side', 'model', 'family',
                                                             'date', 'date_kind', 'win')})
            f['q'] = qtype_of(r['source'], r['prompt'])
            rows.append(f); counts[r['source']] += 1
        print('loaded', name, dict(counts), flush=True)
    res = dict(wildchat_capped=capped, note='Descriptive; see the docstring of temporal_profile.py for every rule. Percent values are '
                    '[estimate, low, high, clusters].', boot=B, answers_by_source=dict(counts))
    # 1. each Arena release, HC3 and WildChat by question type
    res['by_source_and_type'] = {}
    for src in ('hc3', 'hc3_human', 'arena55k', 'arena100k', 'arena140k', 'expert5k', 'wildchat'):
        S = [r for r in rows if r['source'] == src]
        if not S:
            continue
        d = {}
        dates = sorted(r['date'] for r in S if r['date'])
        d['dates'] = [dates[0], dates[len(dates) // 2], dates[-1]] if dates else None
        d['models'] = len({r['model'] for r in S})
        for g, sel in (('explanatory', lambda r: r['q'] in EXPL), ('why', lambda r: r['q'] == 'why'),
                       ('how-mech', lambda r: r['q'] == 'how-mech'), ('explain', lambda r: r['q'] == 'explain'),
                       ('how-to', lambda r: r['q'] == 'how-to'), ('enumerate', lambda r: r['q'] == 'enumerate'),
                       ('all', lambda r: True)):
            T = [r for r in S if sel(r)]
            if len(T) >= 20:
                d[g] = summary(T, B)
        res['by_source_and_type'][src] = d
        print('summarized', src, flush=True)
    # 2. WildChat by half-year and model line
    W = [r for r in rows if r['source'] == 'wildchat']
    res['wildchat_by_half'] = {}
    for h in sorted({half(r['date']) for r in W if half(r['date'])}):
        T = [r for r in W if half(r['date']) == h]
        d = {'all': summary(T, B), 'models': collections.Counter(r['model'] for r in T).most_common(6)}
        E = [r for r in T if r['q'] in EXPL]
        if len(E) >= 20:
            d['explanatory'] = summary(E, B)
        res['wildchat_by_half'][h] = d
    # 3. fixed prompts: per model
    res['fixed_prompt_models'] = {}
    for src in ('alpaca', 'arenahard_v0.1', 'arenahard_v2.0'):
        S = [r for r in rows if r['source'] == src]
        d = {}
        for m in sorted({r['model'] for r in S}):
            T = [r for r in S if r['model'] == m]
            E = [r for r in T if r['q'] in EXPL]
            d[m] = dict(release=T[0]['date'], family=T[0]['family'], all=summary(T, 0),
                        explanatory=summary(E, 0) if len(E) >= 10 else None)
        res['fixed_prompt_models'][src] = d
    # 4. families in each Arena release, explanatory prompts
    res['family_by_source'] = {}
    for src in ('arena55k', 'arena100k', 'arena140k', 'expert5k'):
        S = [r for r in rows if r['source'] == src and r['q'] in EXPL]
        d = {}
        for fam_ in sorted({r['family'] for r in S}):
            T = [r for r in S if r['family'] == fam_]
            if len(T) >= 30:
                d[fam_] = summary(T, 0)
        res['family_by_source'][src] = d
    # 5. votes
    res['preference'] = {src: preference([r for r in rows if r['source'] == src], B)
                         for src in ('arena55k', 'arena100k', 'arena140k', 'expert5k')}
    # 6. Arena 55k by release month of the later model in the battle (the battle cannot be older)
    A = [r for r in rows if r['source'] == 'arena55k' and r['date']]
    res['arena55k_by_later_release'] = {}
    for h in sorted({half(r['date']) for r in A}):
        T = [r for r in A if half(r['date']) == h and r['q'] in EXPL]
        if len(T) >= 30:
            res['arena55k_by_later_release'][h] = summary(T, 0)
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()
