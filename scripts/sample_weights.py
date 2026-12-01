#!/usr/bin/env python3
"""Sampling weights for the model cases of model_boundary_annotation/, so that the scores can be read for the population
the sample was drawn from (score_boundary_annotation.py --weights).

How build_model_boundary_sample.py drew a model case, within each stratum (period x question type; for 2026 also
GPT-6 vs other models; prose sentence pairs in strata of their own): a conversation (2026: a prompt) uniformly at
random, then one of its m qualifying answers uniformly, then one of that answer's k qualifying boundaries uniformly.
A boundary's inclusion probability is therefore (n / N) / (m k), with N conversations in the stratum and n drawn, so
  - for the share of all boundaries in the stratum (boundary-level estimand), the weight is m * k;
  - for the mean over answers of each answer's share (answer-level estimand), the weight is m;
and strata are combined in proportion to their population totals (boundaries, or answers), which the key records
in its "pool". m and k are not in the key, so this script rebuilds the candidate frame with the builder's own
functions from the same data and finds every sampled case in it; a case counts as found only if re-rendering it from
the frame reproduces the text the annotators see, character for character.
GUM anchors are a simple random sample of boundaries and get weight 1.
Usage (in analysis_pivot/):
  python3 -I scripts/sample_weights.py data_raw model_boundary_annotation/boundary_key_RESEARCHER_ONLY.json \
      --frozen data_frozen/arena_140k_2026-11-03/arena_all.jsonl.gz model_boundary_annotation/sample_weights.json"""
import collections, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_model_boundary_sample as B   # noqa: E402


def stratum(c):
    if c['source'] != 'model':
        return 'gum'
    if c.get('unit') == 'sentence':
        return 'prose %s %s' % (c['period'], c['qtype'])
    if c['period'] == '2026':
        return '2026 %s %s' % (c['qtype'], c['group26'])
    return '%s %s' % (c['period'], c['qtype'])


def main():
    root, keyp, out = sys.argv[1], sys.argv[2], sys.argv[-1]
    frozen = sys.argv[sys.argv.index('--frozen') + 1]
    raw = open(keyp, 'rb').read(); K = json.loads(raw)
    cases = [c for c in K['cases'] if c['source'] == 'model']
    P = B.period_rows(root, frozen); rows26 = B.api2026_rows(root)
    items = {per: B.candidates_from_rows(P[per]) for per in ('2023', '2024', '2025')}
    items['2026'] = B.candidates_from_rows(rows26)
    prose = {per: B.prose_candidates(P[per]) for per in ('2023', '2024', '2025')}
    prose['2026'] = B.prose_candidates(rows26)

    def groups(A, q, per, grp=None):
        """conversation (2026: prompt) -> its qualifying answers, as the builder grouped them."""
        g = collections.OrderedDict()
        for c in A[q]:
            if per == '2026' and grp is not None and c['row']['side'].startswith('openrouter__gpt-6') != (grp == 'gpt6'):
                continue
            g.setdefault(c['row']['id'], []).append(c)
        return g

    cache, res, bad = {}, {}, []
    for c in cases:
        per, q, unit = c['period'], c['qtype'], c.get('unit', 'item')
        gk = (unit, per, q, c.get('group26'))
        if gk not in cache:
            cache[gk] = groups(prose[per] if unit == 'sentence' else items[per], q, per,
                               c.get('group26') if unit == 'item' else None)
        conv = cache[gk].get(c['conversation_id'], [])
        ans = [a for a in conv if a['row']['side'] == c['side']]
        found = None
        if len(ans) == 1:
            a = ans[0]
            if unit == 'item':
                li, kx = c['list_index'], c['k'] - 1
                if (li, kx) in a['cands'] and B.render_arena(a, li, kx) == c['text']:
                    found = a
            else:
                if any(B.render_prose(a, pi, si) == c['text'] for pi, si in a['cands']):
                    found = a
        if not found:
            bad.append(c['case']); continue
        m, k = len(conv), len(found['cands'])
        res[str(c['case'])] = dict(stratum=stratum(c), m=m, k=k, w_boundary=m * k, w_answer=m)
    for c in K['cases']:
        if c['source'] == 'human':
            res[str(c['case'])] = dict(stratum='gum', m=1, k=1, w_boundary=1, w_answer=1, doc=c['doc'])
    pool = K['pool']
    totals = {}
    for s in sorted({v['stratum'] for v in res.values()}):
        p = pool.get(s) or {}
        totals[s] = dict(boundaries=p.get('boundaries'), answers=p.get('answers'),
                         sampled=sum(v['stratum'] == s for v in res.values()))
    missing = [s for s, t in totals.items() if s != 'gum' and not (t['boundaries'] and t['answers'])]
    doc = dict(note='Sampling weights for score_boundary_annotation.py --weights (see sample_weights.py). '
                    'w_boundary = m*k for the share of all boundaries in a stratum, w_answer = m for the mean over answers; '
                    'strata combine in proportion to their population boundaries or answers (strata).',
               key_sha256=hashlib.sha256(raw).hexdigest(), strata=totals, cases=res, not_found=bad)
    json.dump(doc, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    ks = [v['k'] for v in res.values() if v['stratum'] != 'gum']
    print(json.dumps(dict(model_cases=len(cases), found=len(cases) - len(bad), not_found=bad[:20],
                          strata_without_totals=missing, k_median=sorted(ks)[len(ks) // 2], k_max=max(ks),
                          m_counts=collections.Counter(v['m'] for v in res.values() if v['stratum'] != 'gum')),
                     ensure_ascii=False))
    if bad or missing:
        sys.exit('some cases were not found in the rebuilt frame, or a stratum has no population totals')


if __name__ == '__main__':
    main()
