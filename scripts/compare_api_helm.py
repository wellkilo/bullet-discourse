#!/usr/bin/env python3
"""Anchor check for the API collection: models we re-ran through an API that HELM also ran on the same 729 WildBench
tasks. If our setting reproduces HELM's, the format rates on the same prompts should agree; a gap measures how much the
provider, model snapshot or serving stack changes the answers, and bounds how far 2026 API answers can be compared with
the HELM answers of earlier models.

For each anchor pair, on the prompts both sides answered: list, heading and table rates (temporal_profile.feats, the rules
of the paper), median words, the paired difference API minus HELM with a 95% bootstrap interval over prompts (2,000 draws,
fixed seed), and the per-prompt agreement and Cohen's kappa of the list indicator.
Output: results/api_vs_helm_anchors.json.
Usage: python3 -I compare_api_helm.py DATA_RAW"""
import json, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import temporal_profile as tp    # noqa: E402
import temporal_sources as ts    # noqa: E402

# API answer file (full/helm/<file>.jsonl)  ->  HELM model name (run directory minus the provider prefix)
ANCHORS = {'siliconflow__DeepSeek-V3': 'deepseek-v3',
           'siliconflow__DeepSeek-R1': 'deepseek-r1-0528',
           'siliconflow__Qwen2.5-72B': 'qwen2.5-72b-instruct-turbo',
           'siliconflow__GLM-4.5-Air': 'glm-4.5-air-fp8'}
KEYS = ('list', 'heading', 'table')


def boot(a, b, n=2000, seed=7):
    rnd = random.Random(seed); idx = range(len(a)); out = []
    for _ in range(n):
        s = [rnd.choice(idx) for _ in idx]
        out.append(sum(a[i] - b[i] for i in s) / len(s))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n) - 1]


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    root = sys.argv[1]
    want = set(ANCHORS.values()); helm = {}
    for r in ts.helm_wildbench(root):
        if r['model'] in want:
            helm.setdefault(r['model'], {})[r['cluster'].split(':', 1)[1]] = r['resp']
    out = {}
    for f, hm in ANCHORS.items():
        p = os.path.join(root, 'api_runs', 'full', 'helm', f + '.jsonl')
        if not os.path.exists(p) or hm not in helm:
            continue
        api = {}
        for l in open(p, encoding='utf-8'):
            r = json.loads(l)
            if r.get('ok') and r['answer'].strip():
                api[r['id'].replace('helm-', '', 1)] = r['answer']
        ids = sorted(set(api) & {k for k, v in helm[hm].items() if v.strip()})
        if len(ids) < 50:
            continue
        A = [tp.feats(api[i]) for i in ids]; H = [tp.feats(helm[hm][i]) for i in ids]
        row = dict(helm_model=hm, n=len(ids), words_api=st.median(x['words'] for x in A), words_helm=st.median(x['words'] for x in H))
        for k in KEYS:
            a = [int(bool(x[k])) for x in A]; b = [int(bool(x[k])) for x in H]
            lo, hi = boot(a, b)
            row[k] = dict(api=100 * sum(a) / len(a), helm=100 * sum(b) / len(b), diff=100 * (sum(a) - sum(b)) / len(a),
                          ci=[100 * lo, 100 * hi], agree=100 * sum(x == y for x, y in zip(a, b)) / len(a), kappa=kappa(a, b))
        out[f] = row
        L = row['list']
        print('%-38s n=%3d  list %5.1f vs %5.1f (diff %+5.1f [%+.1f, %+.1f], agree %4.1f%%, kappa %.2f)  heading %+5.1f  table %+5.1f  words %d vs %d' % (
            f, row['n'], L['api'], L['helm'], L['diff'], L['ci'][0], L['ci'][1], L['agree'], L['kappa'],
            row['heading']['diff'], row['table']['diff'], row['words_api'], row['words_helm']))
    json.dump(out, open(os.path.join(HERE, '..', 'results', 'api_vs_helm_anchors.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
