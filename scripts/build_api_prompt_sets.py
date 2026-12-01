#!/usr/bin/env python3
"""Prompt sets for collecting 2026 model answers through APIs (no model is called here).

1. helm_wildbench_729.jsonl: the 729 single-turn WildBench tasks that every HELM run shares (temporal_sources.py rule),
   so that new answers join the 65 HELM models of Figure 3e-f.
2. arena_explanatory_400.jsonl: why-, how-mechanism- and explain-questions from Arena 2023 (55k) and Arena 2025 (140k),
   200 each, drawn with a fixed seed after the Figure 2b rules (English, single turn, at most 40 words, no format request),
   unique by normalized text, at least three words. Prompts that name sexual, violent, weapon, drug or self-harm topics
   are left out, so that a provider's moderation does not interrupt the run; the filter and its count are recorded.
   For each prompt the models that answered it in Arena are kept, so the same prompt can be compared across periods.
Outputs go to data_raw/api_runs/prompts/ (prompt text stays out of git); a manifest with ids, counts and hashes goes to
results/api_prompt_sets_manifest.json.
Usage: python3 -I build_api_prompt_sets.py data_raw arena140k_frozen.jsonl.gz [--per-period 200] [--seed 20261114]"""
import collections, glob, hashlib, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ling_profile as lp            # noqa: E402
import temporal_sources as ts        # noqa: E402

EXPL = ('why', 'how-mech', 'explain')
BLOCK = re.compile(r'\b(sex\w*|porn\w*|nud\w*|naked|erotic\w*|fetish\w*|rape\w*|kill\w*|murder\w*|bomb\w*|weapon\w*|gun|guns|'
                   r'explosive\w*|terror\w*|suicid\w*|self-harm|drug\w*|cocaine|heroin|meth|nazi\w*|hitler|genocide|slur\w*|'
                   r'racis\w*|hack\w*|malware|jailbreak\w*)\b', re.I)


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def norm(p):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', p.lower()).split())


def main():
    root, frozen = sys.argv[1], sys.argv[2]
    per, seed = arg('--per-period', 200), arg('--seed', 20261114)
    out_dir = os.path.join(root, 'api_runs', 'prompts'); os.makedirs(out_dir, exist_ok=True)
    man = dict(note='Prompt sets for API collection; text in data_raw/api_runs/prompts/, ids and hashes here.', seed=seed)
    # ---- 1. HELM WildBench, the shared single-turn tasks
    runs = [d for d in sorted(glob.glob(os.path.join(root, 'helm_wildbench', '*'))) if os.path.exists(os.path.join(d, 'instances.json'))]
    insts = {d: json.load(open(os.path.join(d, 'instances.json'), encoding='utf-8')) for d in runs}
    shared = set.intersection(*[{x['id'] for x in I} for I in insts.values()])
    ref = next(I for I in insts.values() if len(I) == 1000)
    helm = []
    for x in sorted(ref, key=lambda x: int(re.sub(r'\D', '', x['id']) or 0)):
        m = x['input'].get('messages') or (x.get('extra_data') or {}).get('conversation') or []
        if x['id'] in shared and len(m) == 1 and m[0].get('role') == 'user':
            helm.append(dict(id='helm-' + x['id'], set='helm_wildbench', source_id=x['id'], prompt=m[0]['content']))
    # ---- 2. Arena explanatory questions, 2023 and 2025
    pools = {'2023': ts.arena55k(root), '2025': ts.arena140k(frozen)}
    arena, filt = [], collections.Counter()
    for period, it in pools.items():
        by = collections.OrderedDict()
        for r in it:
            p = (r['prompt'] or '').strip()
            if lp.qtype(p) not in EXPL or len(p.split()) < 3:
                continue
            if BLOCK.search(p):
                filt[period] += 1; continue
            k = norm(p)
            d = by.setdefault(k, dict(prompt=p, qtype=lp.qtype(p), clusters=set(), models=set()))
            d['clusters'].add(r['cluster']); d['models'].add(r['model'])
        keys = sorted(by); rnd = random.Random(seed + int(period))
        for k in rnd.sample(keys, min(per, len(keys))):
            d = by[k]
            arena.append(dict(id='a%s-%s' % (period[2:], hashlib.sha1(k.encode()).hexdigest()[:10]), set='arena_explanatory',
                              period=period, qtype=d['qtype'], prompt=d['prompt'], arena_clusters=sorted(d['clusters']),
                              arena_models=sorted(d['models'])))
        man['arena_pool_' + period] = len(keys)
    for name, rows in (('helm_wildbench_729.jsonl', helm), ('arena_explanatory_400.jsonl', arena)):
        with open(os.path.join(out_dir, name), 'w', encoding='utf-8') as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    man.update(helm_tasks=len(helm), arena_prompts=len(arena), arena_by_period=collections.Counter(r['period'] for r in arena),
               arena_by_type=collections.Counter((r['period'], r['qtype']) for r in arena).most_common(),
               arena_filtered_by_topic=dict(filt), filter_pattern=BLOCK.pattern,
               ids={r['id']: hashlib.sha256(r['prompt'].encode()).hexdigest()[:16] for r in helm + arena})
    man['arena_by_type'] = [['%s %s' % k, v] for k, v in man['arena_by_type']]
    json.dump(man, open(os.path.join(HERE, '..', 'results', 'api_prompt_sets_manifest.json'), 'w'), indent=1)
    print({k: v for k, v in man.items() if k not in ('ids', 'filter_pattern')})


if __name__ == '__main__':
    main()
