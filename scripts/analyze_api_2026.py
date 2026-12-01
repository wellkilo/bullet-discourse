#!/usr/bin/env python3
"""Format profile of the 2026 API answers (run_api_answers.py), set against earlier answers to
the same prompts.

Answers come from data_raw/api_runs/full/ (xAI, SiliconFlow) and data_raw/api_runs/or_full/ (OpenRouter).
1. HELM WildBench, 729 single-turn tasks: per API model the list, heading and table rates (temporal_profile.feats, the
   rules of the paper) with Wilson 95% intervals, median words, mean output and reasoning tokens, refusals, answers cut at
   the output limit (and how many of those hold no list, which bounds what the cut can hide); next to the 65
   HELM models of Figure 3e-f (results/followup_analyses.json, G_helm_models), grouped by release half-year.
2. Arena explanatory questions, 400 (200 asked in 2023, 200 in 2025): the same rates for each API model, and for the
   answers the Arena models gave to the same prompts at the time (matched by normalized prompt text, each prompt weighted
   once: the mean over its original answers), so the 2026 answers are compared with earlier answers to identical questions.
Output: results/api_2026_summary.json; prints the tables used in the report.
Usage: python3 -I analyze_api_2026.py DATA_RAW ARENA140K_FROZEN.jsonl.gz"""
import collections, glob, json, math, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import temporal_profile as tp    # noqa: E402
import temporal_sources as ts    # noqa: E402

KEYS = ('list', 'heading', 'table')
# file tag -> (display name, company, role, thinking as run)
META = {'xai__grok-4.20-nr': ('grok-4.20 (non-reasoning)', 'xAI', '2026', 'off'),
        'xai__grok-4.20-r': ('grok-4.20 (reasoning)', 'xAI', '2026', 'on'),
        'xai__grok-4.7': ('grok-4.7', 'xAI', '2026', 'on'),
        'siliconflow__DeepSeek-V4-Pro': ('DeepSeek-V4-Pro', 'DeepSeek', '2026', 'on, budget 8,192'),
        'siliconflow__DeepSeek-V4-Flash': ('DeepSeek-V4-Flash', 'DeepSeek', '2026', 'on, budget 8,192'),
        'siliconflow__Qwen3.5-122B': ('Qwen3.5-122B-A10B', 'Qwen', '2026', 'on, budget 8,192'),
        'siliconflow__Qwen3.8-27B-nothink': ('Qwen3.8-27B (thinking off)', 'Qwen', '2026', 'off'),
        'siliconflow__Kimi-K2.6': ('Kimi-K2.6', 'Moonshot', '2026', 'on, budget 8,192'),
        'siliconflow__GLM-5.3': ('GLM-5.3', 'Zhipu', '2026', 'on, budget 8,192'),
        'siliconflow__DeepSeek-V3': ('DeepSeek-V3', 'DeepSeek', 'anchor', 'off'),
        'siliconflow__DeepSeek-R1': ('DeepSeek-R1', 'DeepSeek', 'anchor', 'on, budget 8,192'),
        'siliconflow__Qwen2.5-72B': ('Qwen2.5-72B-Instruct', 'Qwen', 'anchor', 'off'),
        'siliconflow__GLM-4.5-Air': ('GLM-4.5-Air', 'Zhipu', 'anchor', 'on, budget 8,192'),
        # through OpenRouter, first-party provider only (data_raw/api_runs/or_full/), thinking as the provider sets it (off:
        # no reasoning tokens reported for any answer)
        'openrouter__claude-haiku-5.5': ('Claude Haiku 5.5', 'Anthropic', '2026', 'on, provider default'),
        'openrouter__claude-sonnet-5.5': ('Claude Sonnet 5.5', 'Anthropic', '2026', 'on, provider default'),
        'openrouter__claude-opus-5.5': ('Claude Opus 5.5', 'Anthropic', '2026', 'on, provider default'),
        'openrouter__gpt-5.4': ('GPT-5.4', 'OpenAI', '2026', 'off, provider default'),
        'openrouter__gpt-5.4-mini': ('GPT-5.4 Mini', 'OpenAI', '2026', 'off, provider default'),
        'openrouter__gpt-6-luna': ('GPT-6 Luna', 'OpenAI', '2026', 'on, provider default'),
        'openrouter__gpt-6.1-sol': ('GPT-6.1 Sol', 'OpenAI', '2026', 'on, provider default'),
        'openrouter__gpt-6.1-terra': ('GPT-6.1 Terra', 'OpenAI', '2026', 'on, provider default'),
        'openrouter__gemini-3.1-flash-lite': ('Gemini 3.1 Flash Lite', 'Google', '2026', 'off, provider default'),
        'openrouter__gemini-3.8-flash': ('Gemini 3.8 Flash', 'Google', '2026', 'on, provider default'),
        'openrouter__gemini-4-hydrogen': ('Gemini 4 Hydrogen', 'Google', '2026', 'on, provider default'),
        'openrouter__gemini-4-carbon': ('Gemini 4 Carbon', 'Google', '2026', 'on, provider default')}
# release month: first public release, as listed by OpenRouter (/api/v1/models, created; checked 2026-11-16) and, for
# grok-4.20, the date in the name the API reports (grok-4.20-0309). Accurate to about a month, like the HELM dates.
RELEASE = {'xai__grok-4.20-nr': '2026-03', 'xai__grok-4.20-r': '2026-03', 'xai__grok-4.7': '2026-09',
           'siliconflow__DeepSeek-V4-Pro': '2026-04', 'siliconflow__DeepSeek-V4-Flash': '2026-04',
           'siliconflow__Qwen3.5-122B': '2026-02', 'siliconflow__Qwen3.8-27B-nothink': '2026-08',
           'siliconflow__Kimi-K2.6': '2026-04', 'siliconflow__GLM-5.3': '2026-08',
           'siliconflow__DeepSeek-V3': '2024-12', 'siliconflow__DeepSeek-R1': '2025-05',
           'siliconflow__Qwen2.5-72B': '2024-09', 'siliconflow__GLM-4.5-Air': '2025-07',
           'openrouter__claude-haiku-5.5': '2026-10', 'openrouter__claude-sonnet-5.5': '2026-09',
           'openrouter__claude-opus-5.5': '2026-09', 'openrouter__gpt-5.4': '2026-03', 'openrouter__gpt-5.4-mini': '2026-03',
           'openrouter__gpt-6-luna': '2026-09', 'openrouter__gpt-6.1-sol': '2026-09', 'openrouter__gpt-6.1-terra': '2026-10',
           'openrouter__gemini-3.1-flash-lite': '2026-05', 'openrouter__gemini-3.8-flash': '2026-09',
           'openrouter__gemini-4-hydrogen': '2026-11', 'openrouter__gemini-4-carbon': '2026-11'}


def run_path(root, s, tag):
    """The answer file of one model and prompt set: OpenRouter runs sit in api_runs/or_full/, the rest in api_runs/full/."""
    return os.path.join(root, 'api_runs', 'or_full' if tag.startswith('openrouter__') else 'full', s, tag + '.jsonl')


def wilson(k, n, z=1.96):
    if not n:
        return [0, 0]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]


def norm(p):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', p.lower()).split())


def load(path):
    ok, refused, failed = {}, set(), set()
    for l in open(path, encoding='utf-8'):
        r = json.loads(l)
        if r.get('ok') and r.get('finish_reason') == 'error':
            failed.add(r['id'])      # the stream broke off (OpenRouter finish_reason "error"): the answer is incomplete
        elif r.get('ok') and r.get('finish_reason') == 'content_filter':
            refused.add(r['id'])     # the provider's filter stopped the answer
        elif r.get('ok'):
            ok[r['id']] = r
        elif r.get('blocked') or r.get('http') in (403, 451) or r.get('error') == "KeyError('choices')":
            refused.add(r['id'])     # provider refused the prompt (content filter); the one KeyError('choices') record, an
                                     # error object in a 200 response, was checked: Gemini PROHIBITED_CONTENT
        else:
            failed.add(r['id'])
    return ok, refused - set(ok), failed - set(ok) - refused


def profile(recs, n_target):
    F = [tp.feats(r['answer']) for r in recs if r['answer'].strip()]
    n = len(F); out = dict(n=n, coverage=100 * n / n_target)
    out['empty'] = sum(not r['answer'].strip() for r in recs)   # thinking used the whole output limit, no visible answer
    for k in KEYS:
        c = sum(bool(x[k]) for x in F); out[k] = 100 * c / n if n else 0; out[k + '_ci'] = wilson(c, n)
    out['words_median'] = st.median(x['words'] for x in F) if F else 0
    U = [r.get('usage') or {} for r in recs]
    out['prompt_tokens_mean'] = st.mean((u.get('prompt') or 0) for u in U) if U else 0
    out['out_tokens_mean'] = st.mean((u.get('completion') or 0) for u in U) if U else 0
    out['reasoning_tokens_mean'] = st.mean((u.get('reasoning') or 0) for u in U) if U else 0
    out['hit_limit'] = 100 * sum(r.get('finish_reason') == 'length' for r in recs) / max(1, len(recs))
    # answers with text that stopped at the output limit (kept as cut); a list could have followed the cut, so the list rate
    # is a lower bound by at most cut_nolist / n
    cut = [r for r in recs if r['answer'].strip() and r.get('finish_reason') == 'length']
    out['cut'] = len(cut); out['cut_nolist'] = sum(not tp.feats(r['answer'])['list'] for r in cut)
    out['temperature_dropped'] = sum(bool(r.get('temperature_dropped')) for r in recs)
    return out, F


def main():
    root, frozen = sys.argv[1], sys.argv[2]
    prompts = {s: [json.loads(l) for l in open(os.path.join(root, 'api_runs', 'prompts', f), encoding='utf-8')]
               for s, f in (('helm', 'helm_wildbench_729.jsonl'), ('arena', 'arena_explanatory_400.jsonl'))}
    res = dict(note='2026 API answers; collected 2026-11-15/17 through xAI, SiliconFlow and OpenRouter (first-party providers only); HELM setting (no system prompt, '
                    'temperature 0 or provider default, 2,000 / 12,000 output tokens).', models={}, helm_history={}, arena_original={})
    period = {p['id']: p['period'] for p in prompts['arena']}
    perprompt = collections.defaultdict(dict)      # arena prompt id -> model -> list indicator
    for tag, (name, co, role, think) in META.items():
        row = dict(name=name, company=co, role=role, thinking=think, release=RELEASE[tag])
        for s in ('helm', 'arena'):
            p = run_path(root, s, tag)
            if not os.path.exists(p):
                continue
            ok, refused, failed = load(p)
            prof, F = profile(list(ok.values()), len(prompts[s]))
            prof.update(refused=len(refused), failed=len(failed),
                        reported=sorted({r.get('model_reported') for r in ok.values()}))
            if s == 'arena':
                for per in ('2023', '2025'):
                    sub = [r for i, r in ok.items() if period.get(i) == per]
                    prof['list_' + per] = 100 * sum(bool(tp.feats(r['answer'])['list']) for r in sub) / max(1, len(sub))
                for i, r in ok.items():
                    perprompt[i][tag] = int(bool(tp.feats(r['answer'])['list']))
            row[s] = prof
        res['models'][tag] = row
    # ---- HELM history (65 models), by release half-year
    G = json.load(open(os.path.join(HERE, '..', 'results', 'followup_analyses.json')))['G_helm_models']
    bins = collections.defaultdict(list)
    for m, d in G.items():
        if not d['release']:
            continue
        y, mo = d['release'].split('-'); bins['%sH%d' % (y, 1 if int(mo) <= 6 else 2)].append((m, d['list'], d['heading'], d['table']))
    res['helm_history'] = {b: dict(n_models=len(v), list_mean=st.mean(x[1] for x in v), list_min=min(x[1] for x in v),
                                   list_max=max(x[1] for x in v), heading_mean=st.mean(x[2] for x in v),
                                   table_mean=st.mean(x[3] for x in v), models=sorted(x[0] for x in v))
                           for b, v in sorted(bins.items())}
    res['helm_history_models'] = {m: dict(release=d['release'], family=d['family'], list=d['list'], heading=d['heading'],
                                          table=d['table']) for m, d in G.items()}
    # ---- Arena: the answers given at the time to the same prompts
    want = {norm(p['prompt']): p for p in prompts['arena']}
    orig = collections.defaultdict(list)
    for it in (ts.arena55k(root), ts.arena140k(frozen)):
        for r in it:
            k = norm((r['prompt'] or '').strip())
            if k in want and r['resp'].strip():
                orig[want[k]['id']].append((r['model'], tp.feats(r['resp'])))
    for per in ('2023', '2025'):
        ids = [p['id'] for p in prompts['arena'] if p['period'] == per and orig.get(p['id'])]
        L = [st.mean(bool(f['list']) for _, f in orig[i]) for i in ids]
        H = [st.mean(bool(f['heading']) for _, f in orig[i]) for i in ids]
        W = [st.median(f['words'] for _, f in orig[i]) for i in ids]
        res['arena_original'][per] = dict(prompts=len(ids), answers=sum(len(orig[i]) for i in ids), list=100 * st.mean(L),
                                          heading=100 * st.mean(H), words_median=st.median(W),
                                          models=collections.Counter(m for i in ids for m, _ in orig[i]).most_common(12))
        # paired: 2026 models vs original answers on the same prompts
        for tag in res['models']:
            a = res['models'][tag].get('arena')
            if not a:
                continue
            pairs = [(perprompt[i][tag], st.mean(bool(f['list']) for _, f in orig[i])) for i in ids if tag in perprompt[i]]
            a['vs_original_' + per] = dict(n=len(pairs), model=100 * st.mean(x for x, _ in pairs), original=100 * st.mean(y for _, y in pairs),
                                           diff=100 * st.mean(x - y for x, y in pairs)) if pairs else None
    json.dump(res, open(os.path.join(HERE, '..', 'results', 'api_2026_summary.json'), 'w'), indent=1, default=list)
    # ---- print
    print('HELM 729')
    for tag, r in res['models'].items():
        h = r.get('helm')
        if h:
            print('  %-28s %-7s n=%3d list %5.1f [%4.1f,%4.1f] head %5.1f tab %5.1f words %4.0f out %5.0f reas %5.0f refused %d failed %d' % (
                r['name'], r['role'], h['n'], h['list'], *h['list_ci'], h['heading'], h['table'], h['words_median'],
                h['out_tokens_mean'], h['reasoning_tokens_mean'], h['refused'], h['failed']))
    for b, v in res['helm_history'].items():
        print('  HELM %s (%d models): list mean %.1f (%.1f-%.1f) heading %.1f table %.1f' % (b, v['n_models'], v['list_mean'], v['list_min'], v['list_max'], v['heading_mean'], v['table_mean']))
    print('Arena 400')
    for per, v in res['arena_original'].items():
        print('  original %s: %d prompts, %d answers, list %.1f heading %.1f words %.0f' % (per, v['prompts'], v['answers'], v['list'], v['heading'], v['words_median']))
    for tag, r in res['models'].items():
        a = r.get('arena')
        if a:
            print('  %-28s n=%3d list %5.1f (2023 prompts %5.1f, 2025 prompts %5.1f) head %5.1f tab %5.1f words %4.0f | vs orig 2023 %+5.1f, 2025 %+5.1f' % (
                r['name'], a['n'], a['list'], a['list_2023'], a['list_2025'], a['heading'], a['table'], a['words_median'],
                (a.get('vs_original_2023') or {}).get('diff', 0), (a.get('vs_original_2025') or {}).get('diff', 0)))


if __name__ == '__main__':
    main()
