#!/usr/bin/env python3
"""Unseen text that an API adds to the prompt, read from the prompt-token counts the APIs report.

A question sent with no system prompt should cost about as many prompt tokens as its text, give or take the tokenizer
and a few template tokens. Reference: GPT-5.4 through OpenRouter (OpenAI's tokenizer), whose count on the "Hi" probe was
the bare message. On the 400 Arena explanatory questions (short English), each model's count is fitted linearly on the
reference count, prompt by prompt:
  - the slope absorbs the tokenizer (Claude counts about 1.46 tokens per OpenAI token);
  - the intercept is a fixed block added to every question (more than 15 tokens: "fixed");
  - a prompt whose count lies more than 15 tokens above the fit got extra text that depends on the question ("varies").
For models whose additions vary, the same check is run on the 729 WildBench tasks against a model with the same
tokenizer (Gemini 4 against Gemini 3.8 Flash), and the list rate is recomputed without the prompts that got extra text.
Claude Opus 5.5, which answered the WildBench tasks only, is checked the same way against Claude Sonnet 5.5 and classed
from that comparison.
Token counts show that text was added, not what it says, and cannot separate an addition of a few tokens from the
chat template. On the long WildBench tasks, tokenizer differences grow with length and code, so the Arena fit is the test.
Output: results/api_prompt_overhead.json (prompt ids and counts, no prompt or answer text).
Usage: python3 -I api_prompt_overhead.py DATA_RAW"""
import json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import temporal_profile as tp                      # noqa: E402
from analyze_api_2026 import META, run_path        # noqa: E402

REF = 'openrouter__gpt-5.4'
SAME_TOKENIZER = {'openrouter__gemini-4-hydrogen': 'openrouter__gemini-3.8-flash',
                  'openrouter__gemini-4-carbon': 'openrouter__gemini-3.8-flash',
                  'openrouter__claude-opus-5.5': 'openrouter__claude-sonnet-5.5'}     # Opus: WildBench only
GAP = 15


def load(root, s, tag):
    """Answers as analyze_api_2026.load keeps them (no broken or filtered streams), with a reported prompt count."""
    p = run_path(root, s, tag); d = {}
    if not os.path.exists(p):
        return d
    for l in open(p, encoding='utf-8'):
        r = json.loads(l)
        if r.get('ok') and r.get('finish_reason') not in ('error', 'content_filter') and (r.get('usage') or {}).get('prompt'):
            d[r['id']] = r
    return d


def list_rate(recs):
    F = [tp.feats(r['answer']) for r in recs if r['answer'].strip()]
    return 100 * sum(bool(f['list']) for f in F) / len(F) if F else None


def main():
    root = sys.argv[1]
    res = dict(note=__doc__.split('\n')[0], reference=REF, gap_tokens=GAP, arena={}, helm_same_tokenizer={}, classes={})
    ref = {s: {i: r['usage']['prompt'] for i, r in load(root, s, REF).items()} for s in ('arena', 'helm')}
    for tag, (name, co, role, think) in META.items():
        A = load(root, 'arena', tag)
        ids = [i for i in A if i in ref['arena']]
        if not ids:
            continue
        x = [ref['arena'][i] for i in ids]; y = [A[i]['usage']['prompt'] for i in ids]
        mx, my = st.mean(x), st.mean(y)
        b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sum((u - mx) ** 2 for u in x); a = my - b * mx
        resid = {i: v - (a + b * u) for i, u, v in zip(ids, x, y)}
        extra = sorted(i for i in ids if resid[i] > GAP)
        row = dict(name=name, role=role, n=len(ids), slope=b, intercept=a, resid_sd=st.pstdev(resid.values()),
                   extra_prompts=extra, extra_tokens=sorted(round(resid[i]) for i in extra),
                   prompt_tokens_mean=st.mean(y))
        if extra:
            row['list_all'] = list_rate(A.values()); row['list_without_extra'] = list_rate([r for i, r in A.items() if i not in extra])
        res['arena'][tag] = row
        res['classes'][tag] = 'varies' if extra else ('fixed' if a > GAP else 'none')
    for tag, other in SAME_TOKENIZER.items():
        H, O = load(root, 'helm', tag), load(root, 'helm', other)
        ids = [i for i in H if i in O]
        diff = {i: H[i]['usage']['prompt'] - O[i]['usage']['prompt'] for i in ids}
        base = st.median(diff.values())
        extra = sorted(i for i in ids if diff[i] - base > GAP)
        res['helm_same_tokenizer'][tag] = dict(against=other, n=len(ids), fixed=base, extra_prompts=extra,
                                               extra_tokens=sorted(diff[i] - base for i in extra),
                                               list_all=list_rate(H.values()),
                                               list_without_extra=list_rate([r for i, r in H.items() if i not in extra]))
        if tag not in res['classes']:      # no Arena answers (Claude Opus 5.5): classed by the WildBench comparison
            res['classes'][tag] = 'varies' if extra else ('fixed' if base > GAP else 'none')
    json.dump(res, open(os.path.join(HERE, '..', 'results', 'api_prompt_overhead.json'), 'w'), indent=1)
    print('Arena, against %s: intercept (fixed block), residual sd, prompts with extra text' % REF)
    for tag, r in res['arena'].items():
        print('  %-28s %-7s slope %.2f  fixed %+7.1f  sd %5.1f  extra on %2d  %s' % (
            r['name'], res['classes'][tag], r['slope'], r['intercept'], r['resid_sd'], len(r['extra_prompts']),
            'list %.1f -> %.1f without' % (r['list_all'], r['list_without_extra']) if r['extra_prompts'] else ''))
    for tag, r in res['helm_same_tokenizer'].items():
        print('  WildBench %-22s vs %s: fixed %+d, extra on %d of %d (%s tokens), list %.1f -> %.1f without' % (
            tag, r['against'], r['fixed'], len(r['extra_prompts']), r['n'],
            '%d-%d' % (min(r['extra_tokens']), max(r['extra_tokens'])) if r['extra_tokens'] else '-', r['list_all'], r['list_without_extra']))


if __name__ == '__main__':
    main()
