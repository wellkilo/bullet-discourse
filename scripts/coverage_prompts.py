#!/usr/bin/env python3
"""Prompt files and answer manifest for the round-2 controlled format experiment (no model is called here).

Conditions (instruction appended to the verbatim Arena prompt after a blank line):
  P  prose     every item (24 formal + 4 calibration)
  L  list      every item
  F  fix       the 12 original formal chain items: list, plus "state the dependency"
  R  rewrite   the same 12: the model rewrites its own P answer as a list, keeping the content
  (plan B adds 12 chain items marked pl_only that get P and L only)
Extension (2026-11-25): three more models from other vendors answer the 24 formal chain items, P and L only, with the
call settings of the project's 2026 OpenRouter run (first-party provider pinned, provider-default reasoning, at most
12,000 tokens, no temperature, no system prompt). Their answer ids carry the model tag: C01-P@gpt54.
  python3 -I scripts/coverage_prompts.py build-ext coverage_experiment/items_v2.json TAG data_raw/api_runs/coverage_v2/prompts_ext_TAG.jsonl
  python3 -I scripts/coverage_prompts.py manifest-ext coverage_experiment/items_v2.json OUT.json ANSWERS_TAG.jsonl [...]
  python3 -I scripts/run_api_answers.py run openrouter MODEL PROMPTS OUT --reasoning --workers 4 --extra 'PROVIDER PIN'
Answers are collected with run_api_answers.py; the frozen settings are those of the 2026 thinking-off run of the same
model (SiliconFlow, Qwen/Qwen3.8-27B, temperature 0, at most 2,000 tokens, enable_thinking false, no system prompt):
  python3 -I scripts/run_api_answers.py run siliconflow Qwen/Qwen3.8-27B PROMPTS.jsonl OUT.jsonl \
      --temperature 0 --max-tokens 2000 --extra '{"enable_thinking": false}'
Answer text stays under data_raw/ (out of git); the manifest of counts may go to git.
Usage (in analysis_pivot/):
  python3 -I scripts/coverage_prompts.py build    coverage_experiment/items_v2.json data_raw/api_runs/coverage_v2/prompts_main.jsonl
  python3 -I scripts/coverage_prompts.py rewrite  coverage_experiment/items_v2.json ANSWERS_MAIN.jsonl data_raw/api_runs/coverage_v2/prompts_rewrite.jsonl
  python3 -I scripts/coverage_prompts.py manifest coverage_experiment/items_v2.json OUT.json ANSWERS.jsonl [ANSWERS.jsonl ...]"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

INSTR = {
    'P': 'Answer in prose paragraphs, without bullet points or numbered lists, in about 150–250 words.',
    'L': 'Answer with a bulleted list, in about 150–250 words.',
    'F': ('Answer with a bulleted list, in about 150–250 words. If a later step depends on an earlier one, '
          'state that dependency clearly.'),
    'R': 'Rewrite the following answer as a bulleted list. Keep its content: do not add or remove information.',
}
SETTINGS = dict(provider='siliconflow', model='Qwen/Qwen3.8-27B', temperature=0.0, max_tokens=2000,
                extra={'enable_thinking': False}, system_prompt=None)


_A = {'provider': {'order': ['anthropic'], 'allow_fallbacks': False}}
_OA = {'provider': {'order': ['openai/flex', 'openai'], 'allow_fallbacks': False}}
_G = {'provider': {'order': ['google-ai-studio/flex', 'google-ai-studio', 'google-vertex/global'], 'allow_fallbacks': False}}
EXT = {'gpt54': dict(provider='openrouter', model='openai/gpt-5.4', extra=_OA),
       'sonnet55': dict(provider='openrouter', model='anthropic/claude-sonnet-5.5', extra=_A),
       'gemini38f': dict(provider='openrouter', model='google/gemini-3.8-flash', extra=_G)}
EXT_SETTINGS = dict(reasoning='provider default', max_tokens=12000, temperature=None, system_prompt=None)


def items(path):
    return json.load(open(path, encoding='utf-8'))['items']


def fr_item(it):
    """Chain items that also get the fix (F) and rewrite (R) conditions: the original 12, not the plan-B additions."""
    return it['use'] == 'formal' and it['kind'] == 'chain' and not it.get('pl_only')


def conditions(it):
    return ['P', 'L'] + (['F'] if fr_item(it) else [])


def build(items_path, out):
    rows = []
    for it in items(items_path):
        for c in conditions(it):
            rows.append(dict(id='%s-%s' % (it['code'], c), set='coverage_v2', code=it['code'], condition=c,
                             prompt=it['prompt'] + '\n\n' + INSTR[c]))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('%d prompts written to %s' % (len(rows), out))


def ext_item(it):
    """Items the extension models answer: all formal chain items (the original 12 and the plan-B 12)."""
    return it['use'] == 'formal' and it['kind'] == 'chain'


def build_ext(items_path, tag, out):
    assert tag in EXT, 'unknown tag %s (known: %s)' % (tag, ', '.join(EXT))
    rows = [dict(id='%s-%s@%s' % (it['code'], c, tag), set='coverage_v2', code=it['code'], condition=c, model_tag=tag,
                 prompt=it['prompt'] + '\n\n' + INSTR[c]) for it in items(items_path) if ext_item(it) for c in 'PL']
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('%d prompts for %s written to %s' % (len(rows), EXT[tag]['model'], out))


def manifest_ext(items_path, out, paths):
    import temporal_profile as tp, ling_profile as lp
    ans = load_answers(paths); rows, missing = [], []
    for tag in EXT:
        if not any(k.endswith('@' + tag) for k in ans):
            continue
        for it in items(items_path):
            if not ext_item(it):
                continue
            for c in 'PL':
                k = '%s-%s@%s' % (it['code'], c, tag); r = ans.get(k)
                if r is None:
                    missing.append(k); continue
                a = r['answer']; is_list = bool(tp.feats(a)['list']); words = len(a.split())
                rows.append(dict(answer_id=k, code=it['code'], condition=c, model_tag=tag, subtype=it['subtype'], words=words,
                                 causal=len(lp.CAUSAL_IN.findall(a.lower())),
                                 in_range=150 <= words <= 250, list=is_list, complies=(not is_list) if c == 'P' else is_list,
                                 finish_reason=r.get('finish_reason'), model_reported=r.get('model_reported'),
                                 provider_reported=r.get('provider_reported'), usage=r.get('usage')))
    doc = dict(models=EXT, settings=EXT_SETTINGS, instructions={k: INSTR[k] for k in 'PL'}, answers=rows, missing=missing,
               note='Counts only; answer text stays in data_raw/api_runs/coverage_v2/.')
    json.dump(doc, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('%d answers, %d missing; complying: %d of %d' % (len(rows), len(missing), sum(r['complies'] for r in rows), len(rows)))


def load_answers(paths):
    got = {}
    for p in paths:
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if r.get('ok'):
                got[r['id']] = r
    return got


def rewrite(items_path, answers_path, out):
    ans = load_answers([answers_path]); rows = []
    for it in items(items_path):
        if fr_item(it):
            p = ans.get(it['code'] + '-P')
            if p is None:
                sys.exit('missing P answer for %s: run the main prompts first' % it['code'])
            rows.append(dict(id=it['code'] + '-R', set='coverage_v2', code=it['code'], condition='R', source_id=p['id'],
                             prompt=INSTR['R'] + '\n\n' + p['answer'].strip()))
    with open(out, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('%d rewrite prompts written to %s' % (len(rows), out))


def manifest(items_path, out, paths):
    import temporal_profile as tp, ling_profile as lp
    ans = load_answers(paths); its = {i['code']: i for i in items(items_path)}
    rows, missing = [], []
    for code, it in its.items():
        for c in conditions(it) + (['R'] if fr_item(it) else []):
            k = '%s-%s' % (code, c); r = ans.get(k)
            if r is None:
                missing.append(k); continue
            a = r['answer']; f = tp.feats(a); words = len(a.split()); causal = len(lp.CAUSAL_IN.findall(a.lower()))
            is_list = bool(f['list'])
            comply = (not is_list) if c == 'P' else is_list
            rows.append(dict(answer_id=k, code=code, condition=c, use=it['use'], kind=it['kind'], subtype=it['subtype'],
                             words=words, causal=causal, in_range=150 <= words <= 250, list=is_list, complies=comply,
                             finish_reason=r.get('finish_reason'), model_reported=r.get('model_reported'),
                             usage=r.get('usage')))
    doc = dict(settings=SETTINGS, instructions=INSTR, answers=rows, missing=missing,
               note='Counts only; answer text stays in data_raw/api_runs/coverage_v2/.')
    json.dump(doc, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('%d answers, %d missing; P/L/F/R complying: %d of %d' % (len(rows), len(missing), sum(r['complies'] for r in rows), len(rows)))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build(sys.argv[2], sys.argv[3])
    elif cmd == 'rewrite':
        rewrite(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == 'manifest':
        manifest(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif cmd == 'build-ext':
        build_ext(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == 'manifest-ext':
        manifest_ext(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        sys.exit(__doc__)
