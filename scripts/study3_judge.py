#!/usr/bin/env python3
"""Study 3 LLM judges: send every judge prompt (data_raw/study3/judge_prompts.jsonl, built by study3_pairs.py) to one
judge and store the verdict. MT-Bench pair-v2 prompt (system + user message), one request per prompt and order.

Judges (fixed before any output; settings as in Study 2's API runs):
  gpt54      openrouter  openai/gpt-5.4               OpenAI first-party (flex first), provider-default reasoning,
                                                      at most 12,000 tokens, no temperature
  sonnet55   openrouter  anthropic/claude-sonnet-5.5  Anthropic first-party, provider defaults, at most 12,000 tokens
  gemini38f  openrouter  google/gemini-3.8-flash      Google first-party, provider defaults, at most 12,000 tokens
  qwen       siliconflow Qwen/Qwen3.8-27B             temperature 0, thinking off, at most 2,000 tokens
Verdict: the last of "[[A]]", "[[B]]", "[[C]]" in the reply. A reply without a verdict is re-requested up to two more
times; after that the prompt is recorded as unparsed. Hidden reasoning text is not stored, only its length.
The key is read from the environment (OPENROUTER_API_KEY or SILICONFLOW_API_KEY), never printed. Runs resume.
Usage (in analysis_pivot/):
  python3 -I scripts/study3_judge.py run JUDGE [--workers 6] [--limit N]
  python3 -I scripts/study3_judge.py status"""
import json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import run_api_answers as api

DATA = os.path.join(ROOT, 'data_raw', 'study3')
_OA = {'provider': {'order': ['openai/flex', 'openai'], 'allow_fallbacks': False}}
_A = {'provider': {'order': ['anthropic'], 'allow_fallbacks': False}}
_G = {'provider': {'order': ['google-ai-studio/flex', 'google-ai-studio', 'google-vertex/global'], 'allow_fallbacks': False}}
JUDGES = {
    'gpt54': dict(provider='openrouter', model='openai/gpt-5.4', temperature=None, max_tokens=12000, extra=_OA),
    'sonnet55': dict(provider='openrouter', model='anthropic/claude-sonnet-5.5', temperature=None, max_tokens=12000, extra=_A),
    'gemini38f': dict(provider='openrouter', model='google/gemini-3.8-flash', temperature=None, max_tokens=12000, extra=_G),
    'qwen': dict(provider='siliconflow', model='Qwen/Qwen3.8-27B', temperature=0.0, max_tokens=2000,
                 extra={'enable_thinking': False}),
}
VERDICT = re.compile(r'\[\[([ABC])\]\]')


def verdict(text):
    m = VERDICT.findall(text or '')
    return m[-1] if m else None


def ask(base, key, cfg, system, prompt):
    body = dict(model=cfg['model'], messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}],
                max_tokens=cfg['max_tokens'], stream=False)
    if cfg['temperature'] is not None:
        body['temperature'] = cfg['temperature']
    body.update(cfg['extra'])
    t0 = time.time(); wait = 5; last = ''
    for attempt in range(8):
        try:
            d = api.call(base + '/chat/completions', key, body)
            if not d.get('choices') and isinstance(d.get('error'), dict):
                raise RuntimeError('error in response: %s' % str(d['error'].get('message'))[:200])
            ch = d['choices'][0]; msg = ch.get('message') or {}
            text = api.THINK.sub('', msg.get('content') or '')
            hidden = msg.get('reasoning_content') or msg.get('reasoning') or ''
            u = d.get('usage') or {}; det = u.get('completion_tokens_details') or {}
            return dict(ok=True, model_reported=d.get('model'), provider_reported=d.get('provider'),
                        finish_reason=ch.get('finish_reason'), text=text, hidden_reasoning_chars=len(hidden),
                        usage=dict(prompt=u.get('prompt_tokens'), completion=u.get('completion_tokens'),
                                   reasoning=det.get('reasoning_tokens') or u.get('reasoning_tokens'), cost_usd=u.get('cost')),
                        latency=round(time.time() - t0, 2))
        except api.urllib.error.HTTPError as e:
            code = e.code; detail = e.read().decode('utf-8', 'replace')[:300]
            if code == 400 and 'max_tokens' in body and 'max_completion_tokens' in detail:
                body['max_completion_tokens'] = body.pop('max_tokens'); continue
            if code in (429, 500, 502, 503, 504):
                time.sleep(wait); wait = min(wait * 2, 120); last = 'http %d' % code; continue
            return dict(ok=False, http=code, error=detail)
        except Exception as e:
            time.sleep(wait); wait = min(wait * 2, 120); last = repr(e)[:300]
    return dict(ok=False, error=last or 'retries exhausted')


def run(judge):
    cfg = JUDGES[judge]; base, key = api.key_for(cfg['provider'])
    prompts = [json.loads(l) for l in open(os.path.join(DATA, 'judge_prompts.jsonl'), encoding='utf-8')]
    out = os.path.join(DATA, 'judge_%s.jsonl' % judge)
    done = set()
    if os.path.exists(out):                       # a verdict, or a reply still unparsed after three requests, is final;
        for l in open(out, encoding='utf-8'):     # transport errors are retried on the next run
            r = json.loads(l)
            if r.get('verdict') or r.get('ok'):
                done.add(r['id'])
    todo = [p for p in prompts if p['id'] not in done]
    limit = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else 0
    if limit:
        todo = todo[:limit]
    workers = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 6
    lock = threading.Lock(); count = dict(ok=0, unparsed=0, err=0)
    print('judge', judge, cfg['model'], 'to do', len(todo), 'done', len(done), flush=True)

    def one(p):
        tries = []
        for _ in range(3):
            r = ask(base, key, cfg, p['system'], p['prompt'])
            tries.append(r)
            if r.get('ok') and verdict(r['text']):
                break
        r = tries[-1]; v = verdict(r.get('text')) if r.get('ok') else None
        rec = dict(id=p['id'], answer_id=p['answer_id'], contrast=p['contrast'], order=p['order'], first=p['first'],
                   second=p['second'], judge=judge, model_requested=cfg['model'], settings={k: cfg[k] for k in
                   ('provider', 'temperature', 'max_tokens', 'extra')}, verdict=v, final=True, requests=len(tries),
                   utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **{k: r.get(k) for k in
                   ('ok', 'model_reported', 'provider_reported', 'finish_reason', 'text', 'hidden_reasoning_chars',
                    'usage', 'latency', 'error', 'http')})
        with lock:
            with open(out, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            count['ok' if v else ('unparsed' if r.get('ok') else 'err')] += 1
            n = sum(count.values())
            if n % 50 == 0 or not v:
                print(n, count, '' if v else str(r.get('error') or (r.get('text') or '')[-120:]), flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print('finished', count, flush=True)


def status():
    prompts = sum(1 for _ in open(os.path.join(DATA, 'judge_prompts.jsonl'), encoding='utf-8'))
    for j in JUDGES:
        p = os.path.join(DATA, 'judge_%s.jsonl' % j)
        if not os.path.exists(p):
            print(j, 'not started'); continue
        rows = [json.loads(l) for l in open(p, encoding='utf-8')]
        last = {}
        for r in rows:
            last[r['id']] = r
        cost = sum((r.get('usage') or {}).get('cost_usd') or 0 for r in rows)
        print(j, 'records', len(rows), 'prompts with verdict', sum(1 for r in last.values() if r.get('verdict')),
              'of', prompts, 'cost $%.2f' % cost)


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'run':
        run(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == 'status':
        status()
    else:
        sys.exit(__doc__)
