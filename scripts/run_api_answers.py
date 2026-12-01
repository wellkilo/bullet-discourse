#!/usr/bin/env python3
"""Collect model answers to a prompt set through an OpenAI-compatible chat API, with the HELM WildBench setting:
one user message, no system prompt, temperature 0 for non-reasoning models (provider default for reasoning models,
which often reject it), at most 2,000 output tokens for non-reasoning and 12,000 for reasoning models.

The API key is read from an environment variable (never from a file in the project, never printed). Each answer is one
JSON line with the prompt id, the model requested and the model the API reports, timestamps, usage (prompt, completion
and reasoning tokens), finish reason, latency and the answer text; hidden reasoning text, if a provider returns it, is
not stored, only its length. Runs resume: prompt ids already answered in the output file are skipped. Retries back off
on rate limits and server errors. Outputs belong under data_raw/api_runs/ (kept out of git).

Providers (base URL, key variable):
  xai          https://api.x.ai/v1                                  XAI_API_KEY
  siliconflow  https://api.siliconflow.cn/v1                        SILICONFLOW_API_KEY
  deepseek     https://api.deepseek.com/v1                          DEEPSEEK_API_KEY
  moonshot     https://api.moonshot.cn/v1                           MOONSHOT_API_KEY
  zhipu        https://open.bigmodel.cn/api/paas/v4                 ZHIPU_API_KEY
  dashscope    https://dashscope.aliyuncs.com/compatible-mode/v1    DASHSCOPE_API_KEY
  openai       https://api.openai.com/v1                            OPENAI_API_KEY
  openrouter   https://openrouter.ai/api/v1                         OPENROUTER_API_KEY (router; pin the first-party provider
               with --extra '{"provider": {"order": ["anthropic"], "allow_fallbacks": false}}'; the cost it reports is stored)
Usage:
  python3 -I run_api_answers.py models PROVIDER                      # list the provider's models (no cost)
  python3 -I run_api_answers.py run PROVIDER MODEL prompts.jsonl out.jsonl [--reasoning] [--limit N] [--workers 4]
                                [--max-tokens N] [--temperature 0|0.6|none] [--extra '{"enable_thinking": false}']
                                [--prompt-ceiling prompt_ceiling.json]   # discard and re-request answers whose prompt
                                                                         # tokens exceed the per-prompt ceiling (hidden prompt)
Defaults follow HELM: temperature 0 and 2,000 tokens; with --reasoning, 12,000 tokens and no temperature unless given."""
import json, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

PROVIDERS = {'xai': ('https://api.x.ai/v1', 'XAI_API_KEY'),
             'siliconflow': ('https://api.siliconflow.cn/v1', 'SILICONFLOW_API_KEY'),
             'deepseek': ('https://api.deepseek.com/v1', 'DEEPSEEK_API_KEY'),
             'moonshot': ('https://api.moonshot.cn/v1', 'MOONSHOT_API_KEY'),
             'zhipu': ('https://open.bigmodel.cn/api/paas/v4', 'ZHIPU_API_KEY'),
             'dashscope': ('https://dashscope.aliyuncs.com/compatible-mode/v1', 'DASHSCOPE_API_KEY'),
             'openai': ('https://api.openai.com/v1', 'OPENAI_API_KEY'),
             'openrouter': ('https://openrouter.ai/api/v1', 'OPENROUTER_API_KEY')}
UA = 'research-script/1.0'
THINK = re.compile(r'<think>.*?</think>\s*', re.S)


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def key_for(provider):
    base, var = PROVIDERS[provider]
    k = os.environ.get(var)
    if not k:
        sys.exit('missing %s: set it in the environment first' % var)
    return base, k


def call(url, key, body=None, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def list_models(provider):
    base, key = key_for(provider)
    d = call(base + '/models', key)
    for m in sorted(x.get('id') for x in d.get('data', [])):
        print(m)


def answer(base, key, model, prompt, temperature, max_tokens, extra, ceiling=None):
    body = dict(model=model, messages=[{'role': 'user', 'content': prompt}], max_tokens=max_tokens, stream=False)
    if temperature is not None:
        body['temperature'] = temperature
    body.update(extra)
    t0 = time.time(); wait = 5; dropped = False; injected = 0
    for attempt in range(8):
        try:
            d = call(base + '/chat/completions', key, body)
            if not d.get('choices') and isinstance(d.get('error'), dict):   # error object in a 200 response (OpenRouter)
                e = d['error']; meta = e.get('metadata') or {}
                if meta.get('error_type') == 'content_policy_violation':     # provider refused the prompt: final, no retry
                    return dict(ok=False, blocked=True, http=e.get('code'), error=str(e.get('message'))[:300], attempts=attempt + 1)
                raise RuntimeError('error in response: %s %s' % (e.get('code'), str(e.get('message'))[:200]))
            ch = d['choices'][0]; msg = ch.get('message') or {}
            text = msg.get('content') or ''
            hidden = msg.get('reasoning_content') or msg.get('reasoning') or ''
            had_think = bool(THINK.search(text))
            text = THINK.sub('', text)
            u = d.get('usage') or {}
            det = u.get('completion_tokens_details') or {}
            if ceiling and (u.get('prompt_tokens') or 0) > ceiling:   # the provider added unseen prompt text: discard, retry
                injected += 1
                if injected >= 6:
                    return dict(ok=False, error='injected_prompt: %s prompt tokens > ceiling %s' % (u.get('prompt_tokens'), ceiling),
                                attempts=attempt + 1, injected_discarded=injected)
                continue
            return dict(injected_discarded=injected, ok=True, model_reported=d.get('model'), provider_reported=d.get('provider'),
                        created=d.get('created'), finish_reason=ch.get('finish_reason'),
                        usage=dict(prompt=u.get('prompt_tokens'), completion=u.get('completion_tokens'),
                                   reasoning=det.get('reasoning_tokens') or u.get('reasoning_tokens'), cost_usd=u.get('cost')),
                        hidden_reasoning_chars=len(hidden), think_tags_removed=had_think, latency=round(time.time() - t0, 2),
                        answer=text, attempts=attempt + 1, temperature_dropped=dropped)
        except urllib.error.HTTPError as e:
            code = e.code; detail = e.read().decode('utf-8', 'replace')[:300]
            if code == 400 and 'temperature' in body and 'temperature' in detail.lower() and not dropped:
                body.pop('temperature'); dropped = True; continue      # model rejects temperature: run without, recorded
            if code == 400 and 'max_tokens' in body and 'max_completion_tokens' in detail:
                body['max_completion_tokens'] = body.pop('max_tokens'); continue   # newer OpenAI models: same limit, new name
            if code in (429, 500, 502, 503, 504):
                time.sleep(wait); wait = min(wait * 2, 120); continue
            return dict(ok=False, http=code, error=detail, attempts=attempt + 1)
        except Exception as e:                       # network errors and timeouts
            time.sleep(wait); wait = min(wait * 2, 120); last = repr(e)[:300]
    return dict(ok=False, error=locals().get('last', 'retries exhausted'), attempts=8)


def run(provider, model, prompts_path, out_path):
    base, key = key_for(provider)
    reasoning = '--reasoning' in sys.argv
    max_tokens = arg('--max-tokens', 12000 if reasoning else 2000)
    t = arg('--temperature', 'default')
    temperature = (None if reasoning else 0.0) if t == 'default' else (None if t == 'none' else float(t))
    extra = json.loads(arg('--extra', '{}'))
    ceil = json.load(open(arg('--prompt-ceiling', '')))['ceiling'] if '--prompt-ceiling' in sys.argv else {}
    limit, workers = arg('--limit', 0), arg('--workers', 4)
    prompts = [json.loads(l) for l in open(prompts_path, encoding='utf-8')]
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding='utf-8'):
            r = json.loads(l)
            if r.get('ok'):
                done.add(r['id'])
    todo = [p for p in prompts if p['id'] not in done]
    if limit:
        todo = todo[:max(0, limit - len(done))] if len(done) < limit else []
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    lock = threading.Lock(); n_ok = n_err = 0
    setting = dict(provider=provider, model_requested=model, reasoning=reasoning, max_tokens=max_tokens,
                   temperature=temperature, extra=extra, system_prompt=None)
    print('to do', len(todo), 'already done', len(done), setting, flush=True)

    def one(p):
        nonlocal n_ok, n_err
        r = answer(base, key, model, p['prompt'], temperature, max_tokens, extra, ceil.get(p['id']))
        rec = dict(id=p['id'], set=p.get('set'), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **setting, **r)
        with lock:
            with open(out_path, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if r['ok']:
                n_ok += 1
            else:
                n_err += 1
            if (n_ok + n_err) % 25 == 0 or not r['ok']:
                print('done', n_ok, 'errors', n_err, '' if r['ok'] else r.get('error', '')[:160], flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print('finished', n_ok, 'ok', n_err, 'errors', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'models':
        list_models(sys.argv[2])
    else:
        run(*sys.argv[2:6])
