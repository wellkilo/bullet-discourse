#!/usr/bin/env python3
"""Loaders that turn each public source of model answers into one record format, for the analysis over time.
Record: source, cluster (prompt or conversation id), pair (battle id or None), side, model, family, date ('YYYY-MM'),
date_kind ('timestamp' = when the answer was produced; 'release' = release month of the model version, used where
the source has no timestamp; 'collection' = month the corpus was collected), prompt, resp, win (1 won, 0 lost,
None tie or no vote).
Sources (all public; raw files under data_raw/, never executed):
  hc3        Hello-SimpleAI/HC3 all.jsonl: ChatGPT answers, Dec 2022 - Jan 2023, and human answers to the same questions
  arena55k   lmarena-ai/arena-human-preference-55k train.csv (no timestamp, no language field)
  arena100k  lmarena-ai/arena-human-preference-100k rows (timestamp, June - August 2024)
  arena140k  the frozen 2025 snapshot of section 4.3 (timestamp, April - July 2025)
  expert5k   lmarena-ai/arena-expert-5k rows (no timestamp; models up to September/October 2025; expert users)
  wildchat   allenai/WildChat-4.8M systematic block sample (timestamp, April 2023 - July 2025; OpenAI models only)
  alpaca     AlpacaEval model_outputs.json (805 fixed instructions; one file per model)
  arenahard  arena-hard-auto model answers, v0.1 (500 prompts) and v2.0 (750 prompts), fixed prompts
  helm_wildbench  HELM Capabilities, WildBench v2 subset: the same 1,000 real user tasks answered by 70 models released
             2023 - November 2025, with one setting for all (no system prompt, temperature 0, at most 12,000 tokens);
             single-turn tasks only (729)"""
import ast, csv, glob, gzip, json, os, re, time

from model_dates import family, release_month

csv.field_size_limit(10 ** 9)
EN_WORDS = re.compile(r'\b(the|is|are|what|why|how|and|of|to|in|you|it|i|a|for|can|do|does)\b', re.I)


def english(s):
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    ascii_share = sum(c.isascii() for c in letters) / len(letters)
    return ascii_share > 0.95 and bool(EN_WORDS.search(s))


def rec(source, cluster, model, date, kind, prompt, resp, pair=None, side=None, win=None):
    return dict(source=source, cluster=source + ':' + str(cluster), pair=(source + ':' + str(pair)) if pair is not None else None,
                side=side, model=model, family=family(model), date=date, date_kind=kind, prompt=prompt, resp=resp, win=win)


def later(a, b):
    xs = [x for x in (release_month(a), release_month(b)) if x]
    return max(xs) if xs else None


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return ''.join((c.get('text') or '') for c in content if isinstance(c, dict) and c.get('type', 'text') == 'text')
    if isinstance(content, dict):
        return content.get('answer') or content.get('text') or ''
    return ''


def hc3(root):
    for i, line in enumerate(open(os.path.join(root, 'hc3', 'all.jsonl'), encoding='utf-8')):
        d = json.loads(line); q = d['question']
        for j, a in enumerate(d.get('chatgpt_answers') or []):
            yield rec('hc3', i, 'chatgpt-2022-12', '2022-12', 'collection', q, a)
        for j, a in enumerate(d.get('human_answers') or []):
            r = rec('hc3_human', i, 'human', '2022-12', 'collection', q, a); r['family'] = 'human'
            yield r


def arena55k(root):
    for r in csv.DictReader(open(os.path.join(root, 'arena_55k', 'train.csv'), encoding='utf-8')):
        try:
            p, ra, rb = json.loads(r['prompt']), json.loads(r['response_a']), json.loads(r['response_b'])
        except ValueError:
            continue
        if len(p) != 1 or len(ra) != 1 or len(rb) != 1 or not p[0] or not english(p[0]):
            continue
        d = later(r['model_a'], r['model_b'])
        wa, wb = r['winner_model_a'] == '1', r['winner_model_b'] == '1'
        for side, m, resp, w in (('a', r['model_a'], ra[0], wa), ('b', r['model_b'], rb[0], wb)):
            if resp:
                yield rec('arena55k', r['id'], m, d, 'release', p[0], resp, pair=r['id'], side=side,
                          win=None if not (wa or wb) else int(w))


def conv_value(v):
    """A conversation as stored: a list, or (arena-expert-5k) the printed form of a numpy array of dicts, which is
    parsed as a literal (ast.literal_eval evaluates no code)."""
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        s = re.sub(r',\s*dtype=object\)', ')', v).replace('array(', '(')
        s = re.sub(r'\}\s*\n\s*\{', '}, {', s)
        try:
            return list(ast.literal_eval(s))
        except (ValueError, SyntaxError):
            return []
    return []


def _battles(path, src, get_conv, get_date, keep):
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        if not keep(r):
            continue
        ca, cb = conv_value(get_conv(r, 'a')), conv_value(get_conv(r, 'b'))
        if len(ca) != 2 or len(cb) != 2:
            continue
        p = text_of(ca[0]['content'])
        if not p or text_of(cb[0]['content']) != p:
            continue
        w = r.get('winner'); d = get_date(r)
        pid = r.get('question_id') or r.get('id') or r.get('_row_idx')
        for side, c in (('a', ca), ('b', cb)):
            win = None
            if w in ('model_a', 'model_b'):
                win = int(w == 'model_' + side)
            yield rec(src, pid, r['model_' + side], d, 'timestamp' if src != 'expert5k' else 'release', p,
                      text_of(c[1]['content']), pair=pid, side=side, win=win)


def arena100k(root):
    path = os.path.join(root, 'arena_100k', 'rows.jsonl')
    if not os.path.exists(path):
        return
    yield from _battles(path, 'arena100k', lambda r, s: r['conversation_' + s],
                        lambda r: time.strftime('%Y-%m', time.gmtime(r['tstamp'])),
                        lambda r: r.get('language') == 'English' and not r.get('is_code') and r.get('turn') == 1)


def expert5k(root):
    yield from _battles(os.path.join(root, 'arena_expert_5k', 'rows.jsonl'), 'expert5k', lambda r, s: r['conversation_' + s],
                        lambda r: later(r['model_a'], r['model_b']), lambda r: r.get('language') == 'en')


def arena140k(frozen_gz):
    with gzip.open(frozen_gz, 'rt', encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            w = r.get('winner'); win = None
            if w in ('model_a', 'model_b'):
                win = int(w == 'model_' + r['side'])
            yield rec('arena140k', r['id'], r['model'], (r.get('ts') or '')[:7], 'timestamp', r['prompt'], r['resp'],
                      pair=r['id'], side=r['side'], win=win)


def wildchat(root):
    path = os.path.join(root, 'wildchat_4.8m_sample', 'rows.jsonl')
    if not os.path.exists(path):
        return
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        if r.get('language') != 'English':
            continue
        conv = r.get('conversation') or []
        if len(conv) < 2 or conv[0].get('role') != 'user' or conv[1].get('role') != 'assistant':
            continue
        yield rec('wildchat', r['conversation_hash'], r['model'], str(r['timestamp'])[:7], 'timestamp',
                  text_of(conv[0].get('content')), text_of(conv[1].get('content')))


def alpaca(root):
    for f in sorted(glob.glob(os.path.join(root, 'alpaca_eval', '*.json'))):
        name = os.path.basename(f)[:-5]
        for i, d in enumerate(json.load(open(f, encoding='utf-8'))):
            yield rec('alpaca', i, name, release_month(re.sub(r'_(concise|verbose)$', '', name)), 'release',
                      d['instruction'], d['output'])


def arenahard(root):
    for ver in ('v0.1', 'v2.0'):
        for f in sorted(glob.glob(os.path.join(root, 'arena_hard', 'arena-hard-' + ver, 'model_answer', '*.jsonl'))):
            name = os.path.basename(f)[:-6]
            for line in open(f, encoding='utf-8'):
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                msgs = d.get('messages') or []
                if len(msgs) >= 2:
                    yield rec('arenahard_' + ver, d.get('uid'), name, release_month(name), 'release',
                              text_of(msgs[0].get('content')), text_of(msgs[1].get('content')))
                elif 'choices' in d:     # older answer format
                    turns = d['choices'][0].get('turns') or []
                    if turns:
                        yield rec('arenahard_' + ver, d.get('question_id'), name, release_month(name), 'release',
                                  None, text_of(turns[0].get('content') if isinstance(turns[0], dict) else turns[0]))


def arena100k_parquet(root):
    """The same records as arena100k(), read from the released parquet file with mini_parquet (used when the file
    is present; checked against the rows-API records for the blocks both hold)."""
    import mini_parquet as mp
    path = os.path.join(root, 'arena_100k', 'arena-explorer-preference-100k.parquet')
    cols = ['question_id', 'model_a', 'model_b', 'winner', 'turn', 'language', 'tstamp', 'is_code',
            'conversation_a.list.element.content', 'conversation_a.list.element.role',
            'conversation_b.list.element.content', 'conversation_b.list.element.role']
    c = mp.read_columns(path, cols)
    for i in range(len(c['question_id'])):
        if c['language'][i] != 'English' or c['is_code'][i] or c['turn'][i] != 1:
            continue
        ca = list(zip(c['conversation_a.list.element.role'][i], c['conversation_a.list.element.content'][i]))
        cb = list(zip(c['conversation_b.list.element.role'][i], c['conversation_b.list.element.content'][i]))
        if len(ca) != 2 or len(cb) != 2 or ca[0][1] != cb[0][1] or not ca[0][1]:
            continue
        w = c['winner'][i]; pid = c['question_id'][i]
        d = time.strftime('%Y-%m', time.gmtime(c['tstamp'][i]))
        for side, conv in (('a', ca), ('b', cb)):
            win = int(w == 'model_' + side) if w in ('model_a', 'model_b') else None
            yield rec('arena100k', pid, c['model_' + side][i], d, 'timestamp', ca[0][1], conv[1][1] or '',
                      pair=pid, side=side, win=win)


def wildchat_parquet(root):
    """First exchange of English WildChat conversations from the downloaded parquet files (each file a contiguous
    stretch of time); timestamps are converted from their stored unit to a month."""
    import mini_parquet as mp
    for f in sorted(glob.glob(os.path.join(root, 'wildchat_parquet', '*.parquet'))):
        if not os.path.exists(f + '.ok'):
            continue
        cols = ['conversation_hash', 'model', 'timestamp', 'language', 'conversation.list.element.content',
                'conversation.list.element.role']
        c = mp.read_columns(f, cols)
        for i in range(len(c['model'])):
            if c['language'][i] != 'English':
                continue
            roles, texts = c['conversation.list.element.role'][i], c['conversation.list.element.content'][i]
            if len(roles) < 2 or roles[0] != 'user' or roles[1] != 'assistant':
                continue
            t = c['timestamp'][i]
            sec = t / 1e9 if t > 1e17 else (t / 1e6 if t > 1e14 else (t / 1e3 if t > 1e11 else t))
            yield rec('wildchat', c['conversation_hash'][i], c['model'][i], time.strftime('%Y-%m', time.gmtime(sec)),
                      'timestamp', texts[0] or '', texts[1] or '')


def helm_wildbench(root):
    """Single-turn tasks of the HELM WildBench runs (display_predictions.json and instances.json per model). The first
    HELM release (v1.0.0) ran all 1,024 WildBench v2 tasks and stores the conversation in extra_data; later releases ran
    1,000 of them (same ids, same text). Every model is kept to the shared 1,000, of which 729 are single-turn."""
    runs = [d for d in sorted(glob.glob(os.path.join(root, 'helm_wildbench', '*')))
            if os.path.exists(os.path.join(d, 'display_predictions.json')) and os.path.exists(os.path.join(d, 'instances.json'))]
    insts = {d: json.load(open(os.path.join(d, 'instances.json'), encoding='utf-8')) for d in runs}
    shared = None
    for d, I in insts.items():
        ids = {x['id'] for x in I}
        shared = ids if shared is None else shared & ids
    for d in runs:
        name = os.path.basename(d).split('_', 1)[1]          # 'openai_gpt-5.1-2025-11-13' -> 'gpt-5.1-2025-11-13'
        msgs = {}
        for x in insts[d]:
            m = x['input'].get('messages') or (x.get('extra_data') or {}).get('conversation') or []
            msgs[x['id']] = m
        for x in json.load(open(os.path.join(d, 'display_predictions.json'), encoding='utf-8')):
            if x['instance_id'] not in shared:
                continue
            m = msgs.get(x['instance_id']) or []
            if len(m) != 1 or m[0].get('role') != 'user':
                continue
            yield rec('helm_wildbench', x['instance_id'], name, release_month(name), 'release', m[0].get('content') or '',
                      x.get('predicted_text') or '')
