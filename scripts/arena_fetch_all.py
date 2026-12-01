#!/usr/bin/env python3
"""Fetch every row of the Arena preference data (lmarena-ai/arena-human-preference-140k, CC-BY-4.0) through the
datasets-server API, keeping English, non-code, single-turn conversations, both sides, with the same fields and filter
as arena_fetch.py. Resumable: finished offsets are appended to <out>.done and skipped on a rerun.
Usage: python3 -I arena_fetch_all.py out.jsonl [threads]"""
import json, sys, time, os, urllib.request, urllib.error, concurrent.futures as cf

URL = ('https://datasets-server.huggingface.co/rows?dataset=lmarena-ai/arena-human-preference-140k&config=default'
       '&split=train&offset=%d&length=100')
TOTAL = 135634
out = sys.argv[1]; threads = int(sys.argv[2]) if len(sys.argv) > 2 else 3
done_path = out + '.done'
done = set(int(x) for x in open(done_path).read().split()) if os.path.exists(done_path) else set()
todo = [o for o in range(0, TOTAL, 100) if o not in done]


def get(o):
    req = urllib.request.Request(URL % o, headers={'User-Agent': 'research-script/1.0'})
    for k in range(6):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return o, json.load(r)
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(5 + 10 * k)
    return o, None


def text(turn):
    return ''.join(c.get('text') or '' for c in turn['content'] if c.get('type') == 'text')


rows = kept = failed = 0
t0 = time.time()
with open(out, 'a') as fh, open(done_path, 'a') as dh, cf.ThreadPoolExecutor(threads) as ex:
    for i, (o, d) in enumerate(ex.map(get, todo)):
        if not d:
            failed += 1
            continue
        for x in d['rows']:
            r = x['row']; rows += 1
            if r['language'] != 'en' or r['is_code']:
                continue
            for side in 'ab':
                c = r['conversation_' + side]
                if len(c) != 2:
                    continue
                fh.write(json.dumps(dict(id=r['id'], side=side, model=r['model_' + side], winner=r['winner'],
                                         ts=r['timestamp'], prompt=text(c[0]), resp=text(c[1]))) + '\n')
                kept += 1
        fh.flush(); dh.write('%d\n' % o); dh.flush()
        if i % 50 == 0:
            print('blocks %d/%d rows %d kept %d failed %d elapsed %.0fs' % (i + 1, len(todo), rows, kept, failed,
                                                                              time.time() - t0), flush=True)
print('done: rows %d kept %d failed blocks %d' % (rows, kept, failed), flush=True)
