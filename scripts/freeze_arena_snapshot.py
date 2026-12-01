#!/usr/bin/env python3
"""Freeze the full Arena snapshot that the paper's numbers come from: a compressed copy of the filtered rows, its
hashes, a completeness check of the fetched blocks, the inclusion and de-duplication rules, the hashes of the scripts
and result files, and the dataset revision on the Hub at freezing time (metadata request with a generic client name).
Usage: python3 -I freeze_arena_snapshot.py arena_all.jsonl outdir [--no-network]"""
import gzip, hashlib, json, os, shutil, sys, time, collections, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATASET = 'lmarena-ai/arena-human-preference-140k'; TOTAL = 135634; BLOCK = 100


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def get_json(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'research-script/1.0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main():
    src, out = sys.argv[1], sys.argv[2]; net = '--no-network' not in sys.argv
    os.makedirs(out, exist_ok=True)
    gz = os.path.join(out, 'arena_all.jsonl.gz')
    with open(src, 'rb') as fi, open(gz, 'wb') as raw, gzip.GzipFile(filename='arena_all.jsonl', mode='wb', fileobj=raw, mtime=0) as fo:
        shutil.copyfileobj(fi, fo)
    for extra in ('arena_all.jsonl.done', 'fetch.log'):
        p = os.path.join(os.path.dirname(src), extra)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(out, extra))
    done = sorted(int(x) for x in open(src + '.done').read().split())
    expected = list(range(0, TOTAL, BLOCK))
    keys = collections.Counter(); convs = set(); models = set(); months = collections.Counter(); bad = 0
    for line in open(src, encoding='utf-8'):
        try:
            r = json.loads(line)
        except ValueError:
            bad += 1; continue
        keys[(r['id'], r['side'])] += 1; convs.add(r['id']); models.add(r['model']); months[r.get('ts', '')[:7]] += 1
    man = dict(
        dataset=DATASET, config='default', split='train', license='CC-BY-4.0 (dataset card)',
        access='datasets-server rows API, 100-row blocks, offsets 0..135600; scripts/arena_fetch_all.py, 3 threads',
        fetched='2026-11-03, about 15:53-17:15 +08; block offset 91200 failed once and was fetched again at about 17:15',
        frozen_at=time.strftime('%Y-%m-%d %H:%M:%S %z'),
        blocks=dict(expected=len(expected), done=len(done), missing=sorted(set(expected) - set(done)),
                    duplicates=len(done) - len(set(done))),
        rows_in_release=TOTAL,
        inclusion='language == "en", is_code false, conversation of exactly two turns on each side (one prompt, one answer)',
        fields='id, side, model, winner, ts, prompt (text parts of turn 1), resp (text parts of turn 2)',
        dedup='one record per (id, side); analyses also drop answers under 25 words and prompts over 40 words or setting a format',
        kept=dict(records=sum(keys.values()), unique_id_side=len(keys), duplicates=sum(v - 1 for v in keys.values() if v > 1),
                  bad_lines=bad, conversations=len(convs), models=len(models), months=dict(sorted(months.items()))),
        files={os.path.basename(src): dict(bytes=os.path.getsize(src), sha256=sha256(src)),
               'arena_all.jsonl.gz': dict(bytes=os.path.getsize(gz), sha256=sha256(gz))},
        scripts={f: sha256(os.path.join(HERE, f)) for f in ('arena_fetch_all.py', 'fig3_data.py', 'arena_pref.py', 'arena_stats.py',
                 'screen_sections.py', 'make_section_cards.py', 'arena_causal_density.py', 'audit_stimulus_pool.py',
                 'stimulus_yield_planning.py', 'stage_decision.py', 'build_exp2_versions.py', 'freeze_arena_snapshot.py')},
        results={f: sha256(os.path.join(ROOT, 'results', f)) for f in sorted(os.listdir(os.path.join(ROOT, 'results')))
                 if f.endswith(('.json', '.txt')) and os.path.isfile(os.path.join(ROOT, 'results', f))})
    if net:
        try:
            info = get_json('https://huggingface.co/api/datasets/' + DATASET)
            man['hub'] = dict(sha=info.get('sha'), lastModified=info.get('lastModified'))
        except Exception as e:  # metadata only; the snapshot stands without it
            man['hub'] = dict(error=str(e)[:200])
        try:
            size = get_json('https://datasets-server.huggingface.co/size?dataset=' + DATASET)
            man['hub']['num_rows_reported'] = [s.get('num_rows') for s in size.get('size', {}).get('splits', [])
                                               if s.get('split') == 'train']
        except Exception as e:
            man['hub']['size_error'] = str(e)[:200]
    json.dump(man, open(os.path.join(out, 'MANIFEST.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: man[k] for k in ('blocks', 'kept', 'files', 'hub') if k in man}, indent=1))


if __name__ == '__main__':
    main()
