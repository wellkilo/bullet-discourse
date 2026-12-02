#!/usr/bin/env python3
"""Record of the author's spot check of the Study 3 versions (data_raw/study3/spotcheck.md, 20 answers, seed 20261201).

Checks that the filled-in sheet differs from a fresh rendering of the hashed versions only in its "Problems:" lines and
that versions.json and judge_prompts.jsonl still match the manifest; then lists every query with the evidence behind
the queried location (annotator quote, adjudicated span class) and the resolution, and writes
results/study3_spotcheck.json. The resolutions below are the author-side reading of each query against the checklist
(cards' guide: link definitions and notes); they are recorded here so the paper's description can be audited.

Usage: python3 -I scripts/study3_spotcheck.py"""
import hashlib, json, os, re, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study3_lib as L
import study3_pairs as P

ROOT = L.ROOT; RAW = os.path.join(ROOT, 'data_raw', 'study3'); RES = os.path.join(ROOT, 'results')
SEED, N = 20261201, 20

# query -> (links queried, would the queried reading change G or Gx?, resolution)
RESOLUTION = {
    'C03-P@sonnet55': (['C03.1'], False,
                       'Location reproduces annotator 2\'s quote, which skips sentences 6-7; sentence 7 (launch outside '
                       'the window) is the C03.2 phase argument, and the guide gives one sentence to only one of C03.1 '
                       'and C03.2. Including it would not change G (bullet 3-8 already contains it) or Gx (C03.1 cut '
                       'either way).'),
    'C06-P@gemini38f': (['C06.1'], True,
                        'Location reproduces annotator 2\'s quote and the adjudicated block span: sentence 3 opens '
                        'with "Consequently" and states the bend as the result of the speed difference in sentence 2. '
                        'Reading C06.1 as sentence 3 alone would override the adjudicated span class.'),
    'C06-P@gpt54': (['C06.1'], True,
                    'Location reproduces annotator 1\'s quote and the adjudicated sentence span: sentence 3 states the '
                    'crossing and the bend by itself. The speed difference is not part of the C06.1 definition '
                    '(crossing an interface -> change of direction); widening the span would override the label.'),
    'C06-P@sonnet55': (['C06.1'], True,
                       'Location reproduces annotator 1\'s quote and the adjudicated sentence span: sentence 4 states '
                       'that light from the submerged part bends as it exits. Same reading as for gpt54; the cross-'
                       'answer difference is in how the answers word the step, not in the location.'),
    'C08-P': (['C08.1', 'C08.2', 'C08.3'], True,
              'Locations reproduce annotator 1\'s quotes and the adjudicated span classes (sentence, sentence, block). '
              'Sentence 3 ("trained on k-1 parts and tested on the held-out part") states both C08.1 and C08.2; the '
              'averaging in sentence 5 is the aggregation step, which belongs to C08.4 (located at sentence 8), not '
              'to C08.2 or C08.3. The wider C08.2/C08.3 spans in two other answers come from annotator 2\'s longer '
              'quotes there, which the adjudication accepted.'),
    'C14-P': (['C14.1', 'C14.2'], True,
              'Both annotators quoted sentence 9 for both links and both chose the evaporation chain; the guide scores '
              'one pathway per answer and forbids mixing the evaporation and convection chains, so the convection '
              'sentences 2-4 cannot stand in for C14.1 here. One sentence realising two links is allowed.'),
}


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    man = json.load(open(os.path.join(RES, 'study3_versions_manifest.json'), encoding='utf-8'))
    for f, h in man['sha256'].items():
        assert sha(os.path.join(RAW, f)) == h, 'changed since the manifest: ' + f
    versions = json.load(open(os.path.join(RAW, 'versions.json'), encoding='utf-8'))
    tmp = tempfile.mkdtemp(); P.OUT = tmp
    P.spotcheck(versions, man['answers'], N, SEED)
    fresh = open(os.path.join(tmp, 'spotcheck.md'), encoding='utf-8').read().split('\n')
    filled = open(os.path.join(RAW, 'spotcheck.md'), encoding='utf-8').read().split('\n')
    assert len(fresh) == len(filled), 'sheet has a different number of lines'
    diff = [i for i, (a, b) in enumerate(zip(fresh, filled)) if a != b]
    assert all(fresh[i].startswith('Problems:') and filled[i].startswith('Problems:') for i in diff), \
        'the filled sheet differs outside its Problems lines'
    ids, notes, cur = [], {}, None
    for line in filled:
        m = re.match(r'^## \d+\. (\S+)', line)
        if m:
            cur = m.group(1); ids.append(cur)
        elif line.startswith('Problems:') and line[len('Problems:'):].strip():
            notes[cur] = line[len('Problems:'):].strip()
    assert len(ids) == N and set(notes) == set(RESOLUTION), 'queries and resolutions differ: %s' % sorted(notes)
    assert all(n.startswith('(2)') for n in notes.values()), 'every query is about check (2)'
    texts = L.load_texts(); final = L.load_final(); a1 = L.load_annotator(1); a2 = L.load_annotator(2)
    queries = []
    for aid in ids:
        if aid not in notes:
            continue
        rids, changes, why = RESOLUTION[aid]
        res, _ = L.locate_links(aid, texts, final, a1, a2)
        links = {}
        for rid in rids:
            r = res[rid]; m = man['answers'][aid]['links'][rid]
            assert r['idx'] == m['idx'] and r['span'] == m['span'], 'location differs from the manifest: %s %s' % (aid, rid)
            assert r['source'] in ('a1', 'a2'), 'queried link was located from an annotator quote'
            links[rid] = dict(span=r['span'], sentences=r['idx'], from_quote_of={'a1': 'annotator 1', 'a2': 'annotator 2'}[r['source']])
        queries.append(dict(answer=aid, check=2, note=notes[aid], links=links,
                            queried_reading_would_change_G_or_Gx=changes, resolution=why))
    out = dict(note='Author spot check of the Study 3 versions; completed after the evaluator outputs existed (the API '
                    'runs were done first at the author\'s request); versions unchanged since the manifest.',
               seed=SEED, sampled=ids, n_sampled=len(ids), versions_sha256=man['sha256'],
               problems_check1_sentences=0, problems_check3_boundaries=0, n_queries_check2=len(queries),
               n_links_queried=sum(len(q['links']) for q in queries), queries=queries,
               construction_errors=0, versions_rebuilt=False,
               robustness='results/study3_spotcheck_robust.json: study3_analyze.py without the queried answers')
    json.dump(out, open(os.path.join(RES, 'study3_spotcheck.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('sampled %d; check (1) and (3) problems: 0; check (2) queries: %d answers, %d links; construction errors: 0'
          % (len(ids), len(queries), out['n_links_queried']))


if __name__ == '__main__':
    main()
