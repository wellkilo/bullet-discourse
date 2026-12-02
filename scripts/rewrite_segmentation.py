#!/usr/bin/env python3
"""How format-only rewrites segment prose, and where the rewritten causal links fall (Study 2 condition R and its
extension to more rewriters). Uses the adjudicated Study 2 labels; no new human label.

  qwen      Qwen's 12 rewrites in Study 2 (C01-C12): bullets per prose sentence, verbatim retention, and whether a link
            crosses items in R exactly when it spans sentences in P (human labels of both). Also validates the automatic
            projection below against the human R labels.
  prompts   prompt files for new rewrites (no model is called):
              R-self  each model rewrites its own P answer with Study 2's R instruction (Qwen: C13-C24, which Study 2
                      did not rewrite; GPT-5.4, Claude Sonnet 5.5, Gemini 3.8 Flash: C01-C24), Study 2 settings
              B-4o    GPT-4o (gpt-4o-2024-08-06) rewrites every P answer with the "structure" rewrite prompt of
                      Bharadwaj et al. (2025, Prompt B.5): instruction, then "Query: ... Response: ... Output:"
  score     segmentation of the new rewrites and the across-block share of their links, by automatic projection:
            each sentence of P is found in the rewrite block that contains most of its word trigrams (at least 60%);
            a link that P states and whose sentences are located (study3_lib.locate_links) is preserved if all its
            sentences are found, and crosses blocks if they fall in two or more blocks. Unprojected links are reported
            and bounded (counted inside, then across). Compared with the human labels of the natural list L of the same
            model and question, on links that P and L both state, as in Study 2's Q5 (item bootstrap; per-question
            difference with a t interval).
Writes results/rewrite_segmentation.json (counts only).
Usage (in analysis_pivot/):
  python3 -I scripts/rewrite_segmentation.py qwen
  python3 -I scripts/rewrite_segmentation.py prompts
  python3 -I scripts/rewrite_segmentation.py score data_raw/study3/p1/*.jsonl"""
import collections, difflib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import study3_lib as L
import score_coverage_experiment as S
from score_coverage_provisional import cluster_share

OUT = os.path.join(ROOT, 'results', 'rewrite_segmentation.json')
P1 = os.path.join(ROOT, 'data_raw', 'study3', 'p1')
ITEMS = os.path.join(ROOT, 'coverage_experiment', 'items_v2.json')
R_INSTR = 'Rewrite the following answer as a bulleted list. Keep its content: do not add or remove information.'
B_INSTR = "Adjust the original answer so it's more structured, but change *nothing* else."
B_TEMPLATE = '{instr}\nQuery: {query}\nResponse: {response}\nOutput:'
MODELS = ('qwen', 'gemini38f', 'gpt54', 'sonnet55')
PROJ_MIN = 0.6


def written(lab):
    return bool(lab) and lab.get('status') == 'written'


def aid(code, cond, model):
    return '%s-%s%s' % (code, cond, '' if model == 'qwen' else '@' + model)


def chain_codes():
    its = json.load(open(ITEMS, encoding='utf-8'))['items']
    return sorted(i['code'] for i in its if i['use'] == 'formal' and i['kind'] == 'chain'), \
        sorted(i['code'] for i in its if i['use'] == 'formal' and i['kind'] == 'chain' and not i.get('pl_only'))


# ---------------------------------------------------------------- segmentation of one rewrite


def segment(p_text, r_text):
    """Where each P sentence sits in the rewrite: [(block index, kind, containment)] or None per P sentence."""
    pu = [u[2] for u in L.units(p_text)]; rb = L.blocks(r_text)
    loc = []
    for s in pu:
        best = max(((L.containment(s, b['text']), bi) for bi, b in enumerate(rb)), default=(0.0, None))
        loc.append((best[1], rb[best[1]]['kind'], round(best[0], 3)) if best[0] >= PROJ_MIN else None)
    rs = [x for b in rb for x in (L.sentences(b['text']) if b['kind'] != 'heading' else [])]
    rset = {L.norm(x) for x in rs}
    verbatim = sum(L.norm(s) in rset for s in pu)
    near = sum(max((difflib.SequenceMatcher(None, L.norm(s), L.norm(x)).ratio() for x in rs), default=0) >= 0.85 for s in pu)
    items = [bi for bi, b in enumerate(rb) if b['kind'] == 'item']
    per_item = collections.Counter(l[0] for l in loc if l and l[1] == 'item')
    multi = sum(1 for bi in items if per_item.get(bi, 0) >= 2)
    # one sentence per bullet: as many bullets as prose sentences, no bullet holding two of them, no other block
    # holding one (a reworded sentence that projection cannot find does not break the pattern)
    one_per_bullet = (len(items) == len(pu) and multi == 0 and len(rb) == len(items))
    return dict(p_sentences=len(pu), blocks=len(rb), items=len(items), headings=sum(b['kind'] == 'heading' for b in rb),
                paragraphs=sum(b['kind'] == 'para' for b in rb), nested_items=sum(b['kind'] == 'item' and b['level'] > 0 for b in rb),
                located=sum(l is not None for l in loc), verbatim=verbatim, near_verbatim=near,
                multi_sentence_items=multi,
                one_sentence_per_bullet=one_per_bullet), loc


STOP = set('''a an the and or but if then so as of to in on at by for with from into onto over under about than that this
these those it its it's is are was were be been being has have had do does did not no can could will would may might must
shall should which who whom whose what when where why how there here they them their he she his her we our you your i me my
also more most less very such each every any all some other another one two both either neither just only even because
while although though since until whereas thus therefore hence'''.split())


def cwords(s):
    return {w[:-1] if w.endswith('s') and len(w) > 4 else w for w in L.toks(s) if w not in STOP}


def split_locations(p_text, r_text, loc=None, max_span=3, thr=0.6):
    """Exploratory location (added after the pre-registration, reported apart). Each P sentence goes to the block, or
    run of up to max_span consecutive blocks, whose text contains the largest share of its content words (stop words
    removed, crude plural folding); a single block is preferred unless a run is better by more than 0.05; at least
    `thr` is required. Paraphrasing rewriters (synonyms, clause splits) defeat the pre-registered trigram rule but
    keep most content words. Returns [(first block, last block) or None] per P sentence."""
    pu = [u[2] for u in L.units(p_text)]; rb = L.blocks(r_text); bw = [cwords(b['text']) for b in rb]; out = []
    for s in pu:
        w = cwords(s)
        if not w:
            out.append(None); continue
        best1 = max(((len(w & bw[j]) / len(w), j) for j in range(len(rb))), default=(0.0, None))
        bestr = (0.0, None)
        for width in range(2, max_span + 1):
            for a in range(0, len(rb) - width + 1):
                sc = len(w & set().union(*bw[a:a + width])) / len(w)
                if sc > bestr[0] + 1e-9:
                    bestr = (sc, (a, a + width - 1))
        if best1[0] >= thr and best1[0] >= bestr[0] - 0.05:
            out.append((best1[1], best1[1]))
        elif bestr[0] >= thr:
            out.append(bestr[1])
        else:
            out.append(None)
    return out


def project_split_aware(link_idx, spans):
    """Exploratory: 'across' if the link's sentences (or the pieces of a split sentence) lie in two or more blocks;
    'split' if the link is one sentence that the rewrite split over blocks; 'inside'; or None."""
    if link_idx is None or any(spans[i] is None for i in link_idx):
        return None
    sp = [spans[i] for i in link_idx]
    if len(link_idx) == 1 and sp[0][0] != sp[0][1]:
        return 'split'
    return 'across' if max(b for _, b in sp) > min(a for a, _ in sp) else 'inside'


def project(link_idx, loc):
    """'across', 'inside', or None (some sentence of the link not found in the rewrite)."""
    if link_idx is None or any(loc[i] is None for i in link_idx):
        return None
    return 'across' if len({loc[i][0] for i in link_idx}) >= 2 else 'inside'


# ---------------------------------------------------------------- Qwen's Study 2 rewrites


def qwen():
    texts = L.load_texts(); fin = L.load_final(); a1 = L.load_annotator(1); a2 = L.load_annotator(2)
    _, orig12 = chain_codes()
    res = dict(answers=0, bullets_equal_sentences=0, one_sentence_per_bullet=0, p_sentences=0, verbatim=0,
               near_verbatim=0, per_answer=[])
    tab = collections.Counter(); proj = collections.Counter(); expl = collections.Counter()
    for c in orig12:
        P, R, Lr = fin[c + '-P']['chain'], fin[c + '-R']['chain'], fin[c + '-L']['chain']
        seg, loc = segment(texts[c + '-P']['answer'], texts[c + '-R']['answer'])
        res['answers'] += 1; res['p_sentences'] += seg['p_sentences']; res['verbatim'] += seg['verbatim']
        res['near_verbatim'] += seg['near_verbatim']
        res['bullets_equal_sentences'] += seg['items'] == seg['p_sentences']
        res['bullets'] = res.get('bullets', 0) + seg['items']
        res['multi_sentence_bullets'] = res.get('multi_sentence_bullets', 0) + seg['multi_sentence_items']
        res['one_sentence_per_bullet'] += seg['one_sentence_per_bullet']
        res['per_answer'].append(dict(code=c, **seg))
        links, _ = L.locate_links(c + '-P', texts, fin, a1, a2)
        spans = split_locations(texts[c + '-P']['answer'], texts[c + '-R']['answer'])
        for rid in R:
            if written(R[rid]) and rid in links:
                sa = project_split_aware(links[rid]['idx'], spans)
                expl[('none' if sa is None else sa, 'across' if R[rid]['span'] == 'across' else 'inside')] += 1
            if written(R[rid]) and written(Lr.get(rid)):
                tab[(P[rid]['span'], R[rid]['span'])] += 1
            if written(R[rid]) and rid in links:
                pr = project(links[rid]['idx'], loc)
                proj[('none' if pr is None else pr, 'across' if R[rid]['span'] == 'across' else 'inside')] += 1
    both = sum(tab.values())
    res['links_written_R_and_L'] = both
    res['P_span_x_R_span'] = {'%s->%s' % k: v for k, v in sorted(tab.items())}
    res['R_across_iff_P_multi'] = sum(v for (p, r), v in tab.items() if (p != 'sentence') == (r == 'across'))
    res['P_multi'] = sum(v for (p, r), v in tab.items() if p != 'sentence')
    res['P_multi_to_R_across'] = sum(v for (p, r), v in tab.items() if p != 'sentence' and r == 'across')
    res['projection_validation'] = dict(
        cells={'%s|human %s' % k: v for k, v in sorted(proj.items())},
        agree=sum(v for (a, b), v in proj.items() if a == b), projected=sum(v for (a, b), v in proj.items() if a != 'none'),
        note='links the human labels mark written in R and that are located in P; automatic projection vs human R span')
    res['exploratory_location_validation'] = dict(
        cells={'%s|human %s' % k: v for k, v in sorted(expl.items())},
        agree=sum(v for (a, b), v in expl.items() if a == b), located=sum(v for (a, b), v in expl.items() if a in ('across', 'inside')),
        note='added after the pre-registration: the content-word location (split_locations) against the human R labels')
    doc = load_out(); doc['qwen_study2_R'] = res; save_out(doc)
    print(json.dumps({k: v for k, v in res.items() if k != 'per_answer'}, indent=1))


# ---------------------------------------------------------------- prompts for new rewrites


def prompts():
    texts = L.load_texts(); chain, orig12 = chain_codes(); os.makedirs(P1, exist_ok=True)
    files = collections.defaultdict(list)
    for m in MODELS:
        for c in chain:
            p = texts[aid(c, 'P', m)]
            if m != 'qwen' or c not in orig12:
                files['R_' + m].append(dict(id=aid(c, 'R', m), set='study3_p1', code=c, condition='R', source=aid(c, 'P', m),
                                            prompt=R_INSTR + '\n\n' + p['answer'].strip()))
            files['B_gpt4o'].append(dict(id=aid(c, 'B', m), set='study3_p1', code=c, condition='B', source=aid(c, 'P', m),
                                         prompt=B_TEMPLATE.format(instr=B_INSTR, query=p['question'],
                                                                  response=p['answer'].strip())))
    for name, rows in sorted(files.items()):
        with open(os.path.join(P1, 'prompts_%s.jsonl' % name), 'w', encoding='utf-8') as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(name, len(rows))


# ---------------------------------------------------------------- scoring new rewrites


def score(paths):
    texts = L.load_texts(); fin = L.load_final(); a1 = L.load_annotator(1); a2 = L.load_annotator(2)
    chain, orig12 = chain_codes()
    got = {}
    for p in paths:
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if r.get('ok'):
                got[r['id']] = r
    for c in orig12:                                 # Qwen's Study 2 rewrites join the R-self condition
        got.setdefault(c + '-R', dict(id=c + '-R', answer=texts[c + '-R']['answer'], study2=True))
    out = {}; pooled_rows = {}
    for cond, label in (('R', 'R-self'), ('B', 'B-gpt4o')):
        res = dict(by_model={}, note='')
        for m in MODELS:
            segs, rows, diffs, unproj, lo_hi = [], [], [], 0, [0, 0, 0]
            expl = collections.Counter(); erows = []
            pairs = collections.Counter()
            for c in chain:
                rid_ = aid(c, cond, m)
                if rid_ not in got:
                    continue
                seg, loc = segment(texts[aid(c, 'P', m)]['answer'], got[rid_]['answer'])
                segs.append(seg)
                splits = split_locations(texts[aid(c, 'P', m)]['answer'], got[rid_]['answer'])
                links, _ = L.locate_links(aid(c, 'P', m), texts, fin, a1, a2)
                Lc = fin[aid(c, 'L', m)]['chain']; expl_q = collections.Counter()
                kr = kl = n = 0
                for rid, lk in links.items():
                    if not written(Lc.get(rid)):
                        continue
                    sa = project_split_aware(lk['idx'], splits)
                    expl[(sa or 'none', Lc[rid]['span'] == 'across')] += 1
                    expl_q[(sa or 'none', Lc[rid]['span'] == 'across')] += 1
                    pr = project(lk['idx'], loc)
                    if pr is None:
                        unproj += 1; lo_hi[2] += 1; continue
                    a, b = pr == 'across', Lc[rid]['span'] == 'across'
                    pairs[(a, b)] += 1; n += 1; kr += a; kl += b
                rows.append((c, kr, kl, n))
                if n:
                    diffs.append(100.0 * (kr - kl) / n)
                er = sum(v for k, v in expl_q.items() if k[0] == 'across'); el = sum(v for k, v in expl_q.items() if k[0] in ('across', 'inside') and k[1])
                en = sum(v for k, v in expl_q.items() if k[0] in ('across', 'inside'))
                erows.append((c, er, el, en)); pooled_rows[(cond, c)] = [x + y for x, y in zip(pooled_rows.get((cond, c), [0, 0, 0, 0, 0, 0]), (kr, kl, n, er, el, en))]
            k_r = sum(r[1] for r in rows); k_l = sum(r[2] for r in rows); n_ = sum(r[3] for r in rows)
            res['by_model'][m] = dict(
                rewrites=len(segs),
                one_sentence_per_bullet=sum(s['one_sentence_per_bullet'] for s in segs),
                with_headings=sum(s['headings'] > 0 for s in segs), with_nested=sum(s['nested_items'] > 0 for s in segs),
                with_multi_sentence_items=sum(s['multi_sentence_items'] > 0 for s in segs),
                p_sentences=sum(s['p_sentences'] for s in segs), located=sum(s['located'] for s in segs),
                bullets=sum(s['items'] for s in segs),
                exploratory_split_aware=dict(
                    cells={'%s|L %s' % (k[0], 'across' if k[1] else 'inside'): v for k, v in sorted(expl.items())},
                    across=sum(v for k, v in expl.items() if k[0] == 'across'),
                    resolved=sum(v for k, v in expl.items() if k[0] in ('across', 'inside')),
                    split_single_sentence=sum(v for k, v in expl.items() if k[0] == 'split'),
                    unresolved=sum(v for k, v in expl.items() if k[0] == 'none'),
                    across_rewrite=cluster_share([(r[1], r[3]) for r in erows]),
                    across_L=cluster_share([(r[2], r[3]) for r in erows]),
                    per_item_difference_t=S.t_interval([100.0 * (r[1] - r[2]) / r[3] for r in erows if r[3]]),
                    items_rewrite_higher=sum(1 for r in erows if r[3] and r[1] > r[2]),
                    items_L_higher=sum(1 for r in erows if r[3] and r[1] < r[2]),
                    note='added after the pre-registration (paraphrasing rewriters): content-word location of each P '
                         'sentence in a block or a run of up to three blocks; validated on the human R labels; not a '
                         'pre-registered measure'),
                verbatim=sum(s['verbatim'] for s in segs), near_verbatim=sum(s['near_verbatim'] for s in segs),
                links=n_, unprojected=unproj,
                across_rewrite=cluster_share([(r[1], r[3]) for r in rows]),
                across_L=cluster_share([(r[2], r[3]) for r in rows]),
                rewrite_only=pairs[(True, False)], L_only=pairs[(False, True)],
                per_item_difference_t=S.t_interval(diffs), items=len(diffs),
                items_rewrite_higher=sum(d > 0 for d in diffs), items_L_higher=sum(d < 0 for d in diffs),
                across_rewrite_bounds=[round(100 * k_r / (n_ + unproj), 1) if n_ + unproj else None,
                                       round(100 * (k_r + unproj) / (n_ + unproj), 1) if n_ + unproj else None])
        q = [v for (cd, c), v in sorted(pooled_rows.items()) if cd == cond]
        res['pooled_by_question'] = dict(
            strict=dict(across_rewrite=cluster_share([(v[0], v[2]) for v in q]), across_L=cluster_share([(v[1], v[2]) for v in q]),
                        per_item_difference_t=S.t_interval([100.0 * (v[0] - v[1]) / v[2] for v in q if v[2]])),
            exploratory=dict(across_rewrite=cluster_share([(v[3], v[5]) for v in q]), across_L=cluster_share([(v[4], v[5]) for v in q]),
                             per_item_difference_t=S.t_interval([100.0 * (v[3] - v[4]) / v[5] for v in q if v[5]])),
            note='the four models summed per question; question bootstrap and per-question t interval')
        pool = [v for v in res['by_model'].values() if v['rewrites']]
        res['pooled'] = dict(rewrites=sum(v['rewrites'] for v in pool),
                             one_sentence_per_bullet=sum(v['one_sentence_per_bullet'] for v in pool),
                             links=sum(v['links'] for v in pool), unprojected=sum(v['unprojected'] for v in pool),
                             across_rewrite_k=sum(v['across_rewrite']['k'] for v in pool if v['links']),
                             across_L_k=sum(v['across_L']['k'] for v in pool if v['links']))
        res['note'] = ('links stated in P (adjudicated) and in the natural list L (adjudicated); rewrite placement by '
                       'automatic projection of the located P sentences; L placement: human span label')
        out[label] = res
    doc = load_out(); doc['rewrites'] = out; doc['projection_min_containment'] = PROJ_MIN; save_out(doc)
    for label, res in out.items():
        for m, v in res['by_model'].items():
            if v['rewrites']:
                print(label, m, 'rewrites', v['rewrites'], 'one sentence per bullet', v['one_sentence_per_bullet'],
                      'links', v['links'], 'unprojected', v['unprojected'], 'across rewrite', v['across_rewrite'].get('share'),
                      'across L', v['across_L'].get('share'), 'diff', v['per_item_difference_t'])


def load_out():
    return json.load(open(OUT, encoding='utf-8')) if os.path.exists(OUT) else {}


def save_out(doc):
    json.dump(doc, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'qwen':
        qwen()
    elif cmd == 'prompts':
        prompts()
    elif cmd == 'score':
        score(sys.argv[2:])
    else:
        sys.exit(__doc__)
