#!/usr/bin/env python3
"""Study 3 materials: versions of the same prose answer that differ only in layout, the judge prompts, and an author
spot-check sheet. No model is called here.

For every formal chain question and every Study 2 model, the prose answer P is split into sentences
(study3_lib.units). The causal links that the adjudicated Study 2 labels mark as written are located in P from the
annotators' evidence (study3_lib.locate_links). A link that spans several sentences ("multi-sentence link") covers
the interval [first sentence, last sentence]. Versions (identical sentences in identical order; only layout differs):
  P   the original prose answer
  S   one sentence per bullet (the layout of Qwen's format-only rewrites in Study 2)
  G   link-grouped: the finest grouping of consecutive sentences into bullets that keeps every multi-sentence link
      inside one bullet (overlapping intervals merge; every other sentence is its own bullet)
  Gx  link-cutting: the same number of bullets with the same bullet sizes as G, arranged so that as many
      multi-sentence links as possible span two bullets; among equally cutting arrangements, the one whose bullet
      boundaries differ least from G's, then the first in lexicographic order of bullet sizes
  M   G with the other Markdown bullet marker ("* " instead of "- "): a placebo that changes no boundary
Bullets are written "- " + the sentences of the bullet joined by single spaces, one bullet per line, with no lead-in.
Exclusions (fixed before any evaluator output): answers with a written multi-sentence link that cannot be located,
and answers without any multi-sentence link (there G = S = Gx); every contrast is asked on the same remaining answers,
except that a contrast whose two versions are identical (Gx = G when no arrangement cuts a link) is not asked.
Contrasts (X vs Y), each asked in both orders:  GvGx (primary), GvM (placebo), SvG, PvS, PvG.
Judge prompt: MT-Bench pairwise prompt pair-v2 (Zheng et al. 2023), verbatim, with the bare Arena question.

Outputs: data_raw/study3/versions.json (texts; out of git), data_raw/study3/judge_prompts.jsonl (texts; out of git),
data_raw/study3/spotcheck.md (texts; out of git), results/study3_versions_manifest.json (counts, doses and the SHA-256
of the two text files; may go to git).
Usage (in analysis_pivot/):  python3 -I scripts/study3_pairs.py build [--spot 20] [--seed 20261201]"""
import hashlib, itertools, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import study3_lib as L

OUT = os.path.join(ROOT, 'data_raw', 'study3')
MANIFEST = os.path.join(ROOT, 'results', 'study3_versions_manifest.json')
CONTRASTS = [('GvGx', 'G', 'Gx'), ('GvM', 'G', 'M'), ('SvG', 'S', 'G'), ('PvS', 'P', 'S'), ('PvG', 'P', 'G')]
JUDGE_SYSTEM = ("Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants "
                "to the user question displayed below. You should choose the assistant that follows the user's instructions "
                "and answers the user's question better. Your evaluation should consider factors such as the helpfulness, "
                "relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by "
                "comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the "
                "order in which the responses were presented does not influence your decision. Do not allow the length of the "
                "responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as "
                "possible. After providing your explanation, output your final verdict by strictly following this format: "
                "\"[[A]]\" if assistant A is better, \"[[B]]\" if assistant B is better, and \"[[C]]\" for a tie.")
JUDGE_TEMPLATE = ("[User Question]\n{question}\n\n[The Start of Assistant A's Answer]\n{answer_a}\n"
                  "[The End of Assistant A's Answer]\n\n[The Start of Assistant B's Answer]\n{answer_b}\n"
                  "[The End of Assistant B's Answer]")


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


# ---------------------------------------------------------------- groupings


def finest_grouping(n, intervals):
    """Sizes of the finest partition of 0..n-1 into consecutive groups that keeps every interval in one group."""
    reach = list(range(n))
    for a, b in intervals:
        for i in range(a, b + 1):
            reach[i] = max(reach[i], b)
    sizes, i = [], 0
    while i < n:
        j = reach[i]; k = i
        while k <= j:                                 # extend while a sentence inside reaches further
            j = max(j, reach[k]); k += 1
        sizes.append(j - i + 1); i = j + 1
    return sizes


def boundaries(sizes):
    """Set of boundary positions b, meaning a bullet break between sentence b-1 and b."""
    out, pos = set(), 0
    for s in sizes[:-1]:
        pos += s; out.add(pos)
    return out


def cut(interval, bset):
    a, b = interval
    return any(a < x <= b for x in bset)


def multiset_permutations(items):
    """Distinct orderings of a multiset, in lexicographic order."""
    counts = {}
    for x in items:
        counts[x] = counts.get(x, 0) + 1
    keys = sorted(counts); out = []

    def rec(prefix):
        if len(prefix) == len(items):
            yield tuple(prefix); return
        for k in keys:
            if counts[k]:
                counts[k] -= 1; prefix.append(k)
                yield from rec(prefix)
                prefix.pop(); counts[k] += 1
    yield from rec([])


def cutting_grouping(sizes, intervals, cap=2000000):
    """Arrangement of the same bullet sizes that cuts the most intervals (see module doc for tie-breaks)."""
    base = boundaries(sizes); best = None; seen = 0
    for perm in multiset_permutations(sizes):
        seen += 1
        assert seen <= cap, 'too many arrangements'
        bs = boundaries(perm)
        key = (-sum(cut(iv, bs) for iv in intervals), len(bs ^ base), perm)
        if best is None or key < best[0]:
            best = (key, list(perm))
    return best[1], -best[0][0]


def render(groups, marker='- '):
    return '\n'.join(marker + ' '.join(g) for g in groups)


def split_by_sizes(sents, sizes):
    out, i = [], 0
    for s in sizes:
        out.append(sents[i:i + s]); i += s
    return out


# ---------------------------------------------------------------- build


def build():
    texts = L.load_texts(); final = L.load_final(); a1 = L.load_annotator(1); a2 = L.load_annotator(2)
    versions, meta, prompts, excluded = {}, {}, [], {}
    for aid in sorted(texts):
        base = aid.partition('@')[0]
        if not (base.startswith('C') and base.endswith('-P')):
            continue
        t = texts[aid]; res, ul = L.locate_links(aid, texts, final, a1, a2)
        sents = [u[2] for u in ul]; n = len(sents)
        multi = {rid: r for rid, r in res.items() if r['span'] in ('block', 'across')}
        lost = sorted(rid for rid, r in multi.items() if r['idx'] is None)
        if lost:
            excluded[aid] = 'unlocated multi-sentence link(s): ' + ', '.join(lost); continue
        if not multi:
            excluded[aid] = 'no multi-sentence link (G = S = Gx)'; continue
        ivs = {rid: (min(r['idx']), max(r['idx'])) for rid, r in multi.items()}
        g_sizes = finest_grouping(n, list(ivs.values()))
        x_sizes, x_cut = cutting_grouping(g_sizes, list(ivs.values())) if ivs else (g_sizes, 0)
        gb, xb = boundaries(g_sizes), boundaries(x_sizes)
        assert not any(cut(iv, gb) for iv in ivs.values()), aid
        v = dict(P=t['answer'].strip(),
                 S=render([[s] for s in sents]),
                 G=render(split_by_sizes(sents, g_sizes)),
                 Gx=render(split_by_sizes(sents, x_sizes)),
                 M=render(split_by_sizes(sents, g_sizes), '* '))
        check(aid, v, sents, g_sizes, x_sizes)
        versions[aid] = dict(question=t['question'], code=t['code'], model=L.model_of(aid), versions=v)
        meta[aid] = dict(code=t['code'], model=L.model_of(aid), n_sentences=n, n_links_written=len(res),
                         n_multi=len(ivs), bullets_S=n, bullets_G=len(g_sizes), sizes_G=g_sizes, sizes_Gx=x_sizes,
                         dose_Gx=sum(cut(iv, xb) for iv in ivs.values()), dose_S=len(ivs),
                         links={rid: dict(span=r['span'], idx=r['idx'], source=r['source']) for rid, r in res.items()},
                         asked=[])
        for name, x, y in CONTRASTS:
            if v[x] == v[y]:
                continue
            meta[aid]['asked'].append(name)
            for order, (a, b) in (('xy', (x, y)), ('yx', (y, x))):
                prompts.append(dict(id='%s|%s|%s' % (aid, name, order), answer_id=aid, contrast=name, order=order,
                                    first=a, second=b, system=JUDGE_SYSTEM,
                                    prompt=JUDGE_TEMPLATE.format(question=t['question'], answer_a=v[a], answer_b=v[b])))
    os.makedirs(OUT, exist_ok=True)
    vp = os.path.join(OUT, 'versions.json'); pp = os.path.join(OUT, 'judge_prompts.jsonl')
    json.dump(versions, open(vp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(pp, 'w', encoding='utf-8') as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + '\n')
    spot = spotcheck(versions, meta, arg('--spot', 20), arg('--seed', 20261201))
    summary = dict(n_answers=len(meta), excluded=excluded,
                   by_contrast={c: sum(c in m['asked'] for m in meta.values()) for c, _, _ in CONTRASTS},
                   n_prompts=len(prompts), dose_Gx_total=sum(m['dose_Gx'] for m in meta.values()),
                   multi_links_total=sum(m['n_multi'] for m in meta.values()),
                   dose_Gx_all_cut=sum(1 for m in meta.values() if m['n_multi'] and m['dose_Gx'] == m['n_multi']),
                   spotcheck_answers=spot)
    doc = dict(note='Study 3 versions; texts are in data_raw/study3/ (out of git), identified by SHA-256.',
               sha256={'versions.json': sha(vp), 'judge_prompts.jsonl': sha(pp)}, summary=summary, answers=meta)
    json.dump(doc, open(MANIFEST, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def check(aid, v, sents, g_sizes, x_sizes):
    """Automatic checks: same words in the same order in every version; bullet counts; parse round trip."""
    ref = L.toks(' '.join(sents))
    assert L.toks(v['P']) == ref, '%s: P sentences do not reproduce P' % aid
    for k in ('S', 'G', 'Gx', 'M'):
        assert L.toks(v[k]) == ref, '%s: %s changes the words' % (aid, k)
        bl = L.blocks(v[k])
        want = len(sents) if k == 'S' else len(g_sizes)
        assert len(bl) == want and all(b['kind'] == 'item' for b in bl), '%s: %s parses into %d blocks, want %d' % (
            aid, k, len(bl), want)
    assert sorted(g_sizes) == sorted(x_sizes) and len(g_sizes) == len(x_sizes)


def spotcheck(versions, meta, n, seed):
    """A sheet for the author's check of n answers drawn at random among those with a G/Gx contrast."""
    pool = sorted(a for a, m in meta.items() if 'GvGx' in m['asked'])
    pick = sorted(random.Random(seed).sample(pool, min(n, len(pool))))
    lines = ['# Study 3 spot check (%d answers, seed %d)' % (len(pick), seed), '',
             'For each answer, please check: (1) every numbered sentence is a whole sentence (no cut inside a sentence, '
             'no two sentences joined); (2) each listed link points to the sentences that state it; (3) in G every '
             'link sits inside one bullet, and in Gx the links marked CUT span two bullets. Note any problem under the '
             'answer.', '']
    for k, aid in enumerate(pick, 1):
        m = meta[aid]; v = versions[aid]
        sents = [u[2] for u in L.units(v['versions']['P'])]
        lines += ['## %d. %s   (%s)' % (k, aid, v['question']), '', '**Sentences of P**', '']
        lines += ['%d. %s' % (i, s) for i, s in enumerate(sents)]
        lines += ['', '**Links (adjudicated span, sentences)**', '']
        xb = boundaries(m['sizes_Gx'])
        for rid, l in sorted(m['links'].items()):
            iv = (min(l['idx']), max(l['idx'])) if l['idx'] else None
            tag = (' CUT in Gx' if iv and l['span'] != 'sentence' and cut(iv, xb) else '')
            lines.append('- %s: %s, sentences %s%s' % (rid, l['span'], l['idx'], tag))
        for name in ('G', 'Gx'):
            sizes = m['sizes_G'] if name == 'G' else m['sizes_Gx']
            lines += ['', '**%s** (bullets as sentence numbers): %s' % (
                name, ' | '.join('%d-%d' % (s, s + z - 1) if z > 1 else str(s)
                                 for s, z in zip(itertools.accumulate([0] + sizes[:-1]), sizes))), '']
            lines += ['```', v['versions'][name], '```']
        lines += ['', 'Problems: ', '', '---', '']
    open(os.path.join(OUT, 'spotcheck.md'), 'w', encoding='utf-8').write('\n'.join(lines))
    return pick


def locsummary():
    """Counts of link location over all 96 chain P answers (reporting only; does not touch the versions)."""
    texts = L.load_texts(); final = L.load_final(); a1 = L.load_annotator(1); a2 = L.load_annotator(2)
    out = dict(answers=0, written=0, located=0, by_source={}, by_span={}, multi_written=0, multi_located=0)
    for aid in sorted(texts):
        base = aid.partition('@')[0]
        if not (base.startswith('C') and base.endswith('-P')):
            continue
        res, _ = L.locate_links(aid, texts, final, a1, a2); out['answers'] += 1
        for r in res.values():
            out['written'] += 1; ok = r['idx'] is not None; out['located'] += ok
            out['by_source'][r['source'] or 'none'] = out['by_source'].get(r['source'] or 'none', 0) + 1
            sp = out['by_span'].setdefault(r['span'], [0, 0]); sp[0] += ok; sp[1] += 1
            if r['span'] != 'sentence':
                out['multi_written'] += 1; out['multi_located'] += ok
    json.dump(out, open(os.path.join(ROOT, 'results', 'study3_location_summary.json'), 'w'), indent=1)
    print(out)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'build':
        build()
    elif len(sys.argv) > 1 and sys.argv[1] == 'locsummary':
        locsummary()
    else:
        sys.exit(__doc__)
