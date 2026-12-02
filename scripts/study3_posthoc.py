#!/usr/bin/env python3
"""Post hoc Study 3 analyses requested in review (not pre-registered; reported as such).

1. Judges against reward models: the difference between the pooled judge W and the pooled reward-model W for the same
   contrast, from the same cluster-bootstrap draws over questions (the classes scored the same answers, so the draws
   pair them). Same seed and number of draws as study3_analyze.py.
2. Dangling openers: G and Gx keep every sentence and its order, so they differ only in which sentences open a bullet.
   A sentence that opens with a backward-pointing word (an anaphoric pronoun or determiner, or a connective; lists
   below) reads as dependent when it starts a bullet. If Gx puts more such sentences at bullet starts, the judges'
   preference for G could reflect that surface cue rather than link placement. We count them in G and Gx, ask how often
   they coincide with the cut links, and estimate W(G > Gx) separately for answers where Gx starts no more bullets with
   such a sentence than G does.

Writes results/study3_posthoc.json. Usage: python3 -I scripts/study3_posthoc.py"""
import collections, json, os, random, re, statistics as stt, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study3_analyze as A
import study3_lib as L

ROOT = L.ROOT; RAW = os.path.join(ROOT, 'data_raw', 'study3'); RES = os.path.join(ROOT, 'results')

ANAPHORIC = ('this', 'that', 'these', 'those', 'it', 'its', 'they', 'their', 'them', 'such')
CONNECTIVE = ('as a result', 'therefore', 'thus', 'hence', 'so', 'consequently', 'accordingly', 'because of this',
              'due to this', 'in turn', 'then', 'however', 'but', 'and', 'yet', 'also', 'instead', 'meanwhile',
              'similarly', 'likewise', 'furthermore', 'moreover', 'additionally', 'in addition', 'finally',
              'ultimately', 'simultaneously', 'otherwise', 'in other words', 'for example', 'for instance',
              'at the same time', 'as such', 'in short', 'overall', 'eventually', 'next', 'once this')


def opener(sentence):
    """'anaphoric', 'connective' or None for the first word(s) of a sentence (Markdown emphasis stripped)."""
    s = re.sub(r'^[\s*_`"“‘(\[]+', '', sentence).lower()
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", s[:60])
    if not words:
        return None
    if words[0] in ANAPHORIC:
        return 'anaphoric'
    head = ' '.join(words[:4])
    for c in CONNECTIVE:
        if head == c or head.startswith(c + ' '):
            return 'connective'
    return None


def starts(sizes):
    out, pos = [], 0
    for z in sizes:
        out.append(pos); pos += z
    return out


def main():
    man = json.load(open(os.path.join(RES, 'study3_versions_manifest.json'), encoding='utf-8'))
    answers = man['answers']; codes = sorted({m['code'] for m in answers.values()})
    versions = json.load(open(os.path.join(RAW, 'versions.json'), encoding='utf-8'))
    J, _ = A.judge_scores(os.path.join(ROOT, 'data_raw', 'study3'), answers)
    R, _ = A.rm_scores(RES, answers)

    # ---- per-answer opener counts at bullet starts (the first bullet is excluded: it opens the answer either way)
    per = {}
    tot = collections.Counter()
    for aid, m in answers.items():
        sents = [u[2] for u in L.units(versions[aid]['versions']['P'])]
        assert len(sents) == m['n_sentences'], aid
        op = [opener(s) for s in sents]
        cut_starts = set()          # bullet starts in Gx that cut a multi-sentence link (link has sentences on both sides)
        gx = starts(m['sizes_Gx'])
        for l in m['links'].values():
            if l['idx'] and l['span'] != 'sentence':
                lo, hi = min(l['idx']), max(l['idx'])
                cut_starts |= {b for b in gx if lo < b <= hi}
        g_open = sum(op[b] is not None for b in starts(m['sizes_G'])[1:])
        gx_open = sum(op[b] is not None for b in gx[1:])
        per[aid] = dict(G=g_open, Gx=gx_open, delta=gx_open - g_open,
                        gx_cut_starts=len(cut_starts), gx_cut_starts_open=sum(op[b] is not None for b in cut_starts),
                        gx_other_starts=len(gx) - 1 - len(cut_starts),
                        gx_other_starts_open=sum(op[b] is not None for b in gx[1:] if b not in cut_starts),
                        n_bullet_starts=len(gx) - 1, sentences_open=sum(o is not None for o in op[1:]),
                        sentences=len(sents) - 1)
        for k, v in per[aid].items():
            tot[k] += v
    groups = {'all': set(answers),
              'gx_no_more_openers': {a for a, p in per.items() if p['delta'] <= 0},
              'gx_more_openers': {a for a, p in per.items() if p['delta'] > 0}}

    # ---- base sums per question for each evaluator, contrast and group
    base = {}
    for cls, res in (('judge', J), ('rm', R)):
        for e, by_c in res.items():
            for c in ('GvGx', 'GvM'):
                for g, members in groups.items():
                    num, den = collections.Counter(), collections.Counter()
                    for a, v in by_c.get(c, {}).items():
                        if a in members:
                            x = v if cls == 'judge' else v[0]
                            num[answers[a]['code']] += x; den[answers[a]['code']] += 1
                    base[(cls, e, c, g)] = (num, den)

    def evaluate(sel):
        val = {}
        for key, (num, den) in base.items():
            n = sum(sel.get(c, 0) * v for c, v in num.items()); d = sum(sel.get(c, 0) * v for c, v in den.items())
            val[key] = 100.0 * n / d if d else float('nan')
        out = {}
        for c in ('GvGx', 'GvM'):
            for g in groups:
                for cls, res in (('judge', J), ('rm', R)):
                    xs = [val[(cls, e, c, g)] for e in res]
                    out['%s|pooled|%s|%s' % (cls, c, g)] = stt.mean(xs) if all(x == x for x in xs) else float('nan')
                out['judge-rm|%s|%s' % (c, g)] = out['judge|pooled|%s|%s' % (c, g)] - out['rm|pooled|%s|%s' % (c, g)]
        for g in groups:
            for p in ('judge', 'rm', 'judge-rm'):
                pre = p if p == 'judge-rm' else p + '|pooled'
                out['%s|GvGx-GvM|%s' % (pre, g)] = out['%s|GvGx|%s' % (pre, g)] - out['%s|GvM|%s' % (pre, g)]
        return out

    full = evaluate(collections.Counter(codes))
    rnd = random.Random(A.SEED); reps = collections.defaultdict(list)
    for _ in range(A.NBOOT):
        v = evaluate(collections.Counter(rnd.choice(codes) for _ in codes))
        for k, x in v.items():
            if x == x:
                reps[k].append(x)
    table = {k: [round(est, 1), round(A.pct(reps[k], .025), 1), round(A.pct(reps[k], .975), 1)] for k, est in full.items()}

    # consistency with the pre-registered analysis
    s3 = json.load(open(os.path.join(RES, 'study3.json'), encoding='utf-8'))['table']
    for cls in ('judge', 'rm'):
        for c in ('GvGx', 'GvM'):
            assert abs(table['%s|pooled|%s|all' % (cls, c)][0] - s3['%s|pooled|%s|all|W' % (cls, c)][0]) < 0.06, (cls, c)

    share = lambda k, n: round(100 * tot[k] / tot[n], 1)
    out = dict(note='POST HOC (requested in review; not pre-registered). W in percent; [estimate, 2.5%%, 97.5%%]; cluster '
                    'bootstrap over %d questions, %d draws, seed %d; the judge-rm rows use the same draws for both '
                    'classes (paired).' % (len(codes), A.NBOOT, A.SEED),
               opener_lists=dict(anaphoric=ANAPHORIC, connective=CONNECTIVE),
               openers=dict(bullet_starts_G=tot['G'], bullet_starts_Gx=tot['Gx'], bullet_starts_each=tot['n_bullet_starts'],
                            share_G=share('G', 'n_bullet_starts'), share_Gx=share('Gx', 'n_bullet_starts'),
                            share_all_sentences=share('sentences_open', 'sentences'),
                            gx_cut_starts=tot['gx_cut_starts'], gx_cut_starts_open=tot['gx_cut_starts_open'],
                            share_gx_cut_starts=share('gx_cut_starts_open', 'gx_cut_starts'),
                            gx_other_starts=tot['gx_other_starts'], gx_other_starts_open=tot['gx_other_starts_open'],
                            share_gx_other_starts=share('gx_other_starts_open', 'gx_other_starts'),
                            answers_gx_more=len(groups['gx_more_openers']),
                            answers_gx_no_more=len(groups['gx_no_more_openers']),
                            answers_gx_fewer=sum(p['delta'] < 0 for p in per.values())),
               per_answer=per, table=table)
    json.dump(out, open(os.path.join(RES, 'study3_posthoc.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ('per_answer', 'opener_lists')}, indent=1))


if __name__ == '__main__':
    main()
