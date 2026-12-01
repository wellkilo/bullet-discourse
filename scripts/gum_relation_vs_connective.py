#!/usr/bin/env python3
"""What relation labels add over connective counts, on the human relation annotation of GUM (eRST).

For every eRST relation in the written documents of GUM (the population of Figure 2a / proposal Figure 3a) whose
two spans meet at a sentence, paragraph, bullet-item or numbered-item boundary, we record:
  - the relation class (Appendix A mapping: implication-bearing, sequence, elaboration, contrast, independent);
  - eRST's own discourse-marker signal for the relation (any 'dm' signal anywhere in it, as annotated);
  - our automatic opener rule (ling_profile.opener, the one used for model answers): whether the unit after the
    boundary opens with a linking connective (after a label, for list items).
We then report, by boundary type: how many implication-bearing relations a connective count can see (by our rule and by
eRST's markers); what share of connective-opened boundaries are not implication-bearing; and the class mix behind the
unmarked boundaries, which a connective count cannot tell apart. Examples of each kind of disagreement are drawn from
documents outside the reddit genre (whose text GUM does not redistribute).
Usage: python3 -I gum_relation_vs_connective.py gum_root out.json"""
import collections, glob, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ling_profile as lp                                   # noqa: E402
from gum_struct import junction, read_rs4, read_tei, relations   # noqa: E402

CLS = {'causal-cause': 'implication', 'causal-result': 'implication', 'contingency-condition': 'implication',
       'explanation-evidence': 'implication', 'explanation-justify': 'implication', 'explanation-motivation': 'implication',
       'purpose-goal': 'implication', 'adversative-concession': 'implication', 'joint-sequence': 'sequence',
       'elaboration-additional': 'elaboration', 'restatement-partial': 'elaboration', 'adversative-contrast': 'contrast',
       'adversative-antithesis': 'contrast', 'joint-list': 'independent', 'joint-disjunction': 'independent',
       'joint-other': 'independent'}
WRITTEN = {'academic', 'bio', 'essay', 'fiction', 'letter', 'news', 'reddit', 'textbook', 'voyage', 'whow'}
BOUNDS = ('sentence', 'paragraph', 'item-bullet', 'item-ordered')
CLASSES = ('implication', 'sequence', 'elaboration', 'contrast', 'independent')


def genre(d):
    return re.match(r'(GUM|GENTLE)_([a-z]+)_', d).group(2)


def opener_of(words):
    """Opener class of a unit by the rule used for model answers (label skipped)."""
    t = lp.tokenize(' '.join(words))
    isl, rest, _ = lp.label_split(t)
    return lp.opener(t) or (lp.opener(rest) if isl else None)


def unit_span(toks, i, step):
    """Token indices of the unit (item if in a list, else sentence) containing token i, walking in direction step."""
    key = (lambda t: t['items'][-1][0]) if toks[i]['items'] else (lambda t: ('s', t['s']))
    k0 = key(toks[i]); out = [i]; k = i + step
    while 0 <= k < len(toks) and (key(toks[k]) if (toks[k]['items'] or not toks[i]['items']) else None) == k0 and len(out) < 45:
        out.append(k); k += step
    return sorted(out)


def text(toks, idx):
    s = ' '.join(lp.merge_clitics([toks[k]['word'] for k in idx]))
    s = re.sub(r' ([.,;:!?%)\]])', r'\1', s); s = re.sub(r'([(\[$]) ', r'\1', s)
    return s


def main():
    root, out = sys.argv[1], sys.argv[2]
    rows, examples = [], collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(root, 'rst', 'rstweb', '*.rs4'))):
        d = os.path.basename(f)[:-4]
        if not d.startswith('GUM_') or genre(d) not in WRITTEN:
            continue
        nodes, kids, sig, types, sec, pos = read_rs4(f)
        toks = read_tei(os.path.join(root, 'xml', d + '.xml'))
        for r in relations(nodes, kids, sig, types):
            j = r['j']
            if not (0 <= j < len(toks) - 1):
                continue
            b = junction(toks, j); c = CLS.get(r['rel'])
            if b not in BOUNDS or c is None:
                continue
            s = r['sig'] + r.get('sig_a', [])
            right = unit_span(toks, j + 1, +1)
            o = opener_of([toks[k]['word'] for k in right[:12]])
            row = dict(doc=d, genre=genre(d), rel=r['rel'], cls=c, b=b, dm=any(x[0] == 'dm' for x in s),
                       linked=o in lp.LINKING, opener=o)
            rows.append(row)
            if row['genre'] != 'reddit':
                ex = dict(doc=d, rel=r['rel'], cls=c, boundary=b, erst_dm=row['dm'], opener=o,
                          left=text(toks, unit_span(toks, j, -1)), right=text(toks, right))
                if c == 'implication' and b in ('item-bullet', 'item-ordered'):
                    examples['implication_across_item'].append(ex)
                elif c == 'implication' and b == 'sentence' and not row['dm'] and not row['linked']:
                    examples['implication_unmarked_across_sentence'].append(ex)
                elif c in ('independent', 'elaboration') and row['linked'] and b in BOUNDS:
                    examples['connective_on_non_implication'].append(ex)
    res = dict(note='GUM written documents (the population of Figure 2a). eRST dm: any discourse-marker signal annotated '
                    'for the relation. Our rule: the next unit opens with a linking connective (ling_profile.LINKING), the '
                    'measure applied to model answers. Percent values.', relations=len(rows),
               docs=len({r['doc'] for r in rows}))
    by = {}
    for b in BOUNDS + ('all four',):
        S = [r for r in rows if r['b'] == b or b == 'all four']
        d = dict(n=len(S))
        for c in CLASSES:
            T = [r for r in S if r['cls'] == c]
            d[c] = dict(n=len(T), share=round(100 * len(T) / max(1, len(S)), 1),
                        erst_dm=round(100 * sum(r['dm'] for r in T) / max(1, len(T)), 1),
                        our_connective=round(100 * sum(r['linked'] for r in T) / max(1, len(T)), 1))
        L = [r for r in S if r['linked']]
        d['connective_opened'] = dict(n=len(L), **{c: round(100 * sum(r['cls'] == c for r in L) / max(1, len(L)), 1) for c in CLASSES})
        U = [r for r in S if not r['linked']]
        d['unmarked'] = dict(n=len(U), **{c: round(100 * sum(r['cls'] == c for r in U) / max(1, len(U)), 1) for c in CLASSES})
        d['openers_on_connective_opened'] = collections.Counter(r['opener'] for r in L).most_common()
        by[b] = d
    res['by_boundary'] = by
    I = [r for r in rows if r['cls'] == 'implication']
    res['implication_seen'] = dict(n=len(I), by_our_rule=round(100 * sum(r['linked'] for r in I) / len(I), 1),
                                   by_erst_dm=round(100 * sum(r['dm'] for r in I) / len(I), 1),
                                   by_either=round(100 * sum(r['linked'] or r['dm'] for r in I) / len(I), 1))
    rnd = random.Random(20261114)
    res['examples'] = {k: (v if len(v) <= 4 else rnd.sample(v, 4)) for k, v in examples.items()}
    res['example_pool'] = {k: len(v) for k, v in examples.items()}
    json.dump(res, open(out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({b: {k: v for k, v in by[b].items() if k != 'openers_on_connective_opened'} for b in by}, indent=0)[:3500])
    print(res['implication_seen'], res['example_pool'])


if __name__ == '__main__':
    main()
