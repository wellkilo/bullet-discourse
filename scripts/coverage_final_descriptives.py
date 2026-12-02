#!/usr/bin/env python3
"""Descriptive companions to the pre-registered round-2 score (scripts/score_coverage_experiment.py), from the same
adjudicated final file. None of these enters a verdict.
  joints          where the required relations sit relative to the joints (the paper's term for the boundaries between
                  list items and between prose sentences): per model and over the four models, the share of written
                  required relations that cross sentence joints in prose answers (span block or across), cross item
                  joints in list answers (span across), or stay inside one item (sentence or block); and, for the 12
                  Qwen items with four conditions, the share across blocks in P, L, F and R. Item-bootstrap intervals.
  factor_counts   factor items: mean N and E per condition, and the L - P differences with t intervals
  errors          substantive causal fact errors the third person counted, by condition (Qwen, 12 items) and model
  Q6_exact        mechanical bullets: share of P and I labels in A and B and B - A in points, without the rounding of
                  the scorer's display (it rounds the proportion to two decimals before multiplying by 100)
Usage (in analysis_pivot/):
  python3 -I scripts/coverage_final_descriptives.py FINAL.json MECH1.json MECH2.json OUT.json
  e.g. coverage_adjudication_app/saved/export/final.json coverage_app_user1/saved/annotator1_mech.json
       coverage_app/saved/annotator2_mech.json results/coverage_r2_final_descriptives.json"""
import collections, json, math, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import score_coverage_experiment as S                       # noqa: E402
from score_coverage_provisional import joints, factor_means   # noqa: E402


def main():
    fin_p, m1, m2, out = sys.argv[1:5]
    items = {i['code']: i for i in json.load(open(os.path.join(ROOT, 'coverage_experiment/items_v2.json'), encoding='utf-8'))['items']}
    fin = json.load(open(fin_p, encoding='utf-8'))['cards']
    chain = sorted(c for c, i in items.items() if i['use'] == 'formal' and i['kind'] == 'chain')
    orig12 = [c for c in chain if not items[c].get('pl_only')]
    res = dict(note='descriptive; not part of any pre-registered verdict', source=os.path.relpath(fin_p, ROOT))
    res['joints'] = joints(fin, items, chain, orig12)
    # Qwen's C14-L came back as two prose paragraphs (format non-compliant): the joint shares without it
    res['joints_without_qwen_C14L'] = {k: v for k, v in joints(fin, items, chain, orig12, exclude=('C14-L',)).items()
                                       if k in ('qwen', 'four_models')}
    W = lambda x: (x or {}).get('status') == 'written'
    SP = ('sentence', 'block', 'across')
    # where list answers keep the relations that cross no block: list item, or lead-in / other paragraph (layout labels)
    # and, for the relations that cross a block, whether both ends are list items (a block may also be the lead-in)
    # Eq. (1) of the paper counts as joints the boundaries between list items and between prose sentences, while the
    # joint-crossing indicator J (Eq. 7) counts every block crossing in a list answer. They part on relations that run
    # from a lead-in into an item (a block crossing that is no joint) and on multi-sentence relations inside a lead-in
    # or other prose paragraph of a list answer (a sentence joint that crosses no block): eq1 counts both.
    lay, lay_x, eq1 = collections.Counter(), collections.Counter(), collections.Counter()
    for c in chain:
        for m in ('', '@gemini38f', '@gpt54', '@sonnet55'):
            for r in items[c]['relations']:
                x = fin[c + '-L' + m]['chain'][r['rid']]
                if W(x) and x['span'] != 'across':
                    lay['list_item' if sorted(x.get('layout') or []) == ['list_item'] else 'other'] += 1
                elif W(x):
                    lay_x['between_list_items' if sorted(x.get('layout') or []) == ['list_item'] else 'other'] += 1
                if W(x):
                    item_only = sorted(x.get('layout') or []) == ['list_item']
                    eq1['n'] += 1
                    eq1['across_between_items'] += x['span'] == 'across' and item_only
                    eq1['across_other'] += x['span'] == 'across' and not item_only
                    eq1['block_in_prose_paragraph'] += x['span'] == 'block' and not item_only
    eq1['crossing_eq1_joints'] = eq1['across_between_items'] + eq1['block_in_prose_paragraph']
    res['L_within_block_layout'] = dict(lay)
    res['L_across_block_layout'] = dict(lay_x)
    res['L_eq1_joints'] = dict(eq1, note='four models; relations written in L that cross an Eq. (1) joint (between list '
                                         'items, or between sentences of a lead-in or other prose paragraph)')
    # Qwen: span of the same relation in P and in L, on the relations written in both (the Q2 base)
    tr = collections.Counter()
    for c in chain:
        for r in items[c]['relations']:
            x, y = fin[c + '-P']['chain'][r['rid']], fin[c + '-L']['chain'][r['rid']]
            if W(x) and W(y):
                tr[(x['span'], y['span'])] += 1
    res['span_transition_qwen'] = dict(n=sum(tr.values()), cells={'%s>%s' % (a, b): tr[(a, b)] for a in SP for b in SP},
                                       note='rows: span in P; columns: span in L; relations written in both')
    # the same pairing for every model and pooled; for the relations that cross sentences in P (span block or across),
    # where L puts them: one sentence, one block (block_list_item: of these, the block is a list item), or across blocks
    MODS = (('qwen', ''), ('gemini38f', '@gemini38f'), ('gpt54', '@gpt54'), ('sonnet55', '@sonnet55'))
    st4 = {}
    for name, sufs in [(n_, (s_,)) for n_, s_ in MODS] + [('four_models', tuple(s_ for _, s_ in MODS))]:
        t4, dest = collections.Counter(), collections.Counter()
        for c in chain:
            for s_ in sufs:
                for r in items[c]['relations']:
                    x, y = fin[c + '-P' + s_]['chain'][r['rid']], fin[c + '-L' + s_]['chain'][r['rid']]
                    if W(x) and W(y):
                        t4[(x['span'], y['span'])] += 1
                        if x['span'] != 'sentence':
                            dest[y['span']] += 1
                            dest['block_list_item'] += y['span'] == 'block' and sorted(y.get('layout') or []) == ['list_item']
        nx = sum(dest[k] for k in SP)
        st4[name] = dict(n=sum(t4.values()), cells={'%s>%s' % (a, b): t4[(a, b)] for a in SP for b in SP},
                         P_cross_sentence=nx, in_L={k: dest[k] for k in SP + ('block_list_item',)})
    assert st4['qwen']['cells'] == res['span_transition_qwen']['cells']
    # C14 admits two prespecified pathways (evaporation or convection), and each answer is scored on its own one. The
    # third person's route notes (adjudication file) show different pathways in P and L for Qwen (P evaporation,
    # L convection) and GPT-5.4 (P convection, L evaporation); Gemini and Sonnet used evaporation in both. For those two
    # models the C14 rids pair links by position in the chain, not the same link: the pairing without them
    C14_ROUTE_DIFFERS = ('qwen', 'gpt54')
    sens, q2s = collections.Counter(), {}
    for name, s_ in MODS:
        k = n_ = 0
        for c in chain:
            if c == 'C14' and name in C14_ROUTE_DIFFERS:
                continue
            for r in items[c]['relations']:
                x, y = fin[c + '-P' + s_]['chain'][r['rid']], fin[c + '-L' + s_]['chain'][r['rid']]
                if W(x) and W(y):
                    n_ += 1
                    k += x['span'] != 'sentence' and y['span'] == 'sentence' and sorted(y.get('layout') or []) == ['list_item']
                    if x['span'] != 'sentence':
                        sens[y['span']] += 1
        q2s[name] = dict(moved=k, both=n_)
    res['span_transition_c14_same_route'] = dict(
        excluded=['C14' + ('' if m == 'qwen' else '@' + m) for m in C14_ROUTE_DIFFERS],
        P_cross_sentence=sum(sens.values()), in_L={k: sens[k] for k in SP}, strict_Q2=q2s,
        note='as span_transition_by_model (four_models) and the strict Q2 count, leaving out the C14 answers whose P and '
             'L were scored on different pathways')
    res['span_transition_by_model'] = dict(st4, note='as span_transition_qwen, for every model and pooled; in_L: where L '
                                           'puts the relations that cross sentences in P (block_list_item counts the block '
                                           'ones whose block is a list item)')
    # the rewrite R against the natural list L on the same links (C01-C12, written in both): does each link cross items?
    pr, diffs, per_q = collections.Counter(), [], []
    for c in orig12:
        kr = kl = n = 0
        for r in items[c]['relations']:
            x, y = fin[c + '-R']['chain'][r['rid']], fin[c + '-L']['chain'][r['rid']]
            if W(x) and W(y):
                a, b = x['span'] == 'across', y['span'] == 'across'
                pr[(a, b)] += 1; n += 1; kr += a; kl += b
        if n:
            diffs.append(100.0 * (kr - kl) / n)
            per_q.append(dict(item=c, links=n, across_R=kr, across_L=kl))
    b10, b01 = pr[(True, False)], pr[(False, True)]
    nd = b10 + b01
    p_exact = min(1.0, 2 * sum(math.comb(nd, i) for i in range(min(b10, b01) + 1)) / 2 ** nd) if nd else None
    res['rewrite_vs_list_paired'] = dict(
        links=sum(pr.values()), across_R=pr[(True, True)] + b10, across_L=pr[(True, True)] + b01, both_across=pr[(True, True)],
        R_only=b10, L_only=b01, neither=pr[(False, False)], mcnemar_exact_p=p_exact, items=len(diffs),
        items_R_higher=sum(d > 0 for d in diffs), items_L_higher=sum(d < 0 for d in diffs),
        per_item_difference_t=S.t_interval(diffs), per_item=per_q,
        note='links written in both R and L on C01-C12 (Qwen); per item: share across items in R minus in L, in points; '
             'links share an answer within a question, so the per-item interval is the inference, the McNemar p link-level only')
    # the same paired set for every condition: links written in both R and L (all of them are written in P as well);
    # share of those, among the ones the condition states, that cross blocks; item bootstrap
    from score_coverage_provisional import cluster_share
    pset = {c: [r['rid'] for r in items[c]['relations']
                if W(fin[c + '-R']['chain'][r['rid']]) and W(fin[c + '-L']['chain'][r['rid']])] for c in orig12}
    assert all(W(fin[c + '-P']['chain'][rid]) for c in orig12 for rid in pset[c])
    res['qwen_original12_across_paired'] = {
        cond: cluster_share([(sum(fin['%s-%s' % (c, cond)]['chain'][rid]['span'] == 'across' for rid in pset[c]
                                  if W(fin['%s-%s' % (c, cond)]['chain'][rid])),
                              sum(W(fin['%s-%s' % (c, cond)]['chain'][rid]) for rid in pset[c])) for c in orig12])
        for cond in 'PLFR'}
    res['factor_counts'] = factor_means(fin, items)
    err = {cond: [fin.get('%s-%s' % (c, cond), {}).get('errors') for c in orig12] for cond in 'PLFR'}
    res['errors'] = dict(qwen_original12={cond: dict(total=sum(e or 0 for e in v), answers_with_errors=sum((e or 0) > 0 for e in v),
                                                     counted=sum(e is not None for e in v)) for cond, v in err.items()},
                         extension={m: sum((fin[a].get('errors') or 0) for a in fin if a.endswith('@' + m))
                                    for m in ('gemini38f', 'gpt54', 'sonnet55')},
                         note='errors are counted only on answers both annotators labelled (adjudication cards)')
    by = collections.defaultdict(dict)
    for p in (m1, m2):
        for pid, v in json.load(open(p, encoding='utf-8'))['labels'].items():
            by[pid][v['version']] = v['label']
    pairs = [(v['A'], v['B']) for v in by.values() if 'A' in v and 'B' in v]
    q6 = dict(pairs=len(pairs), same_label=sum(a == b for a, b in pairs))
    for lab in ('P', 'I'):
        d = [int(b == lab) - int(a == lab) for a, b in pairs]
        rnd = random.Random(S.SEED); reps = sorted(100 * st.mean([d[rnd.randrange(len(d))] for _ in d]) for _ in range(S.NBOOT))
        q6[lab] = dict(A=[sum(a == lab for a, _ in pairs), len(pairs)], B=[sum(b == lab for _, b in pairs), len(pairs)],
                       B_minus_A_points=[round(100 * st.mean(d), 1), round(S.pct(reps, .025), 1), round(S.pct(reps, .975), 1)])
    res['Q6_exact'] = q6
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    j = res['joints']['four_models']
    print('four models: P crossing sentence joints %s%%, L crossing item joints %s%%, L inside one block %s%%; written to %s'
          % (j['P_crossing_sentence_joints']['share'], j['L_crossing_item_joints']['share'], j['L_inside_one_block']['share'], out))


if __name__ == '__main__':
    main()
