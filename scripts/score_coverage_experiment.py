#!/usr/bin/env python3
"""Score the round-2 controlled format experiment (rules: coverage_experiment/第二轮实验_v2.2_题单与预注册增补.md and
方案_预注册草案_2026-11-23.md). Written and tested on synthetic data before any answer exists.

Inputs
  items      coverage_experiment/items_v2.json (from coverage_items.py)
  manifest   answer manifest from coverage_prompts.py manifest (answer ids, words, format compliance)
  ann1, ann2 independent annotations, one JSON per annotator (structure only; no fact judgments):
     {"annotator": "a1", "cards": {ANSWER_ID: {
         "seconds": 300,
         "chain": {RID: {"status": "written|not|uncertain", "span": "sentence|block|across",  # chain items
                         "layout": ["list_item|prose|lead_in|conclusion|heading", ...], "evidence": "...", "alt_route": ""}},
         "factors": [{"fid": "f1", "name": "...", "evidence": "...", "level": 0}],             # factor items
         "extra": {XID: "yes|no"}}}}          # item-level records (v2.1), descriptive only, never in coverage
  final      adjudicated labels plus the third person's fact judgments against the listed sources:
     {"cards": {ANSWER_ID: {"B": [{"eid": "...", "fact": "ok|wrong|uncertain"}],
                            "chain": {RID: {"status": ..., "span": ..., "layout": [...]}},
                            "factors": [{"fid": "...", "level": 0, "fact": "supported|wrong|insufficient"}],
                            "errors": 0,              # F answers: factually wrong causal claims (third person)
                            "added_vs_source": 0}},   # R answers: causal claims absent from the source P answer
      "alignment": {ANSWER_ID: {"B": [["a1 eid", "a2 eid"], ...], "factors": [["a1 fid", "a2 fid"], ...]}}}
  mech1, mech2  mechanical-bullets labels: {"annotator": "a1", "labels": {PAIR_ID: {"version": "A|B", "label": "P"}}}
                (optional; A = original paragraph, B = the same sentences as bulleted items)
Extension models (2026-11-25): answer ids ending in @TAG (e.g. C01-P@gpt54) are the three added models, formal chain items,
P and L only, chain checklist only. Q7 pools the chain-coverage difference over the four models (Qwen and the three):
per item, the mean over models of L - P; then a t interval and a bootstrap over items (the 24 items are the units, the
four models are fixed). Q7 is the primary non-inferiority test; Q1 (Qwen alone) and the per-model results are secondary.
Leave-one-item-out (added 2026-11-25, before annotation): Q1 and Q7 also report the t interval with each item dropped in
turn and which items, if any, change the verdict at -10 on their own.
Output: one JSON summary. Formal items only in the main analyses; calibration items are reported apart.
Usage (in analysis_pivot/):
  python3 -I scripts/score_coverage_experiment.py items manifest ann1 ann2 final out.json [--mech mech1 mech2]"""
import collections, json, math, random, statistics as st, sys

SEED, NBOOT, MARGIN, SENS = 20261124, 10000, -10.0, (-5.0, -15.0)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
        12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
        22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


# ------------------------------------------------------------------ statistics
def t_interval(xs):
    n = len(xs)
    if n < 2:
        return [round(xs[0], 2) if xs else None, None, None]
    m, s = st.mean(xs), st.stdev(xs); h = T975.get(n - 1, 1.96) * s / math.sqrt(n)
    return [round(m, 2), round(m - h, 2), round(m + h, 2)]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(q * (len(xs) - 1) + (0.999 if q > 0.5 else 0))))]


def boot_mean(xs, seed=SEED, n=NBOOT):
    if not xs:
        return [None, None, None]
    rnd = random.Random(seed); reps = [st.mean([xs[rnd.randrange(len(xs))] for _ in xs]) for _ in range(n)]
    return [round(st.mean(xs), 2), round(pct(reps, 0.025), 2), round(pct(reps, 0.975), 2)]


def boot_contrast(a, b, seed=SEED, n=NBOOT):
    """mean(a) - mean(b), resampling questions within each group."""
    if not a or not b:
        return [None, None, None]
    rnd = random.Random(seed); reps = []
    for _ in range(n):
        reps.append(st.mean([a[rnd.randrange(len(a))] for _ in a]) - st.mean([b[rnd.randrange(len(b))] for _ in b]))
    return [round(st.mean(a) - st.mean(b), 2), round(pct(reps, 0.025), 2), round(pct(reps, 0.975), 2)]


def wilson(k, n, z=1.96):
    if not n:
        return [None, None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * p, 1), round(100 * (c - h), 1), round(100 * (c + h), 1)]


def kappa_binary(pairs):
    n = len(pairs)
    if not n:
        return dict(n=0)
    n11 = sum(a and b for a, b in pairs); n00 = sum((not a) and (not b) for a, b in pairs); n10 = sum(a and not b for a, b in pairs)
    n01 = n - n11 - n00 - n10; po = (n11 + n00) / n
    pa, pb = (n11 + n10) / n, (n11 + n01) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    k = (po - pe) / (1 - pe) if pe < 1 else None
    pos = 2 * n11 / (2 * n11 + n10 + n01) if (2 * n11 + n10 + n01) else None
    neg = 2 * n00 / (2 * n00 + n10 + n01) if (2 * n00 + n10 + n01) else None
    return dict(n=n, kappa=None if k is None else round(k, 3), agree=round(100 * po, 1),
                positive_agreement=None if pos is None else round(pos, 3), negative_agreement=None if neg is None else round(neg, 3),
                review=(k is not None and k < 0.40))


def kappa_weighted(pairs, cats=(0, 1, 2)):
    """Linear-weighted kappa for ordinal levels."""
    n = len(pairs)
    if not n:
        return None
    K = len(cats); idx = {c: i for i, c in enumerate(cats)}
    w = [[1 - abs(i - j) / (K - 1) for j in range(K)] for i in range(K)]
    obs = [[0] * K for _ in range(K)]
    for a, b in pairs:
        obs[idx[a]][idx[b]] += 1
    ra = [sum(obs[i]) / n for i in range(K)]; rb = [sum(obs[i][j] for i in range(K)) / n for j in range(K)]
    po = sum(w[i][j] * obs[i][j] / n for i in range(K) for j in range(K))
    pe = sum(w[i][j] * ra[i] * rb[j] for i in range(K) for j in range(K))
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def leave_one_out(rows, margin=MARGIN):
    """rows {item: delta}. Drop each item in turn and recompute the t interval; reports whether any single item decides
    the verdict at the margin (sensitivity added 2026-11-25, before annotation, in case one item's checklist is wrong)."""
    full = t_interval(list(rows.values()))
    vd = lambda ti: ('loss smaller than margin' if ti[1] is not None and ti[1] > margin else
                     'clear loss' if ti[2] is not None and ti[2] < margin else 'inconclusive')
    per = {c: t_interval([v for k, v in rows.items() if k != c]) for c in rows}
    flips = sorted(c for c, ti in per.items() if vd(ti) != vd(full))
    worst = min(per, key=lambda c: per[c][1] if per[c][1] is not None else math.inf) if per else None
    return dict(full_verdict=vd(full), verdict_changes_when_dropping=flips,
                lowest_lower_bound=dict(item=worst, delta_t=per.get(worst)) if worst else None, per_item_dropped=per)


# ------------------------------------------------------------------ per-answer measures
def coverage(card, rels, uncertain_as_written=False):
    ok = lambda s: s == 'written' or (uncertain_as_written and s == 'uncertain')
    stat = {r['rid']: (card.get('chain', {}).get(r['rid']) or {}).get('status', 'not') for r in rels}
    mids = [r for r in rels if r['role'] == 'middle']
    return dict(cov=100 * sum(ok(stat[r['rid']]) for r in rels) / len(rels),
                mid=100 * sum(ok(stat[r['rid']]) for r in mids) / len(mids) if mids else None)


def factor_counts(card):
    fs = card.get('factors', [])
    N = len(fs); E = sum(f['level'] == 2 for f in fs); V = sum(f['level'] == 2 and f.get('fact') == 'supported' for f in fs)
    return dict(N=N, E=E, V=V, wrong=sum(f.get('fact') == 'wrong' for f in fs),
                insufficient=sum(f.get('fact') == 'insufficient' for f in fs), EN=(100 * E / N if N else None),
                VN=(100 * V / N if N else None))


# ------------------------------------------------------------------ main
def main():
    argv = sys.argv[1:]; mech = None
    if '--mech' in argv:
        i = argv.index('--mech'); mech = argv[i + 1:i + 3]; del argv[i:i + 3]
    items_p, man_p, a1_p, a2_p, fin_p, out = argv[:6]
    items = {i['code']: i for i in json.load(open(items_p, encoding='utf-8'))['items']}
    man = {r['answer_id']: r for r in json.load(open(man_p, encoding='utf-8'))['answers']}
    A1, A2 = [json.load(open(p, encoding='utf-8'))['cards'] for p in (a1_p, a2_p)]
    F = json.load(open(fin_p, encoding='utf-8')); FC = F['cards']; AL = F.get('alignment', {})
    res = dict(note='Round-2 controlled format experiment; formal items in the main analyses.', margin=MARGIN)
    card = lambda code, c: FC.get('%s-%s' % (code, c))
    formal = [c for c, i in items.items() if i['use'] == 'formal']
    chain = [c for c in formal if items[c]['kind'] == 'chain']; factor = [c for c in formal if items[c]['kind'] == 'factor']

    # ---- Q1 chain coverage, L - P per question; intermediate links apart
    for tag, unc in (('main', False), ('uncertain_as_written', True)):
        d, dm, rows = [], [], {}
        for c in chain:
            p, l = card(c, 'P'), card(c, 'L')
            if p is None or l is None:
                continue
            cp, cl = coverage(p, items[c]['relations'], unc), coverage(l, items[c]['relations'], unc)
            d.append(cl['cov'] - cp['cov']); dm.append(cl['mid'] - cp['mid'])
            rows[c] = dict(P=round(cp['cov'], 1), L=round(cl['cov'], 1), delta=round(cl['cov'] - cp['cov'], 1),
                           mid_P=round(cp['mid'], 1), mid_L=round(cl['mid'], 1), subtype=items[c]['subtype'])
        ti = t_interval(d)
        verdict = {}
        for m in (MARGIN,) + SENS:
            verdict[str(m)] = ('loss smaller than margin' if ti[1] is not None and ti[1] > m else
                               'clear loss' if ti[2] is not None and ti[2] < m else 'inconclusive')
        res.setdefault('Q1_chain_coverage', {})[tag] = dict(
            questions=len(d), delta_t=ti, delta_boot=boot_mean(d), verdict=verdict, delta_middle_t=t_interval(dm),
            delta_middle_boot=boot_mean(dm), per_question=rows,
            by_subtype={s: t_interval([r['delta'] for r in rows.values() if r['subtype'] == s]) for s in ('mechanism', 'procedure')},
            without_C12=t_interval([r['delta'] for k, r in rows.items() if k != 'C12']),
            leave_one_item_out=leave_one_out({k: r['delta'] for k, r in rows.items()}),
            without_C09_C12=t_interval([r['delta'] for k, r in rows.items() if k not in ('C09', 'C12')]))

    # ---- Q2 relocation: the same relation written in both P and L
    both = moved = 0; per_q = collections.defaultdict(lambda: [0, 0]); spans = collections.defaultdict(collections.Counter)
    for c in chain:
        p, l = card(c, 'P'), card(c, 'L')
        if p is None or l is None:
            continue
        for r in items[c]['relations']:
            sp, sl = p['chain'].get(r['rid'], {}), l['chain'].get(r['rid'], {})
            for cond, s in (('P', sp), ('L', sl)):
                if s.get('status') == 'written':
                    spans[cond][s.get('span')] += 1
            if sp.get('status') == 'written' and sl.get('status') == 'written':
                both += 1; per_q[c][0] += 1
                if sp.get('span') in ('block', 'across') and sl.get('span') == 'sentence' and 'list_item' in (sl.get('layout') or []):
                    moved += 1; per_q[c][1] += 1
    qs = list(per_q.values()); rnd = random.Random(SEED); reps = []
    for _ in range(NBOOT if qs else 0):
        s = [qs[rnd.randrange(len(qs))] for _ in qs]; n = sum(x[0] for x in s)
        reps.append(100 * sum(x[1] for x in s) / n if n else 0)
    res['Q2_relocation'] = dict(written_in_both=both, moved_into_one_item=moved, share_wilson=wilson(moved, both),
                                share_boot=[None, round(pct(reps, .025), 1), round(pct(reps, .975), 1)] if reps else None,
                                span_distribution={k: dict(v) for k, v in spans.items()})

    # ---- factor items: N, E, V per answer; E/N paired L - P
    frows, dEN, dEN0 = {}, [], []
    for c in factor:
        p, l = card(c, 'P'), card(c, 'L')
        if p is None or l is None:
            continue
        fp, fl = factor_counts(p), factor_counts(l)
        frows[c] = dict(P=fp, L=fl)
        if fp['EN'] is not None and fl['EN'] is not None:
            dEN.append(fl['EN'] - fp['EN'])
        dEN0.append((fl['EN'] or 0) - (fp['EN'] or 0))
    res['factor_elaboration'] = dict(pairs_defined=len(dEN), delta_EN_t=t_interval(dEN), delta_EN_boot=boot_mean(dEN),
                                     zero_factor_answers={k: sum(frows[c][k]['N'] == 0 for c in frows) for k in ('P', 'L')},
                                     delta_EN_zero_as_0_t=t_interval(dEN0), per_question=frows)

    # ---- Q3 (exploratory since 2026-11-25, when the open first pass was dropped): causal connectives counted
    # automatically in the answer text (ling_profile.CAUSAL_IN, the paper's lexicon), per 100 words; L - P per item,
    # factor items minus chain items. A descriptive stand-in for the human edge count B; no model labels involved.
    dC = {'chain': [], 'factor': []}; rows = {}
    for c in formal:
        mp, ml = man.get(c + '-P'), man.get(c + '-L')
        if not mp or not ml or mp.get('causal') is None or ml.get('causal') is None:
            continue
        cp, cl = 100 * mp['causal'] / mp['words'], 100 * ml['causal'] / ml['words']
        dC[items[c]['kind']].append(cl - cp)
        rows[c] = dict(causal_P=mp['causal'], causal_L=ml['causal'], words_P=mp['words'], words_L=ml['words'],
                       delta_per_100w=round(cl - cp, 2))
    res['Q3_connectives'] = dict(note='exploratory; automatic causal-connective counts per 100 words',
                                 mean_delta={k: boot_mean(v) for k, v in dC.items()},
                                 factor_minus_chain=boot_contrast(dC['factor'], dC['chain']), per_question=rows)

    # ---- Q4 fix (F vs L) and Q5 rewrite (R vs P, R vs L), formal chain items
    q4, q5 = {}, {}
    for c in chain:
        rels = items[c]['relations']; P, L, Fx, R = (card(c, x) for x in 'PLFR')
        if L is not None and Fx is not None:
            cl, cf = coverage(L, rels), coverage(Fx, rels)
            q4[c] = dict(delta=cf['cov'] - cl['cov'], delta_mid=cf['mid'] - cl['mid'], errors_F=Fx.get('errors'),
                         words_F=man.get(c + '-F', {}).get('words'), complies_F=man.get(c + '-F', {}).get('complies'))
        if P is not None and R is not None:
            wP = [r['rid'] for r in rels if P['chain'].get(r['rid'], {}).get('status') == 'written']
            kept = sum(R['chain'].get(x, {}).get('status') == 'written' for x in wP)
            q5[c] = dict(written_P=len(wP), kept_in_R=kept, added_vs_source=R.get('added_vs_source'),
                         delta_R_minus_P=coverage(R, rels)['cov'] - coverage(P, rels)['cov'],
                         delta_R_minus_L=(coverage(R, rels)['cov'] - coverage(L, rels)['cov']) if L is not None else None)
    res['Q4_fix'] = dict(delta_t=t_interval([v['delta'] for v in q4.values()]),
                         delta_mid_t=t_interval([v['delta_mid'] for v in q4.values()]),
                         errors_F=sum(v['errors_F'] or 0 for v in q4.values()),
                         complying=sum(bool(v['complies_F']) for v in q4.values()), per_question=q4)
    kept = sum(v['kept_in_R'] for v in q5.values()); wp = sum(v['written_P'] for v in q5.values())
    res['Q5_rewrite'] = dict(kept_share=wilson(kept, wp), added_vs_source=sum(v['added_vs_source'] or 0 for v in q5.values()),
                             delta_R_minus_P_t=t_interval([v['delta_R_minus_P'] for v in q5.values()]),
                             delta_R_minus_L_t=t_interval([v['delta_R_minus_L'] for v in q5.values() if v['delta_R_minus_L'] is not None]),
                             per_question=q5)

    # ---- agreement on independent labels (formal answers, before adjudication)
    pres = collections.defaultdict(list); fa = fb = fm = 0; ba = bb = bm = 0; zero_b = zero_f = 0; levels = []
    for aid in sorted(set(A1) & set(A2)):
        if '@' in aid:
            continue                                    # extension cards: agreement reported in Q7
        code = aid.rsplit('-', 1)[0]; it = items.get(code)
        if it is None or it['use'] != 'formal':
            continue
        c1, c2 = A1[aid], A2[aid]
        if it['kind'] == 'chain':
            for r in it['relations']:
                s1 = c1.get('chain', {}).get(r['rid'], {}).get('status') == 'written'
                s2 = c2.get('chain', {}).get(r['rid'], {}).get('status') == 'written'
                pres['all'].append((s1, s2)); pres[r['role'] == 'middle' and 'middle' or 'start_end'].append((s1, s2))
        al = AL.get(aid, {})
        if it['kind'] == 'factor':
            a, b = len(c1.get('factors', [])), len(c2.get('factors', [])); fa += a; fb += b; fm += len(al.get('factors', []))
            zero_f += (a == 0 and b == 0)
            lv1 = {f['fid']: f['level'] for f in c1.get('factors', [])}; lv2 = {f['fid']: f['level'] for f in c2.get('factors', [])}
            levels += [(lv1[x], lv2[y]) for x, y in al.get('factors', []) if x in lv1 and y in lv2]
    tab = collections.Counter(levels)
    res['agreement'] = dict(
        chain_presence={k: kappa_binary(v) for k, v in pres.items()},
        factor_alignment=dict(a=fa, b=fb, matched=fm, dice=round(2 * fm / (fa + fb), 3) if fa + fb else None, both_zero=zero_f),
        factor_levels=dict(matched=len(levels), table={'%d-%d' % k: v for k, v in sorted(tab.items())},
                           weighted_kappa=kappa_weighted(levels), level2=kappa_binary([(a == 2, b == 2) for a, b in levels])),
        annotation_minutes={k: round(sum((A.get(x) or {}).get('seconds') or 0 for x in A) / 60, 1) for k, A in (('a1', A1), ('a2', A2))})

    # ---- calibration items (reported apart; not in the main analyses)
    res['calibration'] = {c: {cond: (coverage(card(c, cond), i['relations']) if i['kind'] == 'chain' else factor_counts(card(c, cond)))
                              for cond in 'PL' if card(c, cond) is not None}
                          for c, i in items.items() if i['use'] == 'calibration'}

    # ---- item-level yes/no records (v2.1): adjudicated labels by condition, descriptive only
    ex_rows, ex_pairs = {}, []
    for c, it in items.items():
        for x in it.get('extra') or []:
            ex_rows.setdefault(c, {})[x['xid']] = {cond: (card(c, cond).get('extra') or {}).get(x['xid'])
                                                   for cond in 'PLFR' if card(c, cond) is not None}
    for aid in sorted(set(A1) & set(A2)):
        it = None if '@' in aid else items.get(aid.rsplit('-', 1)[0])
        for x in (it.get('extra') or []) if it and it['use'] == 'formal' else []:
            v1, v2 = (A1[aid].get('extra') or {}).get(x['xid']), (A2[aid].get('extra') or {}).get(x['xid'])
            if v1 in ('yes', 'no') and v2 in ('yes', 'no'):
                ex_pairs.append((v1 == 'yes', v2 == 'yes'))
    fx = [v for c, q in ex_rows.items() if items[c]['use'] == 'formal' for v in q.values()]
    res['extra_records'] = dict(note='descriptive only; not in coverage or any verdict',
                                yes_of_n_formal={cond: [sum(v.get(cond) == 'yes' for v in fx), sum(v.get(cond) in ('yes', 'no') for v in fx)]
                                                 for cond in 'PLFR'},
                                agreement=kappa_binary(ex_pairs), per_item=ex_rows)

    # ---- Q7 four models pooled (primary): chain coverage L - P per item, averaged over models
    tags = sorted({aid.split('@', 1)[1] for aid in FC if '@' in aid})
    if tags:
        models = ['qwen'] + tags
        cm = lambda code, c, m: FC.get('%s-%s' % (code, c) + ('' if m == 'qwen' else '@' + m))
        per, per_mid, reloc = {m: {} for m in models}, {m: {} for m in models}, {}
        for m in models:
            both_m = moved_m = 0
            for c in chain:
                p, l = cm(c, 'P', m), cm(c, 'L', m)
                if p is None or l is None:
                    continue
                rels = items[c]['relations']; cp, cl = coverage(p, rels), coverage(l, rels)
                per[m][c] = cl['cov'] - cp['cov']; per_mid[m][c] = cl['mid'] - cp['mid']
                for r in rels:
                    sp, sl = p.get('chain', {}).get(r['rid'], {}), l.get('chain', {}).get(r['rid'], {})
                    if sp.get('status') == 'written' and sl.get('status') == 'written':
                        both_m += 1
                        moved_m += (sp.get('span') in ('block', 'across') and sl.get('span') == 'sentence'
                                    and 'list_item' in (sl.get('layout') or []))
            reloc[m] = dict(written_in_both=both_m, moved_into_one_item=moved_m, share_wilson=wilson(moved_m, both_m))
        common = [c for c in chain if all(c in per[m] for m in models)]
        pooled = [st.mean(per[m][c] for m in models) for c in common]
        pooled_mid = [st.mean(per_mid[m][c] for m in models) for c in common]
        ti = t_interval(pooled)
        verdict = {str(mg): ('loss smaller than margin' if ti[1] is not None and ti[1] > mg else
                             'clear loss' if ti[2] is not None and ti[2] < mg else 'inconclusive') for mg in (MARGIN,) + SENS}
        ext_pairs = []
        for aid in sorted(set(A1) & set(A2)):
            if '@' not in aid:
                continue
            it = items.get(aid.split('@')[0].rsplit('-', 1)[0])
            for r in (it or {}).get('relations', []):
                ext_pairs.append((A1[aid].get('chain', {}).get(r['rid'], {}).get('status') == 'written',
                                  A2[aid].get('chain', {}).get(r['rid'], {}).get('status') == 'written'))
        res['Q7_four_models'] = dict(
            models=models, items=len(common), pooled_delta_t=ti, pooled_delta_boot=boot_mean(pooled), verdict=verdict,
            pooled_delta_middle_t=t_interval(pooled_mid),
            per_model={m: dict(delta_t=t_interval(list(per[m].values())), delta_middle_t=t_interval(list(per_mid[m].values())),
                               items=len(per[m]), relocation=reloc[m]) for m in models},
            per_item={c: {m: round(per[m][c], 1) for m in models} for c in common},
            leave_one_item_out=leave_one_out(dict(zip(common, pooled))),
            extension_agreement=kappa_binary(ext_pairs))

    # ---- mechanical bullets: the same sentence pairs as paragraph (A) or bulleted (B), crossed over annotators
    if mech:
        M = [json.load(open(p, encoding='utf-8')) for p in mech]; by = collections.defaultdict(dict)
        for m in M:
            for pid, v in m['labels'].items():
                by[pid][v['version']] = (m['annotator'], v['label'])
        pairs = [(v['A'][1], v['B'][1]) for v in by.values() if 'A' in v and 'B' in v]
        out_m = dict(pairs=len(pairs))
        for lab in ('P', 'I'):
            diffs = [int(b == lab) - int(a == lab) for a, b in pairs]
            out_m[lab] = dict(share_A=wilson(sum(a == lab for a, _ in pairs), len(pairs)), share_B=wilson(sum(b == lab for _, b in pairs), len(pairs)),
                              B_minus_A_points=[round(100 * x, 1) if x is not None else None for x in boot_mean(diffs)])
        out_m['by_annotator_version'] = {'%s-%s' % (ann, ver): collections.Counter(lab for v in by.values() for vv, (a2, lab) in v.items()
                                                                                    if a2 == ann and vv == ver)
                                          for ann in {m['annotator'] for m in M} for ver in 'AB'}
        res['Q6_mechanical'] = out_m
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=dict)
    q1 = res['Q1_chain_coverage']['main']
    print('Q1 chain coverage L-P: t %s, verdict at -10: %s; middle %s' % (q1['delta_t'], q1['verdict'][str(MARGIN)], q1['delta_middle_t']))
    print('Q2 moved into one item: %d of %d' % (moved, both))
    print('factor E/N L-P: %s (pairs %d)' % (res['factor_elaboration']['delta_EN_t'], len(dEN)))
    print('Q3 (exploratory) connectives per 100w, factor minus chain: %s' % res['Q3_connectives']['factor_minus_chain'])
    print('Q4 F-L: %s; Q5 kept in R: %s' % (res['Q4_fix']['delta_t'], res['Q5_rewrite']['kept_share']))
    print('agreement chain presence: %s' % res['agreement']['chain_presence'].get('all'))
    if 'Q7_four_models' in res:
        q7 = res['Q7_four_models']
        print('Q7 four models pooled L-P: t %s, verdict at -10: %s; per model %s' % (
            q7['pooled_delta_t'], q7['verdict'][str(MARGIN)], {m: v['delta_t'][0] for m, v in q7['per_model'].items()}))
        print('Q7 leave one item out: verdict changes when dropping %s' % q7['leave_one_item_out']['verdict_changes_when_dropping'])


if __name__ == '__main__':
    main()
