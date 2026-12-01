#!/usr/bin/env python3
"""Score the list-item relation annotation (model_boundary_annotation/): agreement between the two annotators,
consensus labels (agreed labels, plus an adjudication file for the disagreements if given), and the distribution of
relations at item boundaries for model answers (why, how-mech, explain, and each period when the sample is
stratified by period, with the change from the first to the last period) beside the GUM anchors, whose consensus
labels are also compared with the eRST relation at the same boundary.
Since 2026-11-17 the sample may also hold 2026 API answers (period 2026, split into GPT-6 and other models) and
boundaries between two sentences of a prose paragraph in model answers (unit "sentence"); the item groups count list
boundaries only, the sentence groups are reported apart (all, and those whose second sentence opens without a linking
connective), and the share of I at item boundaries is compared with that at sentence boundaries, pooled and per period.
Classes: I implication-bearing; S, E, X other dependent relations; P independent; N, U no or unclear relation.
With --weights (sample_weights.py), a section "weighted" adds the comparisons fixed in model_boundary_annotation/
README (主比较规则, 2026-11-18, before any label): answer-level estimates (each answer's share of qualifying boundaries,
averaged over answers), strata combined by their population answers, the four periods with equal weight; intervals
from a stratified bootstrap (GUM side: Jeffreys posterior draws). Primary comparisons: P1 = model list I - GUM anchor I,
P2 = model list I - model sentence I; the agreement gate (kappa >= 0.40 on model list boundaries) and the fixed reading
of the outcomes; then secondary estimates and the sensitivity analyses (boundary-level, unweighted, U counted as I,
agreed cases only, each annotator alone).
Usage: python3 -I score_boundary_annotation.py key.json annotator1.csv annotator2.csv out.json [adjudication.csv]
                                               [--weights sample_weights.json] [--boot 2000]
adjudication.csv columns: case, label, reason (only for cases where the two annotators disagree)."""
import collections, csv, json, math, random, sys

LABELS = ['I', 'S', 'E', 'X', 'P', 'N', 'U']


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * p, 1), round(max(0.0, 100 * (c - h)), 1), round(min(100.0, 100 * (c + h)), 1)]


def diff_ci(k1, n1, k0, n0, z=1.96):
    """Difference of two proportions in points, Newcombe's hybrid score interval from the Wilson intervals."""
    if not n0 or not n1:
        return None
    w1, w0 = wilson(k1, n1), wilson(k0, n0)
    p1, p0 = k1 / n1, k0 / n0; l1, u1, l0, u0 = w1[1] / 100, w1[2] / 100, w0[1] / 100, w0[2] / 100
    d = p1 - p0
    lo = d - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2); hi = d + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    return [round(100 * d, 1), round(100 * lo, 1), round(100 * hi, 1)]


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca = collections.Counter(a for a, _ in pairs); cb = collections.Counter(b for _, b in pairs)
    pe = sum(ca[l] * cb[l] for l in LABELS) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def read(path):
    out = {}
    for r in csv.DictReader(open(path, encoding='utf-8-sig')):
        lab = (r.get('label') or '').strip().upper()
        if r.get('case', '').strip().isdigit() and lab:
            out[int(r['case'])] = (lab, (r.get('direction') or '').strip().upper())
    return out


def dist(labels):
    n = len(labels); c = collections.Counter(labels)
    return dict(n=n, **{l: wilson(c[l], n) for l in LABELS},
                dependent_other=wilson(sum(c[l] for l in 'SEX'), n), no_or_unclear=wilson(c['N'] + c['U'], n))


# ---- weighted estimates and the comparisons fixed before labelling (model_boundary_annotation/README, 主比较规则) ----
GATE_KAPPA, MIN_P1, P2_MARGIN, BOOT_SEED, PERIODS = 0.40, 5.0, 10.0, 20261118, ('2023', '2024', '2025', '2026')
TOTAL = {'answer': 'answers', 'boundary': 'boundaries'}


def wrows(key, W, labels, est):
    """One row per labelled case: kind (item, sentence, gum), stratum, period, weight under the estimand, label."""
    out = []
    for c, lab in labels.items():
        k = key[c]; wc = W['cases'][str(c)]
        kind = 'gum' if k['source'] == 'human' else ('sentence' if k.get('unit') == 'sentence' else 'item')
        w = 1 if kind == 'gum' or est == 'none' else wc['w_answer' if est == 'answer' else 'w_boundary']
        out.append(dict(case=c, kind=kind, stratum=wc['stratum'], period=k.get('period'), qtype=k.get('qtype'),
                        group=k.get('group26'), linked=bool(k.get('b_linked')), doc=k.get('doc'), w=w, lab=lab))
    return out


def wshare(rows, W, est, pred):
    """Share of rows whose label satisfies pred: per period (strata combined by their population totals; with
    est='none' a plain share) and pooled over the periods present with equal weight. Returns (pooled, {period: p})."""
    if not rows:
        return None, {}
    if est == 'none':
        per = collections.defaultdict(list)
        for r in rows:
            per[r['period']].append(pred(r['lab']))
        return sum(pred(r['lab']) for r in rows) / len(rows), {p: sum(v) / len(v) for p, v in per.items()}
    by_s = collections.defaultdict(list)
    for r in rows:
        by_s[r['stratum']].append(r)
    num, den = collections.Counter(), collections.Counter()
    for s, rs in by_s.items():
        sw = sum(r['w'] for r in rs)
        if sw:
            T = W['strata'][s][TOTAL[est]]
            num[rs[0]['period']] += T * sum(r['w'] for r in rs if pred(r['lab'])) / sw
            den[rs[0]['period']] += T
    per = {p: num[p] / den[p] for p in den}
    return sum(per.values()) / len(per), per


def wstats(rows, W, est, isI):
    """Every quantity the weighted section reports, as fractions (None where a group is empty)."""
    isP = lambda l: l == 'P'
    item = [r for r in rows if r['kind'] == 'item']; sent = [r for r in rows if r['kind'] == 'sentence']
    gum = [r for r in rows if r['kind'] == 'gum']
    s = {}
    s['list_I'], li = wshare(item, W, est, isI); s['list_P'], lp_ = wshare(item, W, est, isP)
    s['sent_I'], si = wshare(sent, W, est, isI)
    s['sent_unmarked_I'], _ = wshare([r for r in sent if not r['linked']], W, est, isI)
    s['gum_I'] = sum(isI(r['lab']) for r in gum) / len(gum) if gum else None
    s['gum_P'] = sum(isP(r['lab']) for r in gum) / len(gum) if gum else None
    d = lambda x, y: None if x is None or y is None else x - y
    s['P1'] = d(s['list_I'], s['gum_I']); s['P2'] = d(s['list_I'], s['sent_I'])
    s['P2_unmarked'] = d(s['list_I'], s['sent_unmarked_I'])
    for p in PERIODS:
        s['list_I_' + p], s['list_P_' + p], s['sent_I_' + p] = li.get(p), lp_.get(p), si.get(p)
        s['list_minus_sent_I_' + p] = d(li.get(p), si.get(p))
        if p != PERIODS[0]:
            s['change_I_2023_to_' + p] = d(li.get(p), li.get(PERIODS[0]))
            s['change_P_2023_to_' + p] = d(lp_.get(p), lp_.get(PERIODS[0]))
    for q in ('why', 'how-mech', 'explain'):
        s['list_I_' + q], _ = wshare([r for r in item if r['qtype'] == q], W, est, isI)
    for g in ('gpt6', 'other'):
        _, pg = wshare([r for r in item if r['group'] == g], W, est, isI); s['list_I_2026_' + g] = pg.get('2026')
    s['gpt6_minus_other_2026'] = d(s['list_I_2026_gpt6'], s['list_I_2026_other'])
    return s


def wboot(rows, W, est, isI, R, names=None):
    """Point estimates and stratified-bootstrap 95% intervals, in percentage points [estimate, low, high]."""
    point = wstats(rows, W, est, isI)
    names = names or list(point)
    by_s = collections.defaultdict(list)
    for r in rows:
        if r['kind'] != 'gum':
            by_s[r['stratum']].append(r)
    # The GUM side is drawn from its Jeffreys posterior, Beta(k + 1/2, n - k + 1/2), not resampled: with no anchor
    # labelled I (the likely case) a resample is always 0 and would hide all uncertainty on the human side.
    gum = [r for r in rows if r['kind'] == 'gum']; n_g = len(gum)
    k_I, k_P = sum(isI(r['lab']) for r in gum), sum(r['lab'] == 'P' for r in gum)
    rnd = random.Random(BOOT_SEED); reps = collections.defaultdict(list)
    for _ in range(R):
        rr = [rs[rnd.randrange(len(rs))] for rs in by_s.values() for _ in rs]
        st = wstats(rr, W, est, isI)
        if n_g:
            st['gum_I'] = rnd.betavariate(k_I + 0.5, n_g - k_I + 0.5); st['gum_P'] = rnd.betavariate(k_P + 0.5, n_g - k_P + 0.5)
            st['P1'] = None if st['list_I'] is None else st['list_I'] - st['gum_I']
        for n in names:
            if st.get(n) is not None:
                reps[n].append(st[n])
    out = {}
    for n in names:
        if point.get(n) is None:
            out[n] = None; continue
        v = sorted(reps[n]); lo, hi = v[int(0.025 * (len(v) - 1))], v[int(math.ceil(0.975 * (len(v) - 1)))]
        out[n] = [round(100 * point[n], 1), round(100 * lo, 1), round(100 * hi, 1)]
    return out


def reading(P1, P2, gate):
    """The fixed reading of the two primary comparisons (README 主比较规则, section 4)."""
    if not gate:
        return 'gate not met (kappa < %.2f on model list boundaries): the first round is exploratory only' % GATE_KAPPA
    if P1 is None or P2 is None:
        return 'not available'
    if not (P1[1] > 0 and P1[0] >= MIN_P1):
        return 'P1 not met: model list boundaries do not carry more implication than human lists (factor-list reading)'
    if P2[2] < 0:
        return 'P1 met, P2 upper < 0: implication at list boundaries, but models keep part of it in paragraphs (weaker)'
    if P2[1] > -P2_MARGIN:
        return 'P1 met, P2 lower > -%g: implication at list boundaries, and a list-paragraph gap of more than %g points ' \
               'is ruled out (humans: about 23)%s (strongest)' % (P2_MARGIN, P2_MARGIN,
                                                                  '; lower > 0: more than at sentence boundaries' if P2[1] > 0 else '')
    return 'P1 met, P2 inconclusive (interval includes 0 but also gaps over %g points): implication at list ' \
           'boundaries; whether models keep it in paragraphs cannot be told from this sample' % P2_MARGIN


def weighted_section(key, W, cons, agreed, l1, l2, agree, both, a1, a2, R):
    isI, isIU = (lambda l: l == 'I'), (lambda l: l in ('I', 'U'))
    item_pairs = [(a1[c][0], a2[c][0]) for c in both if key[c]['source'] == 'model' and key[c].get('unit', 'item') == 'item']
    kap7 = agree.get('model_item', {}).get('kappa')
    kap2 = kappa([('I' if x == 'I' else 'P', 'I' if y == 'I' else 'P') for x, y in item_pairs])
    gate = kap7 is not None and kap7 >= GATE_KAPPA
    rows = wrows(key, W, cons, 'answer')
    prim = wboot(rows, W, 'answer', isI, R)
    have = collections.Counter(r['stratum'] for r in rows)
    thin = {s: '%d of %d' % (have[s], t['sampled']) for s, t in W['strata'].items()
            if t['sampled'] and (t['sampled'] - have[s]) / t['sampled'] > 0.10}
    key_names = ['P1', 'P2', 'list_I', 'sent_I', 'gum_I', 'list_P', 'gum_P']
    sens = {}
    for name, labels, est, f in (('boundary_level', cons, 'boundary', isI), ('unweighted', cons, 'none', isI),
                                 ('U_counted_as_I', cons, 'answer', isIU), ('agreed_cases_only', agreed, 'answer', isI),
                                 ('annotator1_alone', l1, 'answer', isI), ('annotator2_alone', l2, 'answer', isI)):
        sens[name] = wboot(wrows(key, W, labels, est), W, est, f, R, key_names)
    return dict(
        note='Rules fixed before labelling: model_boundary_annotation/README_先看这里.txt, 主比较规则 (2026-11-18). '
             'Answer-level estimates: each answer\'s share of qualifying boundaries averaged over answers; strata '
             'combined by population answers; periods with equal weight. Values in percentage points as [estimate, '
             '2.5%%, 97.5%%] from a stratified bootstrap with %d resamples (seed %d); the GUM side drawn from its Jeffreys posterior.' % (R, BOOT_SEED),
        gate=dict(kappa_7_labels_model_list=kap7, kappa_I_vs_rest_model_list=kap2, threshold=GATE_KAPPA, met=gate),
        primary=dict(P1_list_minus_gum_I=prim['P1'], P2_list_minus_sentence_I=prim['P2'],
                     reading=reading(prim['P1'], prim['P2'], gate), erst_reference_I_across_bullets=1.5),
        estimates={k: v for k, v in prim.items() if k not in ('P1', 'P2')},
        strata_with_over_10pct_unresolved=thin, sensitivity=sens)


def main():
    argv = list(sys.argv[1:]); opts = {}
    for flag in ('--weights', '--boot'):
        if flag in argv:
            i = argv.index(flag); opts[flag] = argv[i + 1]; del argv[i:i + 2]
    keyp, p1, p2, outp = argv[:4]; adjp = argv[4] if len(argv) > 4 else None
    raw_key = open(keyp, 'rb').read()
    key = {c['case']: c for c in json.loads(raw_key)['cases']}
    a1, a2 = read(p1), read(p2)
    adj = {}
    if adjp:
        for r in csv.DictReader(open(adjp, encoding='utf-8-sig')):
            if r.get('case', '').strip().isdigit() and (r.get('label') or '').strip():
                adj[int(r['case'])] = r['label'].strip().upper()
    problems = []
    for name, a in (('annotator1', a1), ('annotator2', a2)):
        bad = sorted(c for c, (l, _) in a.items() if l not in LABELS)
        missing = sorted(set(key) - set(a))
        if bad:
            problems.append('%s: labels outside the set in cases %s' % (name, bad[:20]))
        if missing:
            problems.append('%s: %d cases unlabelled (first %s)' % (name, len(missing), missing[:10]))
    both = [c for c in key if c in a1 and c in a2 and a1[c][0] in LABELS and a2[c][0] in LABELS]
    agree = {}
    for src in ('model', 'human', 'model_item', 'model_sentence'):
        pairs = [(a1[c][0], a2[c][0]) for c in both if key[c]['source'] == src.split('_')[0] and
                 (src == src.split('_')[0] or key[c].get('unit', 'item') == src.split('_')[1])]
        agree[src] = dict(n=len(pairs), percent=round(100 * sum(x == y for x, y in pairs) / len(pairs), 1) if pairs else None,
                          kappa=kappa(pairs))
    allpairs = [(a1[c][0], a2[c][0]) for c in both]
    agree['all'] = dict(n=len(allpairs), percent=round(100 * sum(x == y for x, y in allpairs) / len(allpairs), 1) if allpairs else None,
                        kappa=kappa(allpairs))
    cons = {}; unresolved = []
    for c in both:
        if a1[c][0] == a2[c][0]:
            cons[c] = a1[c][0]
        elif c in adj and adj[c] in LABELS:
            cons[c] = adj[c]
        else:
            unresolved.append(c)
    unit = lambda c: key[c].get('unit', 'item')
    item = [c for c in cons if key[c]['source'] == 'model' and unit(c) == 'item']
    sent = [c for c in cons if key[c]['source'] == 'model' and unit(c) == 'sentence']
    groups = collections.OrderedDict()
    groups['model_all'] = item
    for q in ('why', 'how-mech', 'explain'):
        groups['model_' + q] = [c for c in item if key[c]['qtype'] == q]
    periods = sorted({key[c].get('period') for c in item if key[c].get('period')})
    for per in periods:
        groups['model_' + per] = [c for c in item if key[c].get('period') == per]
    for g in ('gpt6', 'other'):
        if any(key[c].get('group26') == g for c in item):
            groups['model_2026_' + g] = [c for c in item if key[c].get('group26') == g]
    if sent:
        groups['model_sentence_all'] = sent
        groups['model_sentence_unmarked'] = [c for c in sent if not key[c].get('b_linked')]
        for per in sorted({key[c]['period'] for c in sent}):
            groups['model_sentence_' + per] = [c for c in sent if key[c]['period'] == per]
    groups['human_gum_anchors'] = [c for c in cons if key[c]['source'] == 'human']
    res = dict(note='Consensus labels: agreed labels, plus adjudicated ones where given; unresolved cases are left out '
                    'and counted. Wilson 95% intervals; one model boundary per conversation, GUM anchors may share a '
                    'document.', problems=problems, agreement=agree, consensus=len(cons), unresolved=len(unresolved),
               distribution={g: dist([cons[c] for c in cs]) for g, cs in groups.items()})
    share = lambda g, lab: (sum(cons[c] == lab for c in g), len(g))
    if len(periods) >= 2:              # change in the share of I and of P from the first period to each later one
        res['period_change'] = {}
        for lab in ('I', 'P'):
            res['period_change'][lab] = {'%s-%s' % (periods[0], per): diff_ci(*share(groups['model_' + per], lab),
                                                                             *share(groups['model_' + periods[0]], lab))
                                         for per in periods[1:]}
    if sent:                           # I at item boundaries minus I at sentence boundaries, in model answers
        res['item_minus_sentence_I'] = dict(
            pooled=diff_ci(*share(item, 'I'), *share(sent, 'I')),
            pooled_vs_unmarked_sentences=diff_ci(*share(item, 'I'), *share(groups['model_sentence_unmarked'], 'I')),
            **{per: diff_ci(*share(groups['model_' + per], 'I'), *share(groups['model_sentence_' + per], 'I'))
               for per in periods if 'model_sentence_' + per in groups})
    fam = collections.defaultdict(list)
    for c in groups['model_all']:
        fam[key[c]['family']].append(cons[c])
    res['model_by_family'] = {f: dict(n=len(v), I=sum(x == 'I' for x in v), P=sum(x == 'P' for x in v))
                              for f, v in sorted(fam.items(), key=lambda x: -len(x[1]))}
    conf = collections.Counter(); match = 0; n_g = 0
    for c in groups['human_gum_anchors']:
        g = key[c].get('gold_class') or []
        gold = g[0] if g else 'none'
        conf[(gold, cons[c])] += 1; n_g += 1; match += cons[c] in g
    res['gum_anchor_vs_erst'] = dict(n=n_g, consensus_matches_an_erst_class=match,
                                     percent=round(100 * match / n_g, 1) if n_g else None,
                                     confusion_erst_by_consensus={'%s>%s' % k: v for k, v in conf.most_common()})
    dirs = collections.Counter()
    for c in cons:
        if cons[c] == 'I' and key[c]['source'] == 'model' and key[c].get('unit', 'item') == 'item':
            d1, d2 = a1[c][1], a2[c][1]
            dirs['agree' if d1 and d1 == d2 else 'differ_or_missing'] += 1
    res['direction_on_model_I'] = dict(dirs)
    if '--weights' in opts:
        import hashlib
        W = json.load(open(opts['--weights'], encoding='utf-8'))
        if W.get('key_sha256') != hashlib.sha256(raw_key).hexdigest():
            sys.exit('the weights were computed for another key file; rerun sample_weights.py')
        agreed = {c: a1[c][0] for c in both if a1[c][0] == a2[c][0]}
        res['weighted'] = weighted_section(key, W, cons, agreed, {c: v[0] for c, v in a1.items() if v[0] in LABELS},
                                           {c: v[0] for c, v in a2.items() if v[0] in LABELS}, agree, both, a1, a2,
                                           int(opts.get('--boot', 2000)))
    json.dump(res, open(outp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(dict(agreement=agree, consensus=len(cons), unresolved=len(unresolved),
                          model_I=res['distribution']['model_all']['I'], model_P=res['distribution']['model_all']['P'],
                          sentence_I=res['distribution'].get('model_sentence_all', {}).get('I'),
                          gum_I=res['distribution']['human_gum_anchors']['I'], gum_P=res['distribution']['human_gum_anchors']['P'],
                          weighted_primary=res.get('weighted', {}).get('primary'), problems=problems), ensure_ascii=False))


if __name__ == '__main__':
    main()
