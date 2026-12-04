#!/usr/bin/env python3
"""Every number, generated figure, and generated table of the paper, filled from results/ and coverage_experiment/.

Writes numbers.tex (one LaTeX macro per number, used as \\num{name}), figdata.tex (plain numbers for drawing),
fig_relations.tex, fig_relations_wide.tex, fig_models.tex, fig_r2_joints.tex, and the Study 2 appendix tables into
paper/generated/. Each claim the text makes about a number is checked by an assert. Never type a result by hand.
Does not modify any input file.
Usage: python3 -I paper/make_numbers.py"""
import json, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, '..', 'results')
CE = os.path.join(HERE, '..', 'coverage_experiment')
load = lambda f: json.load(open(os.path.join(R, f), encoding='utf-8'))
load_ce = lambda f: json.load(open(os.path.join(CE, f), encoding='utf-8'))
N = {}


def neg(s):
    return s.replace('-', '$-$')


def f1(x):
    s = '%.1f' % x
    return '0.0' if s == '-0.0' else neg(s)


def f2(x):
    s = '%.2f' % x
    return '0.00' if s == '-0.00' else neg(s)


def sf2(x):
    """Signed two-decimal formatter (+0.57, $-$1.04, 0.00)."""
    if abs(x) < 1e-9:
        return '0.00'
    return ('+%.2f' % x) if x > 0 else neg('%.2f' % x)


def sf1(x):
    if abs(x) < 1e-9:
        return '0.0'
    return ('+%.1f' % x) if x > 0 else neg('%.1f' % x)


def f0(x):
    return neg('%.0f' % x)


def put(name, val):
    assert name not in N, name
    N[name] = val


def ci(name, v, d=1):
    """v = [estimate, low, high] in percent: \\num{name} = estimate, \\num{name_ci} = [low, high]."""
    fmt = f1 if d == 1 else f0
    put(name, fmt(v[0])); put(name + '_ci', '[%s, %s]' % (fmt(v[1]), fmt(v[2])))


def ci2(name, v, signed=False):
    fmt = sf2 if signed else f2
    put(name, fmt(v[0])); put(name + '_ci', '[%s, %s]' % (f2(v[1]), f2(v[2])))


def ci1s(name, v):
    put(name, sf1(v[0])); put(name + '_ci', '[%s, %s]' % (f1(v[1]), f1(v[2])))


_num_words = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine'}


# ---------------------------------------------------------------- human baseline (GUM; results of the earlier study)
g = load('gum_relation_vs_connective.json'); bb = g['by_boundary']
put('gumDocs', str(g['docs']))
put('gumBulletN', str(bb['item-bullet']['n']))
put('gumBulletInd', f1(bb['item-bullet']['independent']['share']))
put('gumBulletImp', f1(bb['item-bullet']['implication']['share']))
put('gumUnmarkedSentImp', f0(bb['sentence']['unmarked']['implication']))
put('gumUnmarkedBulletImp', f1(bb['item-bullet']['unmarked']['implication']))
put('gumImpN', '{:,}'.format(g['implication_seen']['n']))
put('gumImpOurRule', f0(g['implication_seen']['by_our_rule']))
put('gumImpDm', f0(g['implication_seen']['by_erst_dm']))
put('gumImpEither', f0(g['implication_seen']['by_either']))
co = bb['all four']['connective_opened']
put('gumConnOpenN', str(co['n'])); put('gumConnOpenImp', f0(co['implication'])); put('gumConnOpenInd', f0(co['independent']))
put('gumSentConn', f1(100 * sum(bb['sentence'][k]['n'] * bb['sentence'][k]['our_connective'] / 100
                                for k in ('implication', 'sequence', 'elaboration', 'contrast', 'independent')) / bb['sentence']['n']))
assert g['implication_seen']['by_either'] < 20, '"connectives flag fewer than one implication-bearing relation in five"'
assert bb['sentence']['unmarked']['implication'] > 10 * bb['item-bullet']['unmarked']['implication']

# ---------------------------------------------------------------- round 1 of the human annotation
b = load('boundary_annotation_summary.json'); w = b['weighted']; est = w['estimates']; pr = w['primary']
ag = b['agreement']
put('nCases', str(ag['all']['n'])); put('nItem', str(ag['model_item']['n'])); put('nSent', str(ag['model_sentence']['n']))
put('nGum', str(ag['human']['n'])); put('nPerPeriod', str(ag['model_item']['n'] // 4))
for k, src in (('kItem', 'model_item'), ('kSent', 'model_sentence'), ('kGum', 'human'), ('kAll', 'all')):
    put(k, '%.2f' % ag[src]['kappa'])
put('agreeItem', f1(ag['model_item']['percent']))
put('kItemIvsRest', '%.2f' % w['gate']['kappa_I_vs_rest_model_list'])
assert w['gate']['met'] and b['unresolved'] == 0
ci('listI', est['list_I']); ci('listP', est['list_P']); ci('sentI', est['sent_I']); ci('sentUnmarkedI', est['sent_unmarked_I'])
ci('gumI', est['gum_I']); ci('gumP', est['gum_P'])
ci('POne', pr['P1_list_minus_gum_I']); ci('PTwo', pr['P2_list_minus_sentence_I'])
put('PTwoAbs', f1(abs(pr['P2_list_minus_sentence_I'][0])))
# P1 is the broken-chain test. Its interval mixes a model-side bootstrap with the anchors' Jeffreys posterior, so the text
# reads it against a 5-point margin without a significance level, and adds a bound that needs no model of the anchors:
# the anchor rate cannot be negative, so the excess cannot exceed the model list rate, whose interval ends below 5 points
put('POneHi', f1(pr['P1_list_minus_gum_I'][2]))
assert -5 < pr['P1_list_minus_gum_I'][1] and pr['P1_list_minus_gum_I'][2] < 5, '"the interval lies inside a 5-point margin"'
assert est['gum_I'][0] == 0 and abs(pr['P1_list_minus_gum_I'][0] - est['list_I'][0]) < 0.05, 'P1 = list rate - 0 anchors'
put('listIHi', f1(est['list_I'][2]))
assert est['list_I'][2] < 5, '"the interval for the model list rate ends below the 5-point excess"'
# why the mixed interval carries no level (appendix): at a 5% anchor rate, all anchors show none with probability 0.95^n
put('gumZeroAtFive', f1(100 * 0.95 ** ag['human']['n']))
assert 100 * 0.95 ** ag['human']['n'] > 2.5, '"more often than the nominal 2.5%"'
for p in ('2023', '2024', '2025', '2026'):
    ci('listI' + {'2023': 'A', '2024': 'B', '2025': 'C', '2026': 'D'}[p], est['list_I_' + p])
# GPT-6 list boundaries carry no implication at all, so the stratified bootstrap collapses to [0, 0]; report the Wilson
# interval on its boundaries instead (the relation-distribution intervals of score_boundary_annotation.py)
g6, g6d = est['list_I_2026_gpt6'], b['distribution']['model_2026_gpt6']
if g6[1] == g6[2]:
    assert g6d['I'][0] == 0 == g6[0]
    g6 = [g6[0], g6d['I'][1], g6d['I'][2]]
ci('listIgptsix', g6); put('nGptSixList', str(g6d['n']))
P1, P2 = pr['P1_list_minus_gum_I'], pr['P2_list_minus_sentence_I']
assert not (P1[1] > 0 and P1[0] >= 5) and P1[1] < 0 < P1[2], 'P1 not met: "no more than human-written lists"'
assert P2[2] < 0, 'P2: "far fewer than at sentence boundaries"'
assert abs(est['sent_I'][0] - bb['sentence']['unmarked']['implication']) < 5, '"the rate found in human prose"'
assert max(est['list_I_' + p][0] for p in ('2023', '2024', '2025', '2026')) < 5, '"below 5% in every period"'
sens = w['sensitivity']
li = [v['list_I'][0] for v in sens.values()]
put('sensListIlo', f1(min(li))); put('sensListIhi', f1(max(li))); put('nSens', str(len(sens)))
assert all(not (v['P1'][1] > 0 and v['P1'][0] >= 5) for v in sens.values()), 'sensitivity: "every variant gives the same reading"'
ci('agreedListI', sens['agreed_cases_only']['list_I']); ci('agreedSentI', sens['agreed_cases_only']['sent_I'])
d = b['distribution']
put('depOther', f0(d['model_all']['dependent_other'][0])); put('depOtherHow', f0(d['model_how-mech']['dependent_other'][0]))
put('seqHow', f0(d['model_how-mech']['S'][0])); put('pAll', f0(d['model_all']['P'][0]))
ge = b['gum_anchor_vs_erst']
put('gumErstAgree', '%d of %d' % (ge['consensus_matches_an_erst_class'], ge['n'])); put('gumErstPct', f0(ge['percent']))
put('nAgreed', str(ag['all']['n'] - 80)); put('nAdj', '80')
# Adjudication counts and labelling time come from local files that stay out of git (adjudication_app/saved/,
# annotation_app/saved1-2/). Where they exist, the aggregates are computed and saved to results/annotation_process.json,
# which is in git; elsewhere (a fresh clone) that file is read instead.
PROC = os.path.join(R, 'annotation_process.json')
proc = json.load(open(PROC, encoding='utf-8')) if os.path.exists(PROC) else {}
ADJ = os.path.join(HERE, '..', 'analysis_pivot', 'adjudication_app', 'saved', 'adjudication.json')
if os.path.exists(ADJ):
    adj = json.load(open(ADJ, encoding='utf-8'))['answers']
    assert len(adj) == 80
    from collections import Counter
    c = Counter(r['chose'] for r in adj.values())
    proc['adjudication'] = {k: c[k] for k in ('annotator1', 'annotator2', 'other', 'unresolved')}
pa = proc.get('adjudication')
for k, src in (('adjOne', 'annotator1'), ('adjTwo', 'annotator2'), ('adjOther', 'other'), ('adjUnres', 'unresolved')):
    put(k, str(pa[src]) if pa else '??')

# ---------------------------------------------------------------- from boundaries to answers
a = load('answer_link_budget.json'); S = a['structure']; L = a['links']; T = a['thresholds']; C = a['change_vs_2023']
PER = ('2023', '2024', '2025', '2026'); tag = dict(zip(PER, 'ABCD'))
ci('rateItem', a['rates']['item']); ci('rateProse', a['rates']['prose'])
put('nAnswers', '{:,}'.format(sum(v['list_answers']['answers'] + v['prose_answers']['answers'] for v in S.values())))
# list answers' length relative to prose answers, by mean word count, over the four periods
_lr = [S[p]['list_answers']['words_mean'] / S[p]['prose_answers']['words_mean'] for p in PER]
put('lenRatioLo', '%.1f' % min(_lr)); put('lenRatioHi', '%.1f' % max(_lr))
for p in PER:
    t = tag[p]; s = S[p]; la, pa = s['list_answers'], s['prose_answers']
    put('share' + t, f1(s['list_share']))
    put('nAns' + t, '{:,}'.format(la['answers'] + pa['answers']))
    put('wList' + t, f0(la['words_median'])); put('wProse' + t, f0(pa['words_median']))
    for k in ('item', 'item_x', 'within', 'prose'):
        put('bL%s%s' % (k.replace('_', ''), t), '%.1f' % la['per_answer_' + k])
    put('bPprose' + t, '%.1f' % pa['per_answer_prose'])
    put('withinAns' + t, f0(la['answers_with_within_pct']))
    put('withinShare' + t, f0(T[p]['within_share_of_list_answer_boundaries_pct']))
    put('thrAnswer' + t, f0(T[p]['within_I_pct_for_equal_relations_per_answer']))
    put('thrDensity' + t, f0(T[p]['within_I_pct_for_equal_relations_per_100w']))
    put('wordsRatio' + t, '%.1f' % T[p]['list_over_prose_words'])
    put('pairs' + t, '{:,}'.format(L[p]['within=0']['within_prompt_pairs']))
    for sn, sk in (('within=0', 'Zero'), ('within=item rate', 'Item'), ('within=prose rate', 'Prose')):
        m = L[p][sn]
        for k, short in (('list_per_100w', 'L'), ('prose_per_100w', 'P'), ('within_prompt_list_minus_prose_per_100w', 'D'),
                         ('list_per_answer', 'LA'), ('prose_per_answer', 'PA'), ('within_prompt_list_minus_prose_per_answer', 'DA')):
            v = m[k]; put('%s%s%s' % (short, sk, t), neg('%.2f' % v[0])); put('%s%s%s_ci' % (short, sk, t), '[%s, %s]' % (neg('%.2f' % v[1]), neg('%.2f' % v[2])))
        put('ratioLP%s%s' % (sk, t), f0(100 * m['list_over_prose_per_100w'][0]))
thrA = [T[p]['within_I_pct_for_equal_relations_per_answer'] for p in PER]
thrD = [T[p]['within_I_pct_for_equal_relations_per_100w'] for p in PER]
put('thrAnswerLo', f0(min(thrA))); put('thrAnswerHi', f0(max(thrA)))
put('thrDensityLo', f0(min(thrD))); put('thrDensityHi', f0(max(thrD)))
wr = [T[p]['list_over_prose_words'] for p in PER]
put('wordsRatioLo', '%.0f' % min(wr)); put('wordsRatioHi', '%.0f' % max(wr))
for p in PER[1:]:
    for sn, sk in (('within=0', 'Zero'), ('within=prose rate', 'Prose')):
        v = C[p][sn]['ratio_all_per_100w']
        put('chg%s%s' % (sk, tag[p]), f0(100 * v[0])); put('chg%s%s_ci' % (sk, tag[p]), '[%s, %s]' % (f0(100 * v[1]), f0(100 * v[2])))
dropLo = 100 * (1 - C['2025']['within=prose rate']['ratio_all_per_100w'][0])
dropHi = 100 * (1 - C['2025']['within=0']['ratio_all_per_100w'][0])
put('dropLo', f0(dropLo)); put('dropHi', f0(dropHi))
pd_ = [L[p]['within=0']['prose_per_100w'][0] for p in PER]
put('proseDensLo', '%.2f' % min(pd_)); put('proseDensHi', '%.2f' % max(pd_))
ratios = [100 * L[p][sn]['list_over_prose_per_100w'][0] for p in PER for sn in ('within=0', 'within=prose rate')]
put('ratioLo', f0(min(ratios))); put('ratioHi', f0(max(ratios)))
ex = a['rates']['exploratory_prose_I_by_answer_type_unweighted']
put('proseInList', '%d of %d' % (ex['True']['I'], ex['True']['n'])); put('proseInProse', '%d of %d' % (ex['False']['I'], ex['False']['n']))
for p in PER:
    for sn in L[p]:
        m = L[p][sn]
        assert m['list_per_100w'][0] < m['prose_per_100w'][0] and m['within_prompt_list_minus_prose_per_100w'][2] < 0, \
            'density: "in every period and scenario, list answers state fewer implications per 100 words"'
    assert L[p]['within=0']['within_prompt_list_minus_prose_per_answer'][2] < 0, 'per answer, within=0: "fewer"'
    assert L[p]['within=prose rate']['within_prompt_list_minus_prose_per_answer'][1] > 0, 'per answer, within=prose: "more"'
    assert min(thrD) > a['rates']['prose'][2], '"higher than the prose rate"'
assert all(C['2025'][sn]['ratio_all_per_100w'][2] < 1 for sn in C['2025']), 'trend: "fell"'
assert S['2023']['list_share'] < S['2024']['list_share'] < S['2025']['list_share'], 'list share: "rose"'

# ---------------------------------------------------------------- context (format over time; votes)
tp = load('temporal_profile.json')
pref = [tp['preference'][s]['logit']['list_win_at_equal_length'] for s in ('arena55k', 'arena100k', 'arena140k')]
put('prefLo', f0(min(pref))); put('prefHi', f0(max(pref)))
# our own estimate (temporal_profile.py, preference): list-vs-prose battles on explanatory prompts, decided votes,
# logistic model of the list answer's win on log(list words / prose words); win probability at equal length
for s, t in (('arena55k', 'A'), ('arena100k', 'B'), ('arena140k', 'C')):
    lg = tp['preference'][s]['logit']
    put('pref' + t, f1(lg['list_win_at_equal_length']))
    put('pref' + t + '_ci', '[%s, %s]' % (f1(lg['ci_at_equal_length'][0]), f1(lg['ci_at_equal_length'][1])))
    put('prefN' + t, '{:,}'.format(tp['preference'][s]['pairs']))
am = load('api_2026_summary.json')['models']
m26 = [v for v in am.values() if v.get('role') == '2026' and v.get('arena')]
put('nModelsTwentySix', str(len(m26))); put('nDevTwentySix', str(len({v['company'] for v in m26})))
assert min(pref) > 50, 'votes: "list answers win at equal length"'
# What "2023" means: Arena 55k has no timestamps, so its battles are dated by the release month of their models
MONTHS = 'January February March April May June July August September October November December'.split()
mname = lambda ym: '%s %s' % (MONTHS[int(ym[5:7]) - 1], ym[:4])
d55 = tp['by_source_and_type']['arena55k']['dates']                     # [first, median, last] model release month
put('arenaARelFirst', mname(d55[0])); put('arenaARelLast', mname(d55[2]))
lr55 = tp['arena55k_by_later_release']                                  # explanatory battles, by the later model's release
c55 = sum(v['clusters'] for v in lr55.values()); c55_23 = sum(v['clusters'] for h, v in lr55.items() if h.startswith('2023'))
assert c55 == tp['by_source_and_type']['arena55k']['explanatory']['clusters']
put('arenaAShareTwentyThree', f1(100.0 * c55_23 / c55))
put('arenaAListLate', f1(lr55['2024H1']['list_rate'][0]))

# ---------------------------------------------------------------- coordinate and subordinate relations (descriptive)
def r2(name, v):
    put(name, neg('%.2f' % v[0])); put(name + '_ci', '[%s, %s]' % (neg('%.2f' % v[1]), neg('%.2f' % v[2])))


rs = load('relation_structure.json'); SA = rs['shares_answer']; SB = rs['shares_boundary']; GE = rs['gum_erst']
ci('coordItem', SA['item']['coordinate']); ci('subordItem', SA['item']['subordinate'])
ci('coordSent', SA['sentence']['coordinate']); ci('subordSent', SA['sentence']['subordinate']); ci('elabSent', SA['sentence']['E'])
ci('coordGum', SA['gum']['coordinate'])
put('gumErstBulletCoord', f1(GE['bullet']['coordinate'])); put('gumErstSentCoord', f1(GE['sentence']['coordinate']))
put('gumErstSentSubord', f1(GE['sentence']['subordinate'])); put('gumErstSentImp', f1(GE['sentence']['I']))
put('gumSentN', '{:,}'.format(GE['sentence']['n'])); put('gumBulletContrast', f1(GE['bullet']['X']))
put('gumUnmarkedSentN', '{:,}'.format(GE['sentence_unmarked']['n'])); put('gumUnmarkedBulletN', str(GE['bullet_unmarked']['n']))
ci('bcoordItem', SB['item']['coordinate']); ci('bcoordSent', SB['sentence']['coordinate'])
assert abs(SA['item']['coordinate'][0] - GE['bullet']['coordinate']) < 5, '"as human list boundaries do"'
assert SA['item']['coordinate'][1] > 85 and SA['item']['I'][0] < 5, '"bullets coordinate"'
assert SA['sentence']['subordinate'][1] > 50, '"model prose sentences: mostly subordinate"'
assert SA['sentence']['subordinate'][1] > GE['sentence']['subordinate'], '"model prose is more subordinate than human prose"'
assert SA['sentence']['E'][0] == max(SA['sentence'][c][0] for c in 'PSXEINU'), '"most often elaboration"'
assert GE['bullet']['coordinate'] - GE['sentence']['coordinate'] > 30, '"human prose mixes the two kinds"'
assert SA['gum']['coordinate'][0] > 90, '"our anchors agree"'

# composition of the joints of answers (pooled boundary-level rates; changes come from structure alone)
J = rs['joints']; JC = rs['joints_change_vs_2023']
for p in PER:
    t = tag[p]
    ci('jointCoord' + t, J[p]['coordinate']); ci('jointImp' + t, J[p]['implication']); put('jointItem' + t, f0(J[p]['item_share'][0]))
for p in PER[1:]:
    t = tag[p]
    ci('jointCoordChg' + t, JC[p]['coordinate']); ci('jointImpChg' + t, JC[p]['implication'])
    ci('jointCoordWChg' + t, JC[p]['coordinate_within_as_prose']); ci('jointImpWChg' + t, JC[p]['implication_within_as_prose'])
for k in ('coordinate', 'coordinate_within_as_prose'):
    assert JC['2025'][k][1] > 0, 'joints: "the coordinate share rose" (%s)' % k
assert 70 <= J['2025']['coordinate'][0] < 80, 'joints: "three in four joints of a 2025 answer are coordinate"'
for k in ('implication', 'implication_within_as_prose'):
    assert JC['2025'][k][2] < 0, 'joints: "the implication-bearing share fell" (%s)' % k

# the 2026 models on the shared prompts
M26 = rs['models_2026']
assert len(M26) == int(N['nModelsTwentySix']), 'every 2026 model with Arena answers'
put('mListMin', f0(min(v['list_share'] for v in M26.values()))); put('mListMax', f0(max(v['list_share'] for v in M26.values())))
put('mCoordMin', f0(min(v['coordinate'] for v in M26.values()))); put('mCoordMax', f0(max(v['coordinate'] for v in M26.values())))
for nm, t in (('GPT-5.4', 'A'), ('GPT-6 Luna', 'B')):
    v = M26[nm]
    put('gpt%sList' % t, f0(v['list_share'])); put('gpt%sCoord' % t, f0(v['coordinate']))
    put('gpt%sItem' % t, '%.1f' % v['item_joints_per_answer']); put('gpt%sProse' % t, '%.1f' % v['prose_joints_per_answer'])
assert M26['GPT-5.4']['coordinate'] - M26['GPT-6 Luna']['coordinate'] > 30, '"at the two ends"'

# ---------------------------------------------------------------- where explicit causal marking sits (surface check)
cl = load('connective_location.json'); CP = cl['periods']
for p in PER:
    t = tag[p]; c = CP[p]
    put('connList' + t, '%.2f' % c['list_per_100w'][0]); put('connProse' + t, '%.2f' % c['prose_per_100w'][0])
    put('connRatio' + t, f0(c['list_over_prose_per_100w_pct'][0]))
    r2('connD' + t, c['within_prompt_list_minus_prose_per_100w'])
    put('connAnsList' + t, '%.2f' % c['list_per_answer'][0]); put('connAnsProse' + t, '%.2f' % c['prose_per_answer'][0])
    put('connInItems' + t, f0(c['list_share_of_connectives_in_items'][0]))
    put('connItemDens' + t, '%.2f' % c['list_items_per_100w'][0]); put('connProsePart' + t, '%.2f' % c['list_prose_parts_per_100w'][0])
    assert c['pairs'] == L[p]['within=0']['within_prompt_pairs'], 'same frame and pairs as the decomposition'
    assert c['within_prompt_list_minus_prose_per_answer'][1] > 0, 'connectives: "more per answer" (%s)' % p
rat = [CP[p]['list_over_prose_per_100w_pct'][0] for p in PER]
put('connRatioLo', f0(min(rat))); put('connRatioHi', f0(max(rat)))
assert 85 <= min(rat) and max(rat) <= 115, 'connectives: "nearly the same number per word"'
dd = [CP[p]['within_prompt_list_minus_prose_per_100w'][0] for p in PER]
put('connDLo', neg('%.2f' % min(dd))); put('connDHi', '+%.2f' % max(dd) if max(dd) > 0 else neg('%.2f' % max(dd)))
inn = [CP[p]['list_share_of_connectives_in_items'][0] for p in PER[:3]]
put('connInItemsLo', f0(min(inn))); put('connInItemsHi', f0(max(inn)))
idn = [CP[p]['list_items_per_100w'][0] for p in PER[:3]]; ppd = [CP[p]['list_prose_parts_per_100w'][0] for p in PER[:3]]
put('connItemDensLo', '%.2f' % min(idn)); put('connItemDensHi', '%.2f' % max(idn))
put('connProsePartLo', '%.2f' % min(ppd)); put('connProsePartHi', '%.2f' % max(ppd))
assert min(inn) > 60, 'connectives: "two thirds of it inside the items" (2023-2025)'
assert CP['2026']['list_share_of_connectives_in_items'][0] < 50, 'connectives: 2026 "less than half inside the items"'
assert min(rat) > max(100 * L[p][sn]['list_over_prose_per_100w'][0] for p in PER for sn in L[p]), \
    'connectives: "marking per word differs far less than implications between units"'
cc = cl['models_2026_correlation']
r2('corrConnList', cc['list_share_vs_per_100w'])
assert cc['list_share_vs_per_100w'][1] > 0, '"the models that list more mark causal links more often per word, not less"'
mc = [v['per_100w'] for v in cl['models_2026'].values()]
put('mConnMin', '%.2f' % min(mc)); put('mConnMax', '%.2f' % max(mc))
pr = cl['pair']
put('gptPairN', str(pr['prompts'])); put('gptConnA', '%.2f' % pr['a_per_100w'][0]); put('gptConnB', '%.2f' % pr['b_per_100w'][0])
r2('gptConnDiff', pr['diff_per_100w'])
assert pr['models'] == ['GPT-5.4', 'GPT-6 Luna'] and pr['diff_per_100w'][2] < 0, '"GPT-5.4 marks more causal links per word"'

# ---------------------------------------------------------------- 2026 collection: anchor check and unseen prompt text
an = load('api_vs_helm_anchors.json')
ok = {k: v for k, v in an.items() if v['list']['ci'][0] < 0 < v['list']['ci'][1]}
bad = {k: v for k, v in an.items() if k not in ok}
assert len(an) == 4 and len(ok) == 3 and list(bad) == ['siliconflow__DeepSeek-V3'], 'anchor check: "three of four"'
put('ancDiffLo', f1(min(v['list']['diff'] for v in ok.values()))); put('ancDiffHi', f1(max(v['list']['diff'] for v in ok.values())))
put('ancKLo', '%.2f' % min(v['list']['kappa'] for v in ok.values())); put('ancKHi', '%.2f' % max(v['list']['kappa'] for v in ok.values()))
v3 = bad['siliconflow__DeepSeek-V3']['list']
put('ancVthreeDiff', f1(v3['diff'])); put('ancVthreeDiff_ci', '[%s, %s]' % (f1(v3['ci'][0]), f1(v3['ci'][1])))
put('ancVthreeK', '%.2f' % v3['kappa'])
ov = load('api_prompt_overhead.json')['arena']
put('ovGrokSeven', '{:,}'.format(round(ov['xai__grok-4.7']['intercept'])))
put('ovGrokTwenty', '%d' % (10 * round(ov['xai__grok-4.20-r']['intercept'] / 10)))
put('ovDsPro', '%d' % round(ov['siliconflow__DeepSeek-V4-Pro']['intercept']))
gx = [len(ov[t]['extra_prompts']) for t in ('openrouter__gemini-4-hydrogen', 'openrouter__gemini-4-carbon')]
put('ovGemLo', str(min(gx))); put('ovGemHi', str(max(gx)))

# ---------------------------------------------------------------- annotation time (read-only from results/annotation_process.json)
hh = proc.get('labelling_hours')
put('hoursLo', '%.0f' % min(hh) if hh else '??'); put('hoursHi', '%.0f' % max(hh) if hh else '??')

# ---------------------------------------------------------------- round 2: controlled format experiment
r2 = load('coverage_r2_final.json')
r2d = load('coverage_r2_final_descriptives.json')
r2p = load('coverage_r2_provisional.json')
it2 = load_ce('items_v2.json')['items']
mv2 = load_ce('answer_manifest_v2.json')['answers']
mext = load_ce('answer_manifest_ext.json')['answers']

# item and answer counts
fc_items = [x for x in it2 if x['use'] == 'formal' and x['kind'] == 'chain']
ff_items = [x for x in it2 if x['use'] == 'formal' and x['kind'] == 'factor']
cal_items = [x for x in it2 if x['use'] == 'calibration']
put('rTwoChainN', str(len(fc_items)))
put('rTwoMechN', str(sum(1 for x in fc_items if x['subtype'] == 'mechanism')))
put('rTwoProcN', str(sum(1 for x in fc_items if x['subtype'] == 'procedure')))
put('rTwoFactorN', str(len(ff_items)))
put('rTwoCalN', str(len(cal_items)))
put('rTwoTotalItems', str(len(it2)))
put('rTwoChainRelFormal', str(sum(len(x['relations']) for x in fc_items)))
put('rTwoChainMidFormal', str(sum(sum(1 for r in x['relations'] if r['role'] == 'middle') for x in fc_items)))
put('rTwoChainRelAll', str(sum(len(x['relations']) for x in it2 if x['kind'] == 'chain')))

put('rTwoQwenTotal', str(len(mv2)))
put('rTwoQwenFormal', str(sum(1 for x in mv2 if x['use'] == 'formal')))
put('rTwoQwenCal', str(sum(1 for x in mv2 if x['use'] == 'calibration')))
put('rTwoQwenComply', str(sum(1 for x in mv2 if x['complies'])))
put('rTwoExtTotal', str(len(mext)))
put('rTwoExtComply', str(sum(1 for x in mext if x['complies'])))
put('rTwoTotalAnswers', str(len(mv2) + len(mext)))

# word counts (formal answers)
def _med_words(rows):
    return statistics.median([x['words'] for x in rows])

q_ch_p = [x for x in mv2 if x['use'] == 'formal' and x['kind'] == 'chain' and x['condition'] == 'P']
q_ch_l = [x for x in mv2 if x['use'] == 'formal' and x['kind'] == 'chain' and x['condition'] == 'L']
q_ch_f = [x for x in mv2 if x['use'] == 'formal' and x['kind'] == 'chain' and x['condition'] == 'F']
q_ch_r = [x for x in mv2 if x['use'] == 'formal' and x['kind'] == 'chain' and x['condition'] == 'R']
q_fa_p = [x for x in mv2 if x['use'] == 'formal' and x['kind'] == 'factor' and x['condition'] == 'P']
q_fa_l = [x for x in mv2 if x['use'] == 'formal' and x['kind'] == 'factor' and x['condition'] == 'L']
put('rTwoWChPqwen', f0(_med_words(q_ch_p))); put('rTwoWChLqwen', f0(_med_words(q_ch_l)))
put('rTwoWChLqwenExact', f1(_med_words(q_ch_l)))
put('rTwoWChDiffqwen', str(int(round(_med_words(q_ch_l))) - int(round(_med_words(q_ch_p)))))
put('rTwoWChFqwen', f0(_med_words(q_ch_f))); put('rTwoWChRqwen', f0(_med_words(q_ch_r)))
put('rTwoWFaPqwen', f0(_med_words(q_fa_p))); put('rTwoWFaLqwen', f0(_med_words(q_fa_l)))
put('rTwoInRangePqwen', str(sum(1 for x in mv2 if x['condition'] == 'P' and x['in_range'])))
put('rTwoInRangeLqwen', str(sum(1 for x in mv2 if x['condition'] == 'L' and x['in_range'])))

MOD_MAP = [('qwen', 'Qwen'), ('gemini38f', 'Gem'), ('gpt54', 'Gpt'), ('sonnet55', 'Son')]
for tag_m, suf in MOD_MAP[1:]:
    mp = [x for x in mext if x['model_tag'] == tag_m and x['condition'] == 'P']
    ml = [x for x in mext if x['model_tag'] == tag_m and x['condition'] == 'L']
    put('rTwoWChP' + suf, f0(_med_words(mp))); put('rTwoWChL' + suf, f0(_med_words(ml)))
    put('rTwoWChDiff' + suf, str(int(round(_med_words(ml))) - int(round(_med_words(mp)))))
    put('rTwoInRangeP' + suf, str(sum(1 for x in mp if x['in_range'])))
    put('rTwoInRangeL' + suf, str(sum(1 for x in ml if x['in_range'])))

# Q7 primary test: four models pooled
q7 = r2['Q7_four_models']
ci2('rTwoQSeven', q7['pooled_delta_t'], signed=True)
put('rTwoQSevenLossMax', '%.1f' % max(0.0, -q7['pooled_delta_t'][1]))   # the largest loss the 95% interval allows
put('rTwoQSevenBoot_ci', '[%s, %s]' % (f2(q7['pooled_delta_boot'][1]), f2(q7['pooled_delta_boot'][2])))
ci2('rTwoQSevenMid', q7['pooled_delta_middle_t'], signed=True)
put('rTwoQSevenLooItem', q7['leave_one_item_out']['lowest_lower_bound']['item'])
put('rTwoQSevenLooLo', f2(q7['leave_one_item_out']['lowest_lower_bound']['delta_t'][1]))
ci2('rTwoQSevenNoCFourteen', q7['leave_one_item_out']['per_item_dropped']['C14'], signed=True)
q7_pairs_tot = sum(len(v) for v in q7['per_item'].values())
q7_zero_n = sum(1 for v in q7['per_item'].values() for x in v.values() if abs(x) < 1e-9)
put('rTwoQSevenPairs', str(q7_pairs_tot))
put('rTwoQSevenZeroN', str(q7_zero_n))
assert q7['pooled_delta_t'][1] > -10.0 and q7['verdict']['-10.0'] == 'loss smaller than margin'
assert q7['verdict']['-5.0'] == 'loss smaller than margin' and not q7['leave_one_item_out']['verdict_changes_when_dropping']

for tag_m, suf in MOD_MAP:
    pm = q7['per_model'][tag_m]
    ci2('rTwoDelta' + suf, pm['delta_t'], signed=True)
    ci2('rTwoMid' + suf, pm['delta_middle_t'], signed=True)
    rel = pm['relocation']
    put('rTwoRelocK' + suf, str(rel['moved_into_one_item']))
    put('rTwoRelocN' + suf, str(rel['written_in_both']))
    ci('rTwoReloc' + suf, rel['share_wilson'])

# Q1 Qwen secondary
q1 = r2['Q1_chain_coverage']['main']
ci2('rTwoQOne', q1['delta_t'], signed=True)
put('rTwoQOneBoot_ci', '[%s, %s]' % (f2(q1['delta_boot'][1]), f2(q1['delta_boot'][2])))
ci2('rTwoQOneMid', q1['delta_middle_t'], signed=True)
q1_pq = q1['per_question']
put('rTwoQOneMeanP', f1(sum(v['P'] for v in q1_pq.values()) / len(q1_pq)))
put('rTwoQOneMeanL', f1(sum(v['L'] for v in q1_pq.values()) / len(q1_pq)))
put('rTwoQOneNonZeroN', str(sum(1 for v in q1_pq.values() if abs(v['delta']) > 1e-9)))
ci2('rTwoQOneMech', q1['by_subtype']['mechanism'], signed=True)
ci2('rTwoQOneProc', q1['by_subtype']['procedure'], signed=True)
ci2('rTwoQOneNoCTwelve', q1['without_C12'], signed=True)
ci2('rTwoQOneNoCNineTwelve', q1['without_C09_C12'], signed=True)
ci2('rTwoQOneNoCFourteen', q1['leave_one_item_out']['per_item_dropped']['C14'], signed=True)
put('rTwoQOneLooItem', q1['leave_one_item_out']['lowest_lower_bound']['item'])
put('rTwoQOneLooLo', f2(q1['leave_one_item_out']['lowest_lower_bound']['delta_t'][1]))
assert q1['delta_t'][1] > 0 and not q1['leave_one_item_out']['verdict_changes_when_dropping']
# "the point estimate stays positive throughout, but the interval includes zero within either subtype, for middle links,
# and when any one of <items> is dropped; every lower bound stays above the -5-point margin"
_q1loo = q1['leave_one_item_out']['per_item_dropped']
_q1all = [q1['by_subtype']['mechanism'], q1['by_subtype']['procedure'], q1['without_C12'], q1['without_C09_C12']] + list(_q1loo.values())
assert all(v[0] > 0 for v in _q1all), '"the point estimate stays positive"'
assert q1['by_subtype']['mechanism'][1] < 0 and q1['by_subtype']['procedure'][1] < 0 and q1['delta_middle_t'][1] < 0
assert min(v[1] for v in _q1all) > -5, '"every lower bound stays above the -5-point margin"'
_q1zero = sorted(k for k, v in _q1loo.items() if v[1] <= 0)
assert q1['leave_one_item_out']['lowest_lower_bound']['item'] in _q1zero and len(_q1zero) >= 2
put('rTwoQOneLooZeroItems', ', '.join(_q1zero[:-1]) + ', or ' + _q1zero[-1])

# Q2 strict relocation (Qwen)
q2 = r2['Q2_relocation']
put('rTwoQTwoBoth', str(q2['written_in_both'])); put('rTwoQTwoMoved', str(q2['moved_into_one_item']))
ci('rTwoQTwo', q2['share_wilson'])
put('rTwoQTwoBoot_ci', '[%s, %s]' % (f1(q2['share_boot'][1]), f1(q2['share_boot'][2])))
for cond in ('P', 'L'):
    for sp, sk in (('sentence', 'Sent'), ('block', 'Block'), ('across', 'Across')):
        put('rTwoSpan%s%s' % (cond, sk), str(q2['span_distribution'][cond][sp]))
assert q2['share_wilson'][0] < 25.0, '"strict Q2 is low (18.1%)"'
# The scorer's span_distribution counts every relation written in P, or in L. On the Q2 base (written in both) the
# P counts coincide with it (every relation written in P is also written in L), the L counts do not: use the paired
# transition table for the same relations.
trq = r2d['span_transition_qwen']; SPK = (('sentence', 'S'), ('block', 'B'), ('across', 'A'))
assert trq['n'] == q2['written_in_both']
put('rTwoTrN', str(trq['n']))
for a, ka in SPK:
    for b_, kb in SPK:
        put('rTwoTr%s%s' % (ka, kb), str(trq['cells']['%s>%s' % (a, b_)]))
for a, ka in SPK:
    assert sum(trq['cells']['%s>%s' % (a, b_)] for b_, _ in SPK) == q2['span_distribution']['P'][a]
for b_, kb, name in (('sentence', 'S', 'Sent'), ('block', 'B', 'Block'), ('across', 'A', 'Across')):
    put('rTwoSpanL%sCo' % name, str(sum(trq['cells']['%s>%s' % (a, b_)] for a, _ in SPK)))
# every relation that crosses sentences in prose (within or across paragraphs), and where it goes in the list
put('rTwoTrXN', str(sum(trq['cells']['%s>%s' % (a, b_)] for a in ('block', 'across') for b_, _ in SPK)))
for b_, kb in SPK:
    put('rTwoTrX%s' % kb, str(sum(trq['cells']['%s>%s' % (a, b_)] for a in ('block', 'across'))))
# the same pairing for every model and pooled (span_transition_by_model): the pooled 3x3 table (Table r2trans), and for
# the relations that cross sentences in prose, where each model's lists put them
tb = r2d['span_transition_by_model']
assert tb['qwen']['cells'] == trq['cells']
t4 = tb['four_models']
put('rTwoTrFourN', str(t4['n']))
for a, ka in SPK:
    for b_, kb in SPK:
        put('rTwoTrFour%s%s' % (ka, kb), str(t4['cells']['%s>%s' % (a, b_)]))
for (a, _), name in zip(SPK, ('Sent', 'Block', 'Across')):
    put('rTwoSpanFourP' + name, str(sum(t4['cells']['%s>%s' % (a, b_)] for b_, _ in SPK)))
    put('rTwoSpanFourL' + name, str(sum(t4['cells']['%s>%s' % (a_, a)] for a_, _ in SPK)))
xshare = {}
for tag_m, suf in MOD_MAP + [('four_models', 'All')]:
    d = tb[tag_m]['in_L']; nx = tb[tag_m]['P_cross_sentence']
    assert nx == d['sentence'] + d['block'] + d['across']
    put('rTwoXN' + suf, str(nx))
    for k, kk in (('sentence', 'S'), ('block', 'B'), ('across', 'A')):
        put('rTwoX%s%s' % (kk, suf), str(d[k]))
        put('rTwoX%sShare%s' % (kk, suf), f1(100.0 * d[k] / nx))
    put('rTwoXBItem' + suf, str(d['block_list_item']))
    xshare[tag_m] = d['across'] / nx
dx = t4['in_L']
put('rTwoXKeptShareAll', f1(100.0 * (dx['sentence'] + dx['block']) / t4['P_cross_sentence']))
put('rTwoXKeptAll', str(dx['sentence'] + dx['block']))
# the same relations (stated in both formats) counted on sentence boundaries in both: paired, like for like
put('rTwoCoXPShare', f1(100.0 * t4['P_cross_sentence'] / t4['n']))
_colx = sum(t4['cells']['%s>%s' % (a, b_)] for a, _ in SPK for b_ in ('block', 'across'))
put('rTwoCoXL', str(_colx)); put('rTwoCoXLShare', f1(100.0 * _colx / t4['n']))
assert _colx < t4['P_cross_sentence'] and (t4['P_cross_sentence'] - _colx) / t4['n'] < 0.05, \
    '"lists spread links over sentences about as often as prose does"'
assert (dx['sentence'] + dx['block']) / t4['P_cross_sentence'] > 0.5, '"most of them stay inside one block"'
assert all((tb[m]['in_L']['sentence'] + tb[m]['in_L']['block']) / tb[m]['P_cross_sentence'] > 0.5 for m, _ in MOD_MAP), \
    '"every model keeps most of them there"'
# C14 pairs links of different pathways for Qwen and GPT-5.4 (route notes); the pairing without those two answers
sr = r2d['span_transition_c14_same_route']
put('rTwoXSameRouteN', str(sr['P_cross_sentence']))
for k, kk in (('sentence', 'S'), ('block', 'B'), ('across', 'A')):
    put('rTwoXSameRoute%sShare' % kk, f1(100.0 * sr['in_L'][k] / sr['P_cross_sentence']))
    assert abs(100.0 * sr['in_L'][k] / sr['P_cross_sentence'] - 100.0 * dx[k] / t4['P_cross_sentence']) < 1.5, '"changes little"'
q2q = sr['strict_Q2']['qwen']
put('rTwoQTwoSameRouteK', str(q2q['moved'])); put('rTwoQTwoSameRouteN', str(q2q['both']))
put('rTwoQTwoSameRoute', f1(100.0 * q2q['moved'] / q2q['both']))
assert [N['rTwoX%sQwen' % k] for k in 'NSBA'] == [N['rTwoTrX%s' % k] for k in 'NSBA']
assert dx['across'] < dx['sentence'] + dx['block'], '"only a minority end up across items"'
assert dx['block_list_item'] >= dx['sentence'], '"at least as often several sentences of one item as one sentence"'
assert min(xshare, key=xshare.get) == 'qwen' and max(xshare, key=xshare.get) == 'sonnet55', '"from Qwen to Sonnet"'

# Joints and format-only counterfactual (descriptive, coverage_r2_final_descriptives.json)
jn = r2d['joints']
for tag_m, suf in MOD_MAP + [('four_models', 'All')]:
    jm = jn[tag_m]
    # "inside 1 item" (rTwoInsideL) is the strict reading: no block crossed AND the block is a list item by its layout
    # label; rTwoInBlockL is the looser "no block crossed" (a few such relations sit in a lead-in or a paragraph)
    for jk, pre in (('P_crossing_sentence_joints', 'rTwoJointP'),
                    ('L_crossing_item_joints', 'rTwoJointL'),
                    ('L_inside_list_item', 'rTwoInsideL'),
                    ('L_inside_one_block', 'rTwoInBlockL'),
                    ('L_crossing_sentences', 'rTwoCrossSentL')):
        put(pre + suf, f1(jm[jk]['share']))
        put(pre + suf + '_ci', '[%s, %s]' % (f1(jm[jk]['boot'][0]), f1(jm[jk]['boot'][1])))
        put(pre + 'K' + suf, str(jm[jk]['k']))
        put(pre + 'N' + suf, str(jm[jk]['n']))
assert jn['four_models']['P_crossing_sentence_joints']['share'] > 50
assert jn['four_models']['L_inside_list_item']['share'] > 70
lw = r2d['L_within_block_layout']
assert lw['list_item'] == jn['four_models']['L_inside_list_item']['k']
assert lw['list_item'] + lw['other'] == jn['four_models']['L_inside_one_block']['k']
put('rTwoOtherBlockKAll', str(lw['other']))
# relations that cross a block in list answers: between two list items, or between the lead-in and an item
lx = r2d['L_across_block_layout']
assert lx['between_list_items'] + lx.get('other', 0) == jn['four_models']['L_crossing_item_joints']['k']
put('rTwoAcrossItemsK', str(lx['between_list_items'])); put('rTwoAcrossLeadK', str(lx.get('other', 0)))
# J (Eq. 7) against the joints of Eq. (1): J also counts the lead-in-to-item crossings and misses multi-sentence relations
# inside a list answer's lead-in or other prose paragraph
e1 = r2d['L_eq1_joints']
assert e1['n'] == jn['four_models']['L_crossing_item_joints']['n']
assert (e1['across_between_items'], e1['across_other']) == (lx['between_list_items'], lx.get('other', 0))
put('rTwoBlockLeadK', _num_words[e1['block_in_prose_paragraph']])
assert e1['block_in_prose_paragraph'] == 1, '"the one multi-sentence relation inside a lead-in paragraph" (singular)'
put('rTwoJointLEqOneK', str(e1['crossing_eq1_joints']))
put('rTwoJointLEqOne', f1(100.0 * e1['crossing_eq1_joints'] / e1['n']))
assert abs(e1['crossing_eq1_joints'] - jn['four_models']['L_crossing_item_joints']['k']) <= 2, '"differ by at most a couple"'
put('rTwoOtherBlockLAll', f1(100.0 * lw['other'] / jn['four_models']['L_inside_one_block']['n']))
nc = r2d['joints_without_qwen_C14L']
put('rTwoNoCFourteenJointLAll', f1(nc['four_models']['L_crossing_item_joints']['share']))
put('rTwoNoCFourteenInsideLAll', f1(nc['four_models']['L_inside_list_item']['share']))
put('rTwoNoCFourteenJointLQwen', f1(nc['qwen']['L_crossing_item_joints']['share']))
put('rTwoNoCFourteenInsideLQwen', f1(nc['qwen']['L_inside_list_item']['share']))
for tag_m, _ in MOD_MAP:
    assert jn[tag_m]['P_crossing_sentence_joints']['share'] > jn[tag_m]['L_crossing_item_joints']['share']
# on the prose unit (any sentence boundary), lists and prose differ little: "about as many links over several sentences"
jc = jn['four_models']['L_crossing_sentences']; jp4 = jn['four_models']['P_crossing_sentence_joints']
assert abs(jc['share'] - jp4['share']) < 5.0 and jc['boot'][0] < jp4['share'] < jc['boot'][1]
jcs = {m: jn[m]['L_crossing_sentences']['share'] for m, _ in MOD_MAP}
assert min(jcs, key=jcs.get) == 'qwen' and max(jcs, key=jcs.get) == 'sonnet55', '"per model, Qwen to Sonnet"'
# Q5 text: the other three models' natural lists cross blocks more often than Qwen's, from Gemini to Sonnet
jl3 = {m: jn[m]['L_crossing_item_joints']['share'] for m in ('gemini38f', 'gpt54', 'sonnet55')}
assert jn['qwen']['L_crossing_item_joints']['share'] < min(jl3.values())
assert min(jl3, key=jl3.get) == 'gemini38f' and max(jl3, key=jl3.get) == 'sonnet55'

# Pooled raw written relation share (ceiling check across 4 models * 93 = 372)
tot_req_four = 4 * sum(len(x['relations']) for x in fc_items)
put('rTwoTotReqFour', str(tot_req_four))
put('rTwoPoolWrittenP', f1(100.0 * jn['four_models']['P_crossing_sentence_joints']['n'] / tot_req_four))
put('rTwoPoolWrittenL', f1(100.0 * jn['four_models']['L_crossing_item_joints']['n'] / tot_req_four))

# format-only counterfactual on one paired set: the links written in both R and L (all also written in P), so every
# condition's share has the same links in its base (the per-condition bases differ only for F, which may omit some)
cf = r2d['qwen_original12_across_paired']
assert cf['R']['n'] == cf['L']['n'] == r2d['rewrite_vs_list_paired']['links']
for cond in ('P', 'L', 'F', 'R'):
    put('rTwoCf' + cond, f1(cf[cond]['share']))
    put('rTwoCf' + cond + '_ci', '[%s, %s]' % (f1(cf[cond]['boot'][0]), f1(cf[cond]['boot'][1])))
    put('rTwoCfK' + cond, str(cf[cond]['k']))
    put('rTwoCfN' + cond, str(cf[cond]['n']))
put('rTwoCfRatioRL', f1(cf['R']['share'] / cf['L']['share']))
assert cf['R']['boot'][0] > cf['L']['boot'][1], '"R cuts far more relations across blocks than natural L"'
# R against the natural list on the same links (written in both), paired
rl = r2d['rewrite_vs_list_paired']
for k, name in (('links', 'Links'), ('across_R', 'AcrossR'), ('across_L', 'AcrossL'), ('R_only', 'ROnly'),
                ('L_only', 'LOnly'), ('items', 'Items'), ('items_R_higher', 'ItemsR'), ('items_L_higher', 'ItemsL')):
    put('rTwoRL' + name, str(rl[k]))
put('rTwoRLp', '%.4f' % rl['mcnemar_exact_p'] if rl['mcnemar_exact_p'] >= 0.0001 else '$<$0.0001')
ci1s('rTwoRLDiff', rl['per_item_difference_t'])
assert rl['R_only'] > rl['L_only'] and rl['items_L_higher'] == 0

# How Qwen's format-only rewrites segment the prose (analysis_pivot/scripts/rewrite_segmentation.py qwen)
rsq = load('rewrite_segmentation.json')['qwen_study2_R']
put('rTwoRSegOne', str(rsq['one_sentence_per_bullet'])); put('rTwoRSegN', str(rsq['answers']))
put('rTwoRSents', str(rsq['p_sentences'])); put('rTwoRBullets', str(rsq['bullets']))
put('rTwoRVerbatim', f0(100.0 * rsq['verbatim'] / rsq['p_sentences']))
put('rTwoRNearVerbatim', f0(100.0 * rsq['near_verbatim'] / rsq['p_sentences']))
put('rTwoRMultiP', str(rsq['P_multi'])); put('rTwoRMultiAcross', str(rsq['P_multi_to_R_across']))
put('rTwoRIff', str(rsq['R_across_iff_P_multi']))
pv = rsq['projection_validation']
put('rTwoRProjAgree', str(pv['agree'])); put('rTwoRProjN', str(pv['projected']))
put('rTwoRProjNone', str(sum(v for k, v in pv['cells'].items() if k.startswith('none'))))
assert rsq['links_written_R_and_L'] == rl['links'], 'same 42 links as the R vs L comparison'
assert rsq['P_multi_to_R_across'] == rl['across_R'], '"every link that spans items in R spans sentences in P"'
assert rsq['one_sentence_per_bullet'] >= rsq['answers'] - 1, '"all but one rewrite put one sentence per bullet"'
assert pv['agree'] == pv['projected'], '"the projection agrees with the human R labels on every projectable link"'
ev = rsq['exploratory_location_validation']
put('rTwoRXAgree', str(ev['agree'])); put('rTwoRXN', str(ev['located']))
assert ev['agree'] == ev['located']

# P1: format-only rewrites by more rewriters (rewrite_segmentation.py score); strict = pre-registered projection,
# X = content-word location added after the pre-registration (reported apart)
rw = load('rewrite_segmentation.json')['rewrites']
TAGS = (('qwen', 'Qwen'), ('gemini38f', 'Gem'), ('gpt54', 'Gpt'), ('sonnet55', 'Son'))
for cond, pre in (('R-self', 'pOneR'), ('B-gpt4o', 'pOneB')):
    res = rw[cond]; pb = res['pooled_by_question']
    put(pre + 'N', str(sum(v['rewrites'] for v in res['by_model'].values())))
    put(pre + 'OneBullet', str(sum(v['one_sentence_per_bullet'] for v in res['by_model'].values())))
    put(pre + 'Bps', '%.2f' % (sum(v['bullets'] for v in res['by_model'].values()) / sum(v['p_sentences'] for v in res['by_model'].values())))
    put(pre + 'Headings', str(sum(v['with_headings'] for v in res['by_model'].values())))
    put(pre + 'Nested', str(sum(v['with_nested'] for v in res['by_model'].values())))
    for kind, suf in (('strict', ''), ('exploratory', 'X')):
        q = pb[kind]
        put(pre + suf + 'Across', f1(q['across_rewrite']['share'])); put(pre + suf + 'Across_ci', '[%s, %s]' % tuple(f1(x) for x in q['across_rewrite']['boot']))
        put(pre + suf + 'L', f1(q['across_L']['share'])); put(pre + suf + 'L_ci', '[%s, %s]' % tuple(f1(x) for x in q['across_L']['boot']))
        put(pre + suf + 'Links', str(q['across_rewrite']['n']))
        ci1s(pre + suf + 'Diff', q['per_item_difference_t'])
        assert q['per_item_difference_t'][1] > 0, '%s %s: "rewrites place more links across items than natural lists"' % (cond, kind)
    put(pre + 'Unproj', str(sum(v['unprojected'] for v in res['by_model'].values())))
    put(pre + 'XUnres', str(sum(v['exploratory_split_aware']['unresolved'] for v in res['by_model'].values())))
    put(pre + 'XSplit', str(sum(v['exploratory_split_aware']['split_single_sentence'] for v in res['by_model'].values())))
    for m, t in TAGS:
        v = res['by_model'][m]; e = v['exploratory_split_aware']
        put(pre + 'One' + t, str(v['one_sentence_per_bullet'])); put(pre + 'Bps' + t, '%.2f' % (v['bullets'] / v['p_sentences']))
        ci1s(pre + 'Diff' + t, v['per_item_difference_t']); ci1s(pre + 'XDiff' + t, e['per_item_difference_t'])
        put(pre + 'Across' + t, f1(v['across_rewrite']['share'])); put(pre + 'L' + t, f1(v['across_L']['share']))
        put(pre + 'XAcross' + t, f1(e['across_rewrite']['share'])); put(pre + 'XL' + t, f1(e['across_L']['share']))
        put(pre + 'Unproj' + t, str(v['unprojected'])); put(pre + 'Links' + t, str(v['links']))
        assert e['per_item_difference_t'][0] > 0, '%s %s: exploratory difference positive for every model' % (cond, m)
put('pOneRPerRewriter', '24')
for cond in ('R-self', 'B-gpt4o'):
    q = rw[cond]['pooled_by_question']['exploratory']
    assert 45 <= q['across_rewrite']['share'] <= 60, '"about half of the links across bullets"'
    assert 18 <= q['across_L']['share'] <= 25, '"about a fifth in natural lists"'

# Study 3 materials (study3_pairs.py build / locsummary)
s3m = load('study3_versions_manifest.json'); s3s = s3m['summary']; s3l = load('study3_location_summary.json')
put('sThreeAnswersAll', str(s3l['answers'])); put('sThreeWritten', str(s3l['written'])); put('sThreeLocated', str(s3l['located']))
put('sThreeN', str(s3s['n_answers']))
put('sThreeExclLost', str(sum(1 for v in s3s['excluded'].values() if v.startswith('unlocated'))))
put('sThreeExclNone', str(sum(1 for v in s3s['excluded'].values() if v.startswith('no multi'))))
put('sThreeMulti', str(s3s['multi_links_total'])); put('sThreeCut', str(s3s['dose_Gx_total'])); put('sThreeAllCut', str(s3s['dose_Gx_all_cut']))
put('sThreePrompts', str(s3s['n_prompts'])); put('sThreeSents', str(sum(a['n_sentences'] for a in s3m['answers'].values())))
assert s3l['written'] == jn['four_models']['P_crossing_sentence_joints']['n'], 'same written P links as Study 2'
assert s3s['n_answers'] + len(s3s['excluded']) == s3l['answers']

# Study 3 results (study3_analyze.py -> results/study3.json); W in percent, 50 = indifference
S3 = load('study3.json'); S3T = S3['table']
S3EV = [('judge', 'gpt54', 'JGpt', 'GPT-5.4'), ('judge', 'sonnet55', 'JSon', 'Claude Sonnet 5.5'),
        ('judge', 'gemini38f', 'JGem', 'Gemini 3.8 Flash'), ('judge', 'qwen', 'JQwen', 'Qwen3.8-27B'),
        ('judge', 'pooled', 'JPool', 'Judges, pooled'),
        ('rm', 'skywork_llama', 'RSkyL', 'Skywork-V2 Llama-8B'), ('rm', 'skywork_qwen', 'RSkyQ', 'Skywork-V2 Qwen3-8B'),
        ('rm', 'tulu3', 'RTulu', 'Tulu 3 8B RM'), ('rm', 'offsetbias', 'ROff', 'OffsetBias 8B RM'),
        ('rm', 'nemotron32', 'RNemo', 'Nemotron 32B RM'), ('rm', 'pooled', 'RPool', 'Reward models, pooled')]


def s3get(cls, ev, contrast, group='all', stat='W'):
    """[est, lo, hi] oriented as in the contrast name; 'SoverP'/'GoverP' flip PvS/PvG to the list's side."""
    if contrast in ('SoverP', 'GoverP'):
        v = S3T.get('|'.join((cls, ev, 'PvS' if contrast == 'SoverP' else 'PvG', group, stat)))
        return None if v is None else [round(100 - v[0], 1), round(100 - v[2], 1), round(100 - v[1], 1)]
    return S3T.get('|'.join((cls, ev, contrast, group, stat)))


S3C = (('GvGx', 'GGx'), ('GvM', 'GM'), ('SvG', 'SG'), ('SoverP', 'SP'), ('GoverP', 'GP'), ('GvGx-GvM', 'Place'),
       ('GoverP-SoverP', 'ListDiff'))
for cls, ev, tag, _ in S3EV:
    for c, ct in S3C:
        v = s3get(cls, ev, c)
        if v is not None:
            put('sThree%s%s' % (tag, ct), f1(v[0])); put('sThree%s%s_ci' % (tag, ct), '[%s, %s]' % (f1(v[1]), f1(v[2])))
    if cls == 'rm' and ev != 'pooled':
        v = s3get(cls, ev, 'GvGx', stat='d')
        if v is not None:
            put('sThree%sdGGx' % tag, f2(v[0])); put('sThree%sdGGx_ci' % tag, '[%s, %s]' % (f2(v[1]), f2(v[2])))
    for g, gt in (('dose1', 'DoseOne'), ('dose2', 'DoseTwo'), ('dose3+', 'DoseThree'), ('model_qwen', 'MQwen'),
                  ('model_gemini38f', 'MGem'), ('model_gpt54', 'MGpt'), ('model_sonnet55', 'MSon')):
        v = s3get(cls, ev, 'GvGx', group=g)
        if v is not None and ev == 'pooled':
            put('sThree%s%s' % (tag, gt), f1(v[0])); put('sThree%s%s_ci' % (tag, gt), '[%s, %s]' % (f1(v[1]), f1(v[2])))
for j, jd in S3['judge_diagnostics'].items():
    tag = {'gpt54': 'JGpt', 'sonnet55': 'JSon', 'gemini38f': 'JGem', 'qwen': 'JQwen'}[j]
    put('sThree%sTie' % tag, f1(jd['tie_rate'])); put('sThree%sFirst' % tag, f1(jd['first_position_wins']))
    put('sThree%sCons' % tag, f1(jd['order_consistency'])); put('sThree%sMissing' % tag, str(jd['missing_verdict']))
    put('sThree%sTieGM' % tag, f1(jd['tie_rate_by_contrast']['GvM']))
    put('sThree%sTieGGx' % tag, f1(jd['tie_rate_by_contrast']['GvGx']))
assert all(jd['tie_rate_by_contrast']['GvM'] == 100.0 for jd in S3['judge_diagnostics'].values()), \
    '"every judge called every placebo pair a tie"'
assert S3['primary']['judge']['sensitive_to_link_placement'], '"by the pre-registered rule, the judges are sensitive"'
_jind = {j: s3get('judge', j, 'GvGx') for j in ('gpt54', 'sonnet55', 'gemini38f', 'qwen')}
assert [j for j, v in _jind.items() if v[1] > 50] == ['sonnet55', 'gemini38f', 'qwen'] and _jind['gpt54'][1] < 50 < _jind['gpt54'][2], \
    '"three of the four individually; GPT-5.4 is not"'
_dose = [s3get('judge', 'pooled', 'GvGx', group=g)[0] for g in ('dose1', 'dose2', 'dose3+')]
assert _dose[0] < _dose[1] < _dose[2], '"the preference grows with the number of links cut"'
_jm = {m: s3get('judge', 'pooled', 'GvGx', group='model_' + m)[0] for m in ('qwen', 'gemini38f', 'gpt54', 'sonnet55')}
assert min(_jm.values()) > 50 and min(_jm, key=_jm.get) == 'qwen' and max(_jm, key=_jm.get) == 'sonnet55', \
    '"above 50 for the answers of each model, from Qwen\'s to Claude Sonnet\'s"'
assert s3get('judge', 'pooled', 'SvG')[1] > 50 and s3get('judge', 'gemini38f', 'SvG')[2] < 50, \
    '"judges preferred S to G, except Gemini"'
assert s3get('judge', 'pooled', 'SoverP')[2] < 50 and s3get('judge', 'pooled', 'GoverP')[2] < 50, '"the prose beat both lists"'
put('sThreeDoseOneN', str(S3['dose_groups']['dose1'])); put('sThreeDoseTwoN', str(S3['dose_groups']['dose2']))
put('sThreeDoseThreeN', str(S3['dose_groups']['dose3+']))
put('sThreeNJudges', str(len(S3['judges']))); put('sThreeNRMs', str(len(S3['reward_models'])))
# reward-model counts used in the text (computed, never typed)
_rms = [r for r in ('skywork_llama', 'skywork_qwen', 'tulu3', 'offsetbias', 'nemotron32') if r in S3['reward_models']]
_rm_place = [r for r in _rms if s3get('rm', r, 'GvGx')[1] > 50 or s3get('rm', r, 'GvGx')[2] < 50]
_rm_placebo = [r for r in _rms if s3get('rm', r, 'GvM')[1] > 50 or s3get('rm', r, 'GvM')[2] < 50]
_rm_prose = [r for r in _rms if s3get('rm', r, 'PvS')[1] > 50 and s3get('rm', r, 'PvG')[1] > 50]
put('sThreeRMPlaceN', _num_words[len(_rm_place)]); put('sThreeRMPlaceboN', _num_words[len(_rm_placebo)])
put('sThreeRMProseN', _num_words[len(_rm_prose)]); put('sThreeNRMsWord', _num_words[len(_rms)])
_dabs = max(abs(s3get('rm', r, 'GvGx', stat='d')[0]) for r in _rms)          # point estimates
put('sThreeRMdMax', '%.2f' % _dabs)
RM_NAME = {'skywork_llama': 'Skywork-V2 on Llama-3.1-8B', 'skywork_qwen': 'Skywork-V2 on Qwen3-8B', 'tulu3': 'Tulu~3',
           'offsetbias': 'OffsetBias', 'nemotron32': 'Nemotron-32B'}


def _names(keys):
    n = [RM_NAME[k] for k in keys]
    return n[0] if len(n) == 1 else ', '.join(n[:-1]) + (',' if len(n) > 2 else '') + ' and ' + n[-1]


assert _rm_place and all(s3get('rm', r, 'GvGx')[1] > 50 for r in _rm_place), '"the sensitive reward models prefer G"'
put('sThreeRMPlaceNames', _names(_rm_place))
put('sThreeRMPlaceVals', ' and '.join('%s\\%%' % f1(s3get('rm', r, 'GvGx')[0]) for r in _rm_place))
_dpl = max(abs(s3get('rm', r, 'GvM', stat='d')[0]) for r in _rms)
put('sThreeRMdPlaceboMax', '%.2f' % _dpl)
assert _dpl > _dabs, '"the marker moves them more than link placement does"'
_rm_other = [r for r in _rms if r not in _rm_place]
assert _rm_other and all(s3get('rm', r, 'GvGx')[0] < 50 for r in _rm_other), '"the others lean, if anything, toward Gx"'
put('sThreeRMOtherN', _num_words[len(_rm_other)])
_wgg = {r: s3get('rm', r, 'GvGx')[0] for r in _rms}
put('sThreeRMMinW', f1(min(_wgg.values()))); put('sThreeRMMaxW', f1(max(_wgg.values())))
assert max(_wgg, key=_wgg.get) == 'offsetbias', '"OffsetBias ranks G above Gx most often"'

# Study 3 spot check (study3_spotcheck.py -> results/study3_spotcheck.json) and the run without the queried answers
SC = load('study3_spotcheck.json'); SCR = load('study3_spotcheck_robust.json')
assert SC['construction_errors'] == 0 and not SC['versions_rebuilt'] and SC['versions_sha256'] == s3m['sha256'], \
    '"no construction error; the versions were not rebuilt"'
assert SC['problems_check1_sentences'] == 0 and SC['problems_check3_boundaries'] == 0, '"no cut or joined sentence, no boundary off"'
assert all(q['check'] == 2 for q in SC['queries']), '"every query concerned which sentences a link points to"'
_sc_q = [q['answer'] for q in SC['queries']]
assert sorted(SCR['excluded']) == sorted(_sc_q) and SCR['answers'] == s3s['n_answers'] - len(_sc_q)
put('sThreeSpotN', str(SC['n_sampled'])); put('sThreeSpotQ', _num_words[len(_sc_q)]); put('sThreeSpotQLinks', _num_words[SC['n_links_queried']])
put('sThreeSpotChange', _num_words[sum(q['queried_reading_would_change_G_or_Gx'] for q in SC['queries'])])
put('sThreeRobN', str(SCR['answers']))
for cls, tag in (('judge', 'J'), ('rm', 'R')):
    v = SCR['table']['%s|pooled|GvGx|all|W' % cls]
    put('sThreeRob%sPool' % tag, f1(v[0])); put('sThreeRob%sPool_ci' % tag, '[%s, %s]' % (f1(v[1]), f1(v[2])))
    assert SCR['primary'][cls]['sensitive_to_link_placement'] == S3['primary'][cls]['sensitive_to_link_placement'], \
        '"both verdicts stand without the queried answers"'
put('sThreeRMOtherLo', f1(min(s3get('rm', r, 'GvGx')[0] for r in _rm_other)))
put('sThreeRMOtherHi', f1(max(s3get('rm', r, 'GvGx')[0] for r in _rm_other)))
_dash = [r for r in _rm_placebo if s3get('rm', r, 'GvM')[1] > 50]      # prefer the dash (G) to the asterisk (M)
_star = [r for r in _rm_placebo if s3get('rm', r, 'GvM')[2] < 50]
assert _dash and _star, '"in opposite directions"'
put('sThreeRMDashNames', _names(_dash)); put('sThreeRMStarN', _num_words[len(_star)])
assert not S3['primary']['rm']['sensitive_to_link_placement'], '"the reward models are not sensitive as a class, by the pre-registered rule"'
assert all(abs(s3get('rm', r, 'GvM', stat='d')[0]) + 0.005 >= abs(s3get('rm', r, 'GvGx', stat='d')[0]) for r in _rm_placebo), \
    '"the bullet marker moves them at least as much as link placement"'
assert len(_rm_placebo) > len(_rms) / 2, '"most of them separate G from its placebo twin"'
assert abs(s3get('rm', 'pooled', 'GvM')[0] - 50) > abs(s3get('rm', 'pooled', 'GvGx')[0] - 50), \
    '"pooled, they separate a version from its placebo twin more clearly than from its link-cutting twin"'
print('reward models scored:', _rms, '| placement sensitive:', _rm_place, '| placebo:', _rm_placebo, '| prose over both lists:', _rm_prose)

# Study 2 evidence-quote language (evidence_language.py -> results/study2_evidence_language.json)
EVL = load('study2_evidence_language.json')
assert EVL['annotator1']['chinese'] == 0, '"annotator 1 quoted the English text for all of their evidence"'
put('rTwoEvOneN', str(EVL['annotator1']['quotes'])); put('rTwoEvTwoN', str(EVL['annotator2']['quotes']))
put('rTwoEvTwoZh', str(EVL['annotator2']['chinese'])); put('rTwoEvTwoZhShare', f1(EVL['annotator2']['share_chinese']))

# Study 3 post hoc analyses requested in review (study3_posthoc.py -> results/study3_posthoc.json); not pre-registered
PH = load('study3_posthoc.json'); PHT = PH['table']; PHO = PH['openers']
for cls in ('judge', 'rm'):
    for c in ('GvGx', 'GvM'):
        assert abs(PHT['%s|pooled|%s|all' % (cls, c)][0] - s3get(cls, 'pooled', c)[0]) < 0.06, 'post hoc script reproduces study3.json'
_jr = PHT['judge-rm|GvGx|all']
ci1s('sThreeJRDiff', _jr); put('sThreeJRDiffAbs', f1(abs(_jr[0])))
assert _jr[0] > 0 and _jr[1] < 0 < _jr[2], '"the judges\' pooled win rate is higher, but the paired interval includes zero"'
put('sThreeOpenG', f1(PHO['share_G'])); put('sThreeOpenGx', f1(PHO['share_Gx']))
put('sThreeOpenCut', f1(PHO['share_gx_cut_starts'])); put('sThreeOpenOther', f1(PHO['share_gx_other_starts']))
put('sThreeOpenStarts', str(PHO['bullet_starts_each']))
put('sThreeOpenAnaph', ', '.join(PH['opener_lists']['anaphoric'])); put('sThreeOpenNConn', str(len(PH['opener_lists']['connective'])))
put('sThreeOpenConnEx', ', '.join(PH['opener_lists']['connective'][:6]))
put('sThreeOpenNoMoreN', str(PHO['answers_gx_no_more'])); put('sThreeOpenFewerN', str(PHO['answers_gx_fewer']))
put('sThreeOpenMoreN', str(PHO['answers_gx_more']))
assert PHO['share_Gx'] > PHO['share_G'] and PHO['share_gx_cut_starts'] > PHO['share_gx_other_starts'], \
    '"Gx starts more bullets with a backward-pointing word, mostly where it cuts a link"'
assert PHO['answers_gx_no_more'] + PHO['answers_gx_more'] == s3s['n_answers']
for g, tag in (('gx_no_more_openers', 'NoMore'), ('gx_more_openers', 'More')):
    ci('sThreeOpen%sJ' % tag, PHT['judge|pooled|GvGx|%s' % g]); ci('sThreeOpen%sR' % tag, PHT['rm|pooled|GvGx|%s' % g])
assert PHT['judge|pooled|GvGx|gx_no_more_openers'][1] > 50, '"where Gx adds no such opener, the judges still prefer G"'
assert PHT['judge|pooled|GvGx|gx_more_openers'][0] > PHT['judge|pooled|GvGx|gx_no_more_openers'][0], \
    '"the preference is larger where Gx adds such openers"'
assert PHT['rm|pooled|GvGx|gx_no_more_openers'][1] < 50 < PHT['rm|pooled|GvGx|gx_no_more_openers'][2]

# Table 14 denominators: links stated in both P and L, and how many each method places
for cond, pre in (('R-self', 'pOneR'), ('B-gpt4o', 'pOneB')):
    res = rw[cond]; pb = res['pooled_by_question']; tot_all = 0
    for m, t in TAGS:
        v = res['by_model'][m]; tot = v['links'] + v['unprojected']; tot_all += tot
        put(pre + 'Total' + t, str(tot)); put(pre + 'XPlaced' + t, str(v['exploratory_split_aware']['resolved']))
        e = v['exploratory_split_aware']
        assert e['resolved'] + e['split_single_sentence'] + e['unresolved'] == tot, (cond, m)
    put(pre + 'Total', str(tot_all)); put(pre + 'XPlaced', str(pb['exploratory']['across_rewrite']['n']))
    assert pb['strict']['across_rewrite']['n'] == sum(v['links'] for v in res['by_model'].values())
    assert pb['exploratory']['across_rewrite']['n'] == sum(v['exploratory_split_aware']['resolved'] for v in res['by_model'].values())
assert N['pOneRTotal'] == N['pOneBTotal'], 'both rewriters start from the same links'
# Worst-case bounds over all links stated in both P and L: the links a method does not place take the most extreme status
# in the rewrite (all inside one block, or all across blocks), against the natural list's status on every link
_bounds = {}
for cond, pre in (('R-self', 'pOneR'), ('B-gpt4o', 'pOneB')):
    bm = rw[cond]['by_model']
    tot = sum(sum(v['exploratory_split_aware']['cells'].values()) for v in bm.values())
    assert str(tot) == N[pre + 'Total']
    l_all = sum(n for v in bm.values() for k, n in v['exploratory_split_aware']['cells'].items() if k.endswith('L across'))
    assert str(l_all) == N['rTwoSpanFourLAcross'], 'natural lists: the human span labels of the same links'
    for suf, k_r, n_p in (('', sum(v['across_rewrite']['k'] for v in bm.values()), sum(v['links'] for v in bm.values())),
                          ('X', sum(v['exploratory_split_aware']['across'] for v in bm.values()),
                           sum(v['exploratory_split_aware']['resolved'] for v in bm.values()))):
        lo, hi = 100.0 * (k_r - l_all) / tot, 100.0 * (k_r + tot - n_p - l_all) / tot
        put(pre + suf + 'BoundLo', sf1(lo)); put(pre + suf + 'BoundHi', sf1(hi)); put(pre + suf + 'Left', str(tot - n_p))
        _bounds[pre + suf] = (lo, hi)
put('pOneLAllAcrossK', str(l_all)); put('pOneLAllAcross', f1(100.0 * l_all / tot))
assert _bounds['pOneR'][0] > 0 and _bounds['pOneRX'][0] > 0, '"self-rewrites: positive however the unplaced links fall"'
assert _bounds['pOneB'][0] < 0 < _bounds['pOneB'][1], '"preregistered GPT-4o projection: the bounds include zero"'
assert _bounds['pOneBX'][0] > 0, '"content-word location: positive however the remaining GPT-4o links fall"'
assert rw['B-gpt4o']['pooled_by_question']['strict']['across_L']['share'] < 100.0 * l_all / tot, \
    '"the placed subset is selective: natural lists put fewer of these links across blocks than of all links"'
_bl = {m: rw['B-gpt4o']['by_model'][m]['links'] for m, _ in TAGS}
put('pOneBLinksMin', _num_words.get(min(_bl.values()), str(min(_bl.values()))))
assert min(_bl, key=_bl.get) == 'sonnet55', '"the smallest cell: GPT-4o rewrites of Claude Sonnet\'s answers"'
assert all(rw['R-self']['by_model'][m]['per_item_difference_t'][0] > 0 for m, _ in TAGS), '"positive for all four"'
for cond in ('R-self', 'B-gpt4o'):
    for kind in ('strict', 'exploratory'):
        q = rw[cond]['pooled_by_question'][kind]
        assert q['across_rewrite']['share'] > 2 * q['across_L']['share'], '"more than twice the share in natural lists"'
    unp = sum(v['unprojected'] for v in rw[cond]['by_model'].values())
    left = sum(v['exploratory_split_aware']['unresolved'] + v['exploratory_split_aware']['split_single_sentence']
               for v in rw[cond]['by_model'].values())
    assert left < unp / 2, '"the content-word location places most of the remaining links"'
strict_r_pass = [m for m, _ in TAGS if rw['R-self']['by_model'][m]['per_item_difference_t'][1] > 0]
put('pOneRStrictPass', _num_words[len(strict_r_pass)])
assert strict_r_pass == ['qwen', 'gemini38f', 'gpt54'], '"three of the four models replicate under the pre-registered projection; Sonnet does not"'
assert all(rw['R-self']['by_model'][m]['exploratory_split_aware']['per_item_difference_t'][1] > 0 for m, _ in TAGS), \
    '"under the content-word location every model replicates"'
assert rw['B-gpt4o']['by_model']['sonnet55']['exploratory_split_aware']['per_item_difference_t'][1] < 0 < \
    rw['B-gpt4o']['by_model']['qwen']['exploratory_split_aware']['per_item_difference_t'][1], \
    '"GPT-4o rewrites: positive for every source model, with the interval for Sonnet\'s answers touching zero"'

# Factor elaboration (Qwen 12 items)
fe = r2['factor_elaboration']; fc = r2d['factor_counts']
put('rTwoFacMeanNP', f2(fc['mean_N']['P'])); put('rTwoFacMeanNL', f2(fc['mean_N']['L']))
ci2('rTwoFacDeltaN', fc['delta_N_t'], signed=True)
put('rTwoFacMeanEP', f2(fc['mean_E']['P'])); put('rTwoFacMeanEL', f2(fc['mean_E']['L']))
put('rTwoFacDeltaE', sf2(fc['delta_E_t'][0]))
put('rTwoFacDeltaE_ci', '[%s, %s]' % (neg('%.2f' % fc['delta_E_t'][1]) if str(fc['delta_E_t'][1]).startswith('-') else f2(fc['delta_E_t'][1]), f2(fc['delta_E_t'][2])))
ci2('rTwoFacDeltaEN', fe['delta_EN_t'], signed=True)
put('rTwoFacDeltaENBoot_ci', '[%s, %s]' % (f2(fe['delta_EN_boot'][1]), f2(fe['delta_EN_boot'][2])))
fe_pq = fe['per_question']
for cond in ('P', 'L'):
    tN = sum(v[cond]['N'] for v in fe_pq.values())
    tE = sum(v[cond]['E'] for v in fe_pq.values())
    tV = sum(v[cond]['V'] for v in fe_pq.values())
    tW = sum(v[cond]['wrong'] for v in fe_pq.values())
    tI = sum(v[cond]['insufficient'] for v in fe_pq.values())
    put('rTwoFacTotN' + cond, str(tN)); put('rTwoFacTotE' + cond, str(tE)); put('rTwoFacTotV' + cond, str(tV))
    put('rTwoFacEN' + cond, f1(100.0 * tE / tN)); put('rTwoFacVN' + cond, f1(100.0 * tV / tN))
    put('rTwoFacWrong' + cond, str(tW)); put('rTwoFacInsuff' + cond, str(tI))
tot_fac_n = int(N['rTwoFacTotNP']) + int(N['rTwoFacTotNL'])
tot_fac_w = int(N['rTwoFacWrongP']) + int(N['rTwoFacWrongL'])
tot_fac_i = int(N['rTwoFacInsuffP']) + int(N['rTwoFacInsuffL'])
put('rTwoFacTotN', str(tot_fac_n))
put('rTwoFacWrongTot', str(tot_fac_w))
put('rTwoFacInsuffTot', str(tot_fac_i))
put('rTwoFacSuppTot', str(tot_fac_n - tot_fac_w - tot_fac_i))
assert tot_fac_n == 107 and (tot_fac_n - tot_fac_w - tot_fac_i) == 79

# Q3 exploratory connectives
q3 = r2['Q3_connectives']
ci2('rTwoQThreeChain', q3['mean_delta']['chain'], signed=True)
ci2('rTwoQThreeFactor', q3['mean_delta']['factor'], signed=True)
ci2('rTwoQThreeDiff', q3['factor_minus_chain'], signed=True)

# Q4 prompt fix & factual errors
q4 = r2['Q4_fix']; er = r2d['errors']
ci2('rTwoQFour', q4['delta_t'], signed=True)
ci2('rTwoQFourMid', q4['delta_mid_t'], signed=True)
put('rTwoQFourComply', str(q4['complying']))
for cond in ('P', 'L', 'F', 'R'):
    put('rTwoErr' + cond, str(er['qwen_original12'][cond]['total']))
    put('rTwoErrAns' + cond, str(er['qwen_original12'][cond]['answers_with_errors']))
put('rTwoErrGem', str(er['extension']['gemini38f']))
put('rTwoErrSon', str(er['extension']['sonnet55']))
put('rTwoErrGpt', str(er['extension']['gpt54']))

# Q5 rewrite
q5 = r2['Q5_rewrite']
ci('rTwoQFiveKept', q5['kept_share'])
put('rTwoQFiveAdded', str(q5['added_vs_source']))
assert q5['added_vs_source'] == 0 and N['rTwoQFiveKept'] == '100.0', \
    '"passed both fidelity checks: all required links kept, no causal claim added"'
put('rTwoQFiveRmP', f1(q5['delta_R_minus_P_t'][0]))
ci2('rTwoQFiveRmL', q5['delta_R_minus_L_t'], signed=True)

# Q6 mechanical bullets (exact values from descriptives)
q6 = r2d['Q6_exact']
put('rTwoQSixPairs', str(q6['pairs'])); put('rTwoQSixSame', str(q6['same_label']))
put('rTwoQSixPA', str(q6['P']['A'][0])); put('rTwoQSixPB', str(q6['P']['B'][0]))
put('rTwoQSixPShare', f1(100.0 * q6['P']['A'][0] / q6['pairs']))
ci1s('rTwoQSixPDiff', q6['P']['B_minus_A_points'])
put('rTwoQSixIA', str(q6['I']['A'][0])); put('rTwoQSixIB', str(q6['I']['B'][0]))
put('rTwoQSixIShareA', f1(100.0 * q6['I']['A'][0] / q6['pairs']))
put('rTwoQSixIShareB', f1(100.0 * q6['I']['B'][0] / q6['pairs']))
ci1s('rTwoQSixIDiff', q6['I']['B_minus_A_points'])
assert q6['P']['A'][0] == q6['P']['B'][0] == 9 and q6['pairs'] == 40

# Extra records
exr = r2['extra_records']
put('rTwoExtraN', str(exr['agreement']['n']))
put('rTwoExtraK', '%.2f' % exr['agreement']['kappa'])
for cond in ('P', 'L', 'F', 'R'):
    put('rTwoExtra' + cond, '%d/%d' % tuple(exr['yes_of_n_formal'][cond]))

# Round 2 inter-annotator agreement (pre-adjudication)
ag2 = r2['agreement']
for sk, suf in (('all', 'Qwen'), ('middle', 'Mid'), ('start_end', 'SE')):
    x = ag2['chain_presence'][sk]
    put('rTwoPresN' + suf, str(x['n'])); put('rTwoKPres' + suf, '%.2f' % x['kappa'])
    put('rTwoAgreePres' + suf, f1(x['agree']))
    put('rTwoPosPres' + suf, '%.2f' % x['positive_agreement'])
    put('rTwoNegPres' + suf, '%.2f' % x['negative_agreement'])
    assert not x['review']
ea = q7['extension_agreement']
put('rTwoPresNExt', str(ea['n'])); put('rTwoKPresExt', '%.2f' % ea['kappa'])
put('rTwoAgreePresExt', f1(ea['agree']))
put('rTwoPosPresExt', '%.2f' % ea['positive_agreement']); put('rTwoNegPresExt', '%.2f' % ea['negative_agreement'])
assert not ea['review']

fa2 = ag2['factor_alignment']; fl2 = ag2['factor_levels']
put('rTwoFacAlignA', str(fa2['a'])); put('rTwoFacAlignB', str(fa2['b']))
put('rTwoFacAlignM', str(fa2['matched'])); put('rTwoFacDice', '%.2f' % fa2['dice'])
put('rTwoKFacLvl', '%.2f' % (fl2['weighted_kappa'] + 1e-9))  # 0.485 -> 0.49 (half-up, matching report)
put('rTwoAgreeFacTwo', f1(fl2['level2']['agree'])); put('rTwoNegFacTwo', '%.2f' % fl2['level2']['negative_agreement'])

sa2 = r2p['span_agreement']
put('rTwoSpanN', str(sa2['all']['n'])); put('rTwoKSpan', '%.2f' % sa2['all']['kappa'])
put('rTwoKSpanW', '%.2f' % sa2['all']['weighted_kappa'])
put('rTwoAgreeSpan', f1(sa2['all']['agree']))
put('rTwoSpanA2Wider', str(sa2['all']['a2_wider'])); put('rTwoSpanA1Wider', str(sa2['all']['a1_wider']))
put('rTwoSpanNQwen', str(sa2['qwen']['n'])); put('rTwoKSpanQwen', '%.2f' % sa2['qwen']['kappa'])
put('rTwoSpanNExt', str(sa2['extension']['n'])); put('rTwoKSpanExt', '%.2f' % sa2['extension']['kappa'])
assert sa2['all']['kappa'] >= 0.40

# Round 2 adjudication breakdown counts.
# Source: analysis_pivot/coverage_experiment/第二轮实验_裁决后结果_2026-11-29.md, Section 1
# (raw adjudication file coverage_adjudication_app/saved/adjudication.json stays out of git).
put('rTwoAdjCards', '132')
put('rTwoAdjPresDis', '11'); put('rTwoAdjPresNo', '10'); put('rTwoAdjPresYes', '1')
put('rTwoAdjSpanDis', '132'); put('rTwoAdjSpanNarrow', '111'); put('rTwoAdjSpanWide', '15'); put('rTwoAdjSpanOther', '6')
put('rTwoAdjOverride', '12'); put('rTwoAdjOverrideNarrow', '10'); put('rTwoAdjOverrideWide', '2')
put('rTwoAdjCFourteenNotes', '32'); put('rTwoAdjCTwoRejected', '2')

# ---------------------------------------------------------------- write outputs to both latex/ and arxiv/
OUT_DIRS = [os.path.join(HERE, 'generated')]
os.makedirs(OUT_DIRS[0], exist_ok=True)

def write_all(filename, content):
    for d in OUT_DIRS:
        with open(os.path.join(d, filename), 'w', encoding='utf-8') as fh:
            fh.write(content)

num_lines = [
    '%% Generated by paper/make_numbers.py from results/. Do not edit by hand.\n',
    '%% Cohesive publication palette (burgundy/navy/royal-blue top-conf & arXiv styling).\n',
    '\\definecolor{accentblue}{RGB}{24,96,184}\n',
    '\\definecolor{cardbg}{RGB}{239,243,249}\n',
    '\\definecolor{burgundy}{RGB}{140,29,64}\n',
    '\\definecolor{rose}{RGB}{199,109,133}\n',
    '\\definecolor{blush}{RGB}{249,238,241}\n',
    '\\definecolor{navy}{RGB}{31,78,121}\n',
    '\\definecolor{steel}{RGB}{74,127,181}\n',
    '\\definecolor{sky}{RGB}{166,196,224}\n',
    '\\definecolor{icebg}{RGB}{240,245,250}\n',
    '\\definecolor{amber}{RGB}{198,118,38}\n',
    '\\definecolor{sand}{RGB}{224,164,88}\n',      # elaboration (ochre; adjacent to sky in Figure 2)
    '\\definecolor{nonegray}{RGB}{213,218,225}\n',  # none / unclear
    '\\definecolor{creambg}{RGB}{253,246,237}\n',
    '\\definecolor{teal}{RGB}{39,122,109}\n',
    '\\definecolor{mintbg}{RGB}{237,247,245}\n',
    '\\definecolor{ink}{RGB}{34,40,49}\n',
    '\\definecolor{slate}{RGB}{96,108,124}\n',
    '\\definecolor{gridgray}{RGB}{224,228,235}\n',
    '\\definecolor{rowtint}{RGB}{246,248,251}\n',
]
for k in sorted(N):
    num_lines.append('\\expandafter\\def\\csname num@%s\\endcsname{%s}\n' % (k, N[k]))
write_all('numbers.tex', ''.join(num_lines))

# ---------------------------------------------------------------- plain numbers for drawing (figdata.tex)
# numbers.tex holds formatted text (e.g. $-$1.59); the hand-drawn Figure 1 needs plain decimals for its geometry.
# \fdName, \fdNameLo, \fdNameHi: estimate and 95% interval, in percent or percentage points.
FD = {}
def fd(name, v, lo=None, hi=None):
    FD[name] = v
    if lo is not None:
        FD[name + 'Lo'] = lo; FD[name + 'Hi'] = hi
s1 = load('boundary_annotation_summary.json')['weighted']['estimates']
for k, nm in (('list_I', 'ListI'), ('gum_I', 'GumI'), ('sent_I', 'SentI')):
    fd(nm, *s1[k])
fd('GumUnmarkedSentI', bb['sentence']['unmarked']['implication'])
fd('GumSentI', GE['sentence']['I'])   # GUM expert labels, all sentence boundaries (as in Figure 2)
for tag_m, suf in MOD_MAP:
    fd('Delta' + suf, *q7['per_model'][tag_m]['delta_t'])
fd('QSeven', *q7['pooled_delta_t'])
for c in 'PFLR':
    fd('Cf' + c, cf[c]['share'], *cf[c]['boot'])
assert all(v == v for v in FD.values())
write_all('figdata.tex', '%% Generated by paper/make_numbers.py. Do not edit by hand.\n'
          '%% Plain numbers for drawing figures (estimate, Lo, Hi of the 95% interval).\n'
          + ''.join('\\def\\fd%s{%.2f}\n' % (k, v) for k, v in FD.items()))

# figure 2: the relations at four kinds of boundary (upgraded stacked horizontal bars + inline labels + summary)
ROWS = [('Model list items', [SA['item'][c][0] for c in 'PSXEI'] + [SA['item']['N'][0] + SA['item']['U'][0]],
         '%.1f\\%% coord.' % SA['item']['coordinate'][0], 'navy'),
        ('Human list items', [GE['bullet'][c] for c in 'PSXEI'] + [0.0],
         '%.1f\\%% coord.' % GE['bullet']['coordinate'], 'navy'),
        ('Model prose', [SA['sentence'][c][0] for c in 'PSXEI'] + [SA['sentence']['N'][0] + SA['sentence']['U'][0]],
         '%.1f\\%% subord.' % SA['sentence']['subordinate'][0], 'burgundy'),
        ('Human prose', [GE['sentence'][c] for c in 'PSXEI'] + [0.0],
         '%.1f\\%% subord.' % GE['sentence']['subordinate'], 'burgundy')]
for lab, v, _, _ in ROWS:
    assert 98.5 < sum(v) < 101.5, (lab, sum(v))
STY = [('Parallel', 'navy'), ('Sequence', 'steel'), ('Contrast', 'sky'),
       ('Elaboration', 'sand'), ('Implication', 'burgundy'), ('None/unclear', 'gridgray')]
plots = []
for j, (name, col) in enumerate(STY):
    pts = ' '.join('(%.1f,%d)' % (v[j], i) for i, (_, v, _, _) in enumerate(ROWS))
    plots.append('\\addplot[fill=%s, draw=white, line width=0.5pt] coordinates {%s};\n\\addlegendentry{%s}' % (col, pts, name))

# inline segment labels drawn on top of bars via after end axis
seg_nodes = []
for i, (_, v, summary, scol) in enumerate(ROWS):
    cum = 0.0
    for j, val in enumerate(v):
        if val >= 14.0:
            mid = cum + val / 2.0
            tcol = 'white' if j in (0, 1, 4) else 'ink'
            seg_nodes.append('\\node[font=\\tiny\\bfseries, text=%s] at (axis cs:%.1f,%d) {%.0f\\%%};' % (tcol, mid, i, val))
        cum += val
    seg_nodes.append('\\node[font=\\tiny\\bfseries, text=%s, anchor=west] at (axis cs:101.8,%d) {%s};' % (scol, i, summary))

figr = r"""%% Generated by paper/make_numbers.py. Do not edit by hand.
\begin{tikzpicture}
\begin{axis}[xbar stacked, width=0.80\columnwidth, height=4.4cm, bar width=10.5pt, xmin=0, xmax=100,
  ymin=-0.55, ymax=3.55, y dir=reverse, ytick={0,1,2,3}, clip=false,
  yticklabels={Model list items, Human list items, Model prose, Human prose},
  xlabel={Share of boundaries (\%%)}, label style={font=\scriptsize, text=ink},
  tick label style={font=\scriptsize, text=ink},
  xtick={0,25,50,75,100}, xmajorgrids=true, major grid style={gridgray, line width=0.4pt},
  axis line style={slate, line width=0.5pt}, tick style={slate, line width=0.4pt},
  legend style={font=\scriptsize, at={(0.55,1.04)}, anchor=south, legend columns=3, draw=none,
    /tikz/every even column/.append style={column sep=5pt}},
  area legend, axis x line*=bottom, axis y line*=left, enlarge y limits=false,
  after end axis/.code={%s}]
%s
\end{axis}
\end{tikzpicture}
""" % ('\n'.join(seg_nodes), '\n'.join(plots))
write_all('fig_relations.tex', figr)

# wide version of Figure 2 (arXiv): rows grouped by boundary kind, model against human; a grouped legend; the coordinate
# and subordinate shares of each row in two columns on the right
Y2 = [0.0, 1.0, 2.45, 3.45]                       # Model/Human list items, Model/Human sentences
SUM2 = [(SA['item']['coordinate'][0], SA['item']['subordinate'][0]), (GE['bullet']['coordinate'], GE['bullet']['subordinate']),
        (SA['sentence']['coordinate'][0], SA['sentence']['subordinate'][0]), (GE['sentence']['coordinate'], GE['sentence']['subordinate'])]
plots_w = []
for j, (name, col) in enumerate(STY):
    col = 'nonegray' if col == 'gridgray' else col
    pts = ' '.join('(%.1f,%.2f)' % (v[j], Y2[i]) for i, (_, v, _, _) in enumerate(ROWS))
    plots_w.append('\\addplot[fill=%s, draw=white, line width=0.8pt] coordinates {%s};' % (col, pts))
nodes_w = []
for i, (_, v, _, _) in enumerate(ROWS):
    cum = 0.0
    for j, val in enumerate(v):
        if val >= 7.5:
            tcol = 'white' if j in (0, 1, 4) else 'ink'
            nodes_w.append('\\node[font=\\sffamily\\fontsize{7}{8}\\selectfont\\bfseries, text=%s] at (axis cs:%.1f,%.2f) {%.0f\\%%};'
                           % (tcol, cum + val / 2.0, Y2[i], val))
        cum += val
    co, su = SUM2[i]
    emph = 'coord' if i < 2 else 'sub'
    for x, val, kind, col in ((107.5, co, 'coord', 'navy'), (118.5, su, 'sub', 'burgundy')):
        style = ('\\bfseries, text=%s' % col) if kind == emph else ', text=slate'
        nodes_w.append('\\node[font=\\sffamily\\fontsize{7.2}{8.5}\\selectfont%s] at (axis cs:%.1f,%.2f) {%.1f\\%%};'
                       % (style, x, Y2[i], val))
SW = lambda c: '{\\color{%s}\\rule[-0.6pt]{6.5pt}{6.5pt}}' % c
legend2 = ('\\textbf{Coordinate}\\enspace %s\\,Parallel\\enspace %s\\,Sequence\\enspace %s\\,Contrast\\qquad '
           '\\textbf{Subordinate}\\enspace %s\\,Elaboration\\enspace %s\\,Implication\\qquad %s\\,None or unclear'
           % (SW('navy'), SW('steel'), SW('sky'), SW('sand'), SW('burgundy'), SW('nonegray')))

figr_wide = r"""%% Generated by paper/make_numbers.py. Do not edit by hand.
\begin{tikzpicture}[every node/.style={font=\sffamily}]
\begin{axis}[xbar stacked, scale only axis, width=10.4cm, height=3.25cm, bar width=12pt, xmin=0, xmax=100,
  ymin=-0.6, ymax=4.05, y dir=reverse, ytick={%s}, yticklabels={Model, Human, Model, Human}, clip=false,
  xtick={0,25,50,75,100}, xticklabels={0\%%, 25\%%, 50\%%, 75\%%, 100\%%},
  xlabel={Share of boundaries}, label style={font=\sffamily\fontsize{7.5}{9}\selectfont, text=ink},
  tick label style={font=\sffamily\fontsize{7.2}{8.5}\selectfont, text=ink},
  xmajorgrids=true, major grid style={gridgray, line width=0.45pt}, axis on top=false,
  axis line style={slate!70, line width=0.5pt}, tick style={slate!70, line width=0.45pt}, major tick length=2.5pt,
  axis x line*=bottom, axis y line*=left, y axis line style={draw=none}, ytick style={draw=none},
  enlarge y limits=false, after end axis/.code={%s}]
%s
\node[font=\sffamily\fontsize{7.4}{9}\selectfont\bfseries, text=ink, anchor=east] at (axis cs:0,0.5) [xshift=-1.2cm] {List items};
\node[font=\sffamily\fontsize{7.4}{9}\selectfont\bfseries, text=ink, anchor=east] at (axis cs:0,2.95) [xshift=-1.2cm] {Sentences};
\node[font=\sffamily\fontsize{6.8}{8}\selectfont, text=slate] at (axis cs:107.5,-0.62) {coord.};
\node[font=\sffamily\fontsize{6.8}{8}\selectfont, text=slate] at (axis cs:118.5,-0.62) {subord.};
\node[anchor=south, font=\sffamily\fontsize{7.2}{8.5}\selectfont, text=ink] at (rel axis cs:0.56,1) [yshift=9pt] {%s};
\end{axis}
\end{tikzpicture}
""" % (','.join('%.2f' % y for y in Y2), '\n'.join(nodes_w), '\n'.join(plots_w), legend2)
write_all('fig_relations_wide.tex', figr_wide)

# figure 3 (two-panel spanning \textwidth): (a) temporal reorganization of answer joints; (b) 2026 models scatter + OLS fit
CM = cl['models_2026']
HL = ('GPT-5.4', 'GPT-6 Luna')
pts_other = ' '.join('(%.1f,%.3f)' % (v['list_share'], v['per_100w']) for m, v in sorted(CM.items()) if m not in HL)
pts_hl = ' '.join('(%.1f,%.3f)' % (CM[m]['list_share'], CM[m]['per_100w']) for m in HL)
g4, lu = CM['GPT-5.4'], CM['GPT-6 Luna']
son_m = CM['Claude Sonnet 5.5']; gem_m = CM['Gemini 3.1 Flash Lite']
xs_m = [v['list_share'] for v in CM.values()]; ys_m = [v['per_100w'] for v in CM.values()]
mx_m, my_m = sum(xs_m) / len(xs_m), sum(ys_m) / len(ys_m)
ols_b = sum((x - mx_m) * (y - my_m) for x, y in zip(xs_m, ys_m)) / sum((x - mx_m) ** 2 for x in xs_m)
ols_a = my_m - ols_b * mx_m
ols_y0 = ols_a + ols_b * 35.0; ols_y1 = ols_a + ols_b * 98.0

def _yerr_pts(xs_vals):
    out = []
    for x, v in xs_vals:
        out.append('(%d,%.1f) -= (0,%.1f) += (0,%.1f)' % (x, v[0], max(0.0, v[0] - v[1]), max(0.0, v[2] - v[0])))
    return ' '.join(out)

jc_arena = _yerr_pts([(0, J['2023']['coordinate']), (1, J['2024']['coordinate']), (2, J['2025']['coordinate'])])
jc_26 = _yerr_pts([(2, J['2025']['coordinate']), (3, J['2026']['coordinate'])])
ji_arena = _yerr_pts([(0, J['2023']['implication']), (1, J['2024']['implication']), (2, J['2025']['implication'])])
ji_26 = _yerr_pts([(2, J['2025']['implication']), (3, J['2026']['implication'])])

# Figure 3, redrawn: shared style with Figures 1, 2 and 4 (sans-serif text, manual error bars, direct labels; every
# label position follows the data)
F3 = r"\sffamily\fontsize{6.8}{8}\selectfont"
def _ebar(x, lo, hi, col, w=0.07):
    return ('\\draw[%s, line width=0.55pt] (axis cs:%.2f,%.2f) -- (axis cs:%.2f,%.2f); '
            '\\draw[%s, line width=0.55pt] (axis cs:%.2f,%.2f) -- (axis cs:%.2f,%.2f); '
            '\\draw[%s, line width=0.55pt] (axis cs:%.2f,%.2f) -- (axis cs:%.2f,%.2f);'
            % (col, x, lo, x, hi, col, x - w, lo, x + w, lo, col, x - w, hi, x + w, hi))
PER = ['2023', '2024', '2025', '2026']
ta_draw = []
for key, col, mark, lab_dy in (('coordinate', 'navy', 'circle (2.1pt)', 1), ('implication', 'burgundy', 'circle (2.1pt)', -1)):
    v = [J[p][key] for p in PER]
    ta_draw.append('\\draw[%s, line width=1.3pt] %s;' % (col, ' -- '.join('(axis cs:%d,%.2f)' % (i, v[i][0]) for i in range(3))))
    ta_draw.append('\\draw[%s, line width=1.1pt, dash pattern=on 3pt off 2pt] (axis cs:2,%.2f) -- (axis cs:3,%.2f);' % (col, v[2][0], v[3][0]))
    for i in range(4):
        ta_draw.append(_ebar(i, v[i][1], v[i][2], col))
        fill = col if i < 3 else 'white'
        ta_draw.append('\\filldraw[fill=%s, draw=%s, line width=0.8pt] (axis cs:%d,%.2f) circle (2.1pt);' % (fill, col, i, v[i][0]))
        ta_draw.append('\\node[font=%s\\bfseries, text=%s, anchor=south] at (axis cs:%d,%.2f) {%.1f\\%%};'
                       % (F3, col, i, v[i][2], v[i][0]))
ch_c, ch_i = JC['2025']['coordinate'][0], JC['2025']['implication'][0]
tb_pts = []
for m, v in sorted(CM.items()):
    hl = m in HL
    tb_pts.append('\\filldraw[fill=%s, draw=white, line width=0.5pt] (axis cs:%.1f,%.3f) circle (%s);'
                  % ('navy' if hl else 'slate!55', v['list_share'], v['per_100w'], '2.6pt' if hl else '2.1pt'))
lu_lab = 'GPT-6 Luna (%s\\%% coord.)' % N['gptBCoord']
g4_lab = 'GPT-5.4 (%s\\%% coord.)' % N['gptACoord']

figm = r"""%% Generated by paper/make_numbers.py. Do not edit by hand.
\begin{tikzpicture}[every node/.style={font=\sffamily}]
\begin{axis}[name=tax, scale only axis, width=6.15cm, height=3.55cm,
  xmin=-0.4, xmax=3.45, ymin=0, ymax=90, clip=false,
  xtick={0,1,2,3}, xticklabels={Arena\\55k, Arena\\100k, Arena\\140k, API\\2026}, xticklabel style={align=center},
  ytick={0,20,40,60,80}, yticklabels={0\%%, 20\%%, 40\%%, 60\%%, 80\%%},
  ymajorgrids=true, major grid style={gridgray, line width=0.45pt},
  ylabel={Estimated share of answer joints}, xlabel={Data batch (55k: no timestamps; 100k: 2024; 140k: 2025)},
  title={(a) Answer joints over time},
  title style={font=\sffamily\fontsize{7.8}{9.4}\selectfont\bfseries, text=ink, anchor=south west, at={(0,1)}, xshift=-3pt, yshift=15pt},
  label style={font=\sffamily\fontsize{7}{8.4}\selectfont, text=ink},
  tick label style={font=\sffamily\fontsize{6.8}{8}\selectfont, text=ink},
  axis line style={slate!70, line width=0.5pt}, tick style={slate!70, line width=0.45pt}, major tick length=2.5pt,
  axis x line*=bottom, axis y line*=left]
\fill[rowtint] (axis cs:2.5,0) rectangle (axis cs:3.45,90);
\node[font=%s, text=slate, anchor=north] at (axis cs:2.975,89) {other source};
%s
\node[font=%s, text=ink, anchor=south west] at (rel axis cs:0,1) [xshift=-3pt, yshift=2pt]
  {\textcolor{navy}{\rule[1.6pt]{9pt}{1.3pt}\,\textbf{Coordinate}} +%.1f pp\quad
   \textcolor{burgundy}{\rule[1.6pt]{9pt}{1.3pt}\,\textbf{Implication-bearing}} --%.1f pp\quad (55k to 140k)};
\end{axis}
\begin{axis}[at={(tax.east)}, anchor=west, xshift=2.1cm, scale only axis, width=6.15cm, height=3.55cm,
  xmin=32, xmax=101, ymin=0.10, ymax=0.44, clip=false,
  xtick={40,60,80,100}, xticklabels={40\%%, 60\%%, 80\%%, 100\%%},
  ytick={0.1,0.2,0.3,0.4}, yticklabels={0.1, 0.2, 0.3, 0.4},
  xmajorgrids=true, ymajorgrids=true, major grid style={gridgray, line width=0.45pt},
  xlabel={Answers with a list}, ylabel={Causal connectives per 100 words},
  title={(b) 2026 models on identical prompts (\textit{n} = %d)},
  title style={font=\sffamily\fontsize{7.8}{9.4}\selectfont\bfseries, text=ink, anchor=south west, at={(0,1)}, xshift=-3pt, yshift=15pt},
  label style={font=\sffamily\fontsize{7}{8.4}\selectfont, text=ink},
  tick label style={font=\sffamily\fontsize{6.8}{8}\selectfont, text=ink},
  axis line style={slate!70, line width=0.5pt}, tick style={slate!70, line width=0.45pt}, major tick length=2.5pt,
  axis x line*=bottom, axis y line*=left]
\draw[rose, line width=1.0pt, dash pattern=on 3pt off 2pt] (axis cs:35,%.3f) -- (axis cs:98,%.3f);
%s
\draw[navy, line width=0.45pt] (axis cs:%.1f,%.3f) -- (axis cs:%.1f,%.3f);
\node[font=%s\bfseries, text=navy, anchor=south west] at (axis cs:%.1f,%.3f) {%s};
\draw[navy, line width=0.45pt] (axis cs:%.1f,%.3f) -- (axis cs:%.1f,0.156);
\node[font=%s\bfseries, text=navy, anchor=south east] at (axis cs:100.5,0.135) {%s};
\node[font=%s, text=ink, anchor=north west] at (axis cs:33.5,0.432) {\textit{r} = %s, 95\%% CI %s};
\end{axis}
\end{tikzpicture}
""" % (F3, '\n'.join(ta_draw),
       F3, ch_c, abs(ch_i),
       len(CM), ols_y0, ols_y1, '\n'.join(tb_pts),
       lu['list_share'], lu['per_100w'] + 0.008, lu['list_share'], 0.262,
       F3, lu['list_share'] - 1.0, 0.262, lu_lab,
       g4['list_share'] + 0.4, g4['per_100w'] - 0.009, g4['list_share'] + 0.4,
       F3, g4_lab,
       F3, N['corrConnList'], N['corrConnList_ci'])
assert lu['list_share'] < 60 and g4['list_share'] > 90, 'label anchors assume Luna on the left and GPT-5.4 on the right'
write_all('fig_models.tex', figm)

# single-column fallback of Figure 3b (for compact ACL 8-page version if needed)
figm_1col = r"""%% Generated by paper/make_numbers.py. Do not edit by hand.
\begin{tikzpicture}
\begin{axis}[width=\columnwidth, height=4.4cm, xmin=32, xmax=101, ymin=0.10, ymax=0.43,
  xlabel={Answers with a list (\%%)}, ylabel={Causal connectives / 100 words},
  label style={font=\scriptsize, text=ink}, tick label style={font=\scriptsize, text=ink},
  ytick={0.1,0.2,0.3,0.4}, ymajorgrids=true, xmajorgrids=true,
  major grid style={gridgray, line width=0.4pt},
  axis line style={slate, line width=0.5pt}, tick style={slate, line width=0.4pt},
  yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=1},
  axis x line*=bottom, axis y line*=left]
\addplot[rose, dashed, line width=0.9pt] coordinates {(35,%.3f) (98,%.3f)};
\addplot[only marks, mark=*, mark size=1.8pt, slate, fill=slate!75] coordinates {%s};
\addplot[only marks, mark=*, mark size=2.3pt, navy, fill=navy] coordinates {%s};
\node[font=\tiny\bfseries, text=navy, anchor=south] at (axis cs:%.1f,%.3f) {GPT-6 Luna};
\node[font=\tiny\bfseries, text=navy, anchor=north east] (g4lab) at (axis cs:97.5,0.165) {GPT-5.4};
\draw[navy, line width=0.45pt] (g4lab.north) -- (axis cs:%.1f,%.3f);
\node[font=\scriptsize\bfseries, text=ink, fill=blush, draw=rose, line width=0.4pt,
  rounded corners=1.5pt, inner sep=2pt, anchor=north west] at (axis cs:34,0.415) {$r = %s$ %s};
\end{axis}
\end{tikzpicture}
""" % (ols_y0, ols_y1, pts_other, pts_hl,
       lu['list_share'] + 2.0, lu['per_100w'] + 0.015,
       g4['list_share'], g4['per_100w'] - 0.008,
       N['corrConnList'], N['corrConnList_ci'])
write_all('fig_models_1col.tex', figm_1col)

# figure 4: where required links sit in Study 2. (a) per model, three shares: prose links crossing sentence joints, list
# links crossing any sentence boundary (the same unit), list links crossing item (block) boundaries; (b) per question,
# the share of the same links that span items in the natural list and in the format-only rewrite (Qwen, C01-C12)
F4 = r"\sffamily\fontsize{6.6}{7.8}\selectfont"
J_ORD = [('four_models', '\\textbf{Pooled}'), ('qwen', 'Qwen3.8'), ('gemini38f', 'Gemini 3.8'),
         ('gpt54', 'GPT-5.4'), ('sonnet55', 'Sonnet 5.5')]
BARS4 = [('P_crossing_sentence_joints', 'burgundy', -0.27), ('L_crossing_sentences', 'rose!75', 0.0),
         ('L_crossing_item_joints', 'navy', 0.27)]
a4 = ['\\fill[rowtint] (axis cs:0,-0.5) rectangle (axis cs:88,0.5);']
for i, (mk, _) in enumerate(J_ORD):
    for key, col, dy in BARS4:
        s = jn[mk][key]; y = i + dy
        a4.append('\\fill[%s] (axis cs:0,%.3f) rectangle (axis cs:%.2f,%.3f);' % (col, y - 0.115, s['share'], y + 0.115))
        a4.append('\\draw[ink, line width=0.5pt] (axis cs:%.2f,%.3f) -- (axis cs:%.2f,%.3f);' % (s['boot'][0], y, s['boot'][1], y))
        tcol = 'rose' if col.startswith('rose') else col
        a4.append('\\node[font=%s\\bfseries, text=%s, anchor=west] at (axis cs:%.2f,%.3f) {%.1f\\%%};'
                  % (F4, tcol, s['boot'][1] + 0.4, y, s['share']))
PQ = sorted(r2d['rewrite_vs_list_paired']['per_item'],
            key=lambda q: (-(q['across_R'] - q['across_L']) / q['links'], -q['across_R'] / q['links'], q['item']))
b4 = []
for i, q in enumerate(PQ):
    l, r = 100.0 * q['across_L'] / q['links'], 100.0 * q['across_R'] / q['links']
    b4.append('\\draw[slate!40, line width=1.6pt] (axis cs:%.1f,%d) -- (axis cs:%.1f,%d);' % (l, i, r, i))
    b4.append('\\fill[burgundy] (axis cs:%.1f,%d) circle (2.5pt);' % (r, i))
    b4.append('\\fill[navy] (axis cs:%.1f,%d) circle (1.75pt);' % (l, i))
rl4 = r2d['rewrite_vs_list_paired']
assert rl4['items_R_higher'] == sum(q['across_R'] > q['across_L'] for q in PQ) and rl4['items_L_higher'] == 0
SW4 = lambda c: '{\\color{%s}\\rule[-0.4pt]{6pt}{6pt}}' % c
DOT4 = lambda c: '{\\color{%s}\\raisebox{-0.42ex}{\\scalebox{2.2}{\\textbullet}}}' % c

fig_r2 = r"""%% Generated by paper/make_numbers.py. Do not edit by hand.
\begin{tikzpicture}[every node/.style={font=\sffamily}]
\begin{axis}[name=leftax, scale only axis, width=7.2cm, height=4.0cm,
  xmin=0, xmax=88, ymin=-0.5, ymax=4.5, y dir=reverse, clip=false,
  ytick={0,1,2,3,4}, yticklabels={%s},
  xtick={0,20,40,60,80}, xticklabels={0\%%, 20\%%, 40\%%, 60\%%, 80\%%},
  xmajorgrids=true, major grid style={gridgray, line width=0.45pt},
  xlabel={Share of stated required links},
  title={(a) Where required links sit, by model},
  title style={font=\sffamily\fontsize{7.8}{9.4}\selectfont\bfseries, text=ink, anchor=south west, at={(0,1)}, xshift=-1.6cm, yshift=15pt},
  label style={font=\sffamily\fontsize{7}{8.4}\selectfont, text=ink},
  tick label style={font=\sffamily\fontsize{7}{8.4}\selectfont, text=ink},
  axis line style={slate!70, line width=0.5pt}, tick style={slate!70, line width=0.45pt}, major tick length=2.5pt,
  axis x line*=bottom, axis y line*=left, y axis line style={draw=none}, ytick style={draw=none}]
%s
\node[font=%s, text=ink, anchor=south west] at (rel axis cs:0,1) [xshift=-1.6cm, yshift=2pt]
  {%s\,Prose: crosses sentence joints\enspace %s\,List: spans sentences\enspace %s\,List: crosses blocks};
\end{axis}
\begin{axis}[at={(leftax.east)}, anchor=west, xshift=2.3cm, scale only axis, width=5.0cm, height=4.0cm,
  xmin=-4, xmax=104, ymin=-0.6, ymax=11.6, y dir=reverse, clip=false,
  ytick={0,...,11}, yticklabels={%s},
  xtick={0,25,50,75,100}, xticklabels={0\%%, 25\%%, 50\%%, 75\%%, 100\%%},
  xmajorgrids=true, major grid style={gridgray, line width=0.45pt},
  xlabel={Share of the question's links that span items},
  title={(b) Rewrite vs.\ natural list, per question (Qwen)},
  title style={font=\sffamily\fontsize{7.8}{9.4}\selectfont\bfseries, text=ink, anchor=south west, at={(0,1)}, xshift=-1.25cm, yshift=15pt},
  label style={font=\sffamily\fontsize{7}{8.4}\selectfont, text=ink},
  tick label style={font=\sffamily\fontsize{6.6}{7.8}\selectfont, text=ink},
  axis line style={slate!70, line width=0.5pt}, tick style={slate!70, line width=0.45pt}, major tick length=2.5pt,
  axis x line*=bottom, axis y line*=left, y axis line style={draw=none}, ytick style={draw=none}]
%s
\node[font=%s, text=ink, anchor=south west] at (rel axis cs:0,1) [xshift=-1.25cm, yshift=2pt]
  {%s\,Natural list (L)\enspace %s\,Rewrite (R)\enspace\textcolor{slate}{R higher on %d of %d, lower on %d}};
\end{axis}
\end{tikzpicture}
""" % (', '.join(lab for _, lab in J_ORD), '\n'.join(a4), F4, SW4('burgundy'), SW4('rose!75'), SW4('navy'),
       ', '.join('%s (%d)' % (q['item'], q['links']) for q in PQ), '\n'.join(b4),
       F4, DOT4('navy'), DOT4('burgundy'), rl4['items_R_higher'], rl4['items'], rl4['items_L_higher'])
write_all('fig_r2_joints.tex', fig_r2)

# ---------------------------------------------------------------- Figure: Study 3 forest plot (fig_study3.tex)
# Win rates with 95% cluster-bootstrap intervals; judges accentblue, reward models amber (palette validated with the
# dataviz validator: all checks pass, CVD dE 26.3); pooled rows larger markers, bold labels, tinted band, value label.
S3Y = {'gpt54': 0, 'sonnet55': 1, 'gemini38f': 2, 'qwen': 3, ('judge', 'pooled'): 4.0,
       'skywork_llama': 5.4, 'skywork_qwen': 6.4, 'tulu3': 7.4, 'offsetbias': 8.4, 'nemotron32': 9.4, ('rm', 'pooled'): 10.4}
s3_panels = [('GvGx', '(a) G over Gx (primary)', None), ('GvM', '(b) G over M (placebo)', None),
             ('SvG', '(c) S over G', None), (('SoverP', 'GoverP'), '(d) List over prose: S {\\large$\\circ$}, G {\\large$\\bullet$}', None)]
FS = '\\sffamily\\fontsize{7}{8.4}\\selectfont'
s3 = ['% Generated by paper/make_numbers.py. Do not edit by hand.',
      '\\definecolor{rmamber}{RGB}{198,118,38}',
      '\\begin{tikzpicture}[every node/.style={font=\\sffamily}]']
W_CM, H_CM, GAP = 2.95, 5.0, 0.40
ylabels = ['GPT-5.4', 'Claude Sonnet 5.5', 'Gemini 3.8 Flash', 'Qwen3.8-27B', '\\textbf{Judges, pooled}',
           'Skywork-V2 Llama-8B', 'Skywork-V2 Qwen3-8B', 'Tulu 3 8B RM', 'OffsetBias 8B RM', 'Nemotron 32B RM',
           '\\textbf{Reward models, pooled}']
yticks = [0, 1, 2, 3, 4.0, 5.4, 6.4, 7.4, 8.4, 9.4, 10.4]
for pi, (contrast, title, _) in enumerate(s3_panels):
    opts = ['name=s3p%d' % pi, 'scale only axis', 'width=%.2fcm' % W_CM, 'height=%.2fcm' % H_CM,
            'xmin=0, xmax=100, ymin=-0.7, ymax=11.0, y dir=reverse, clip=false',
            'xtick={0,25,50,75,100}', 'xticklabels={0,25,50,75,100}', 'xmajorgrids=true', 'major grid style={gridgray, line width=0.45pt}',
            'title={%s}' % title,
            'title style={font=\\sffamily\\fontsize{7.4}{8.8}\\selectfont\\bfseries, text=ink, anchor=south west, at={(0,1)}, yshift=1pt}',
            'tick label style={font=%s, text=ink}' % FS, 'label style={font=%s, text=ink}' % FS,
            'axis line style={slate!70, line width=0.5pt}', 'tick style={slate!70, line width=0.45pt}', 'major tick length=2.5pt',
            'axis x line*=bottom', 'axis y line*=left', 'y axis line style={draw=none}', 'ytick style={draw=none}']
    if pi == 0:
        opts += ['ytick={%s}' % ','.join('%.1f' % y for y in yticks), 'yticklabels={%s}' % ', '.join('{%s}' % l for l in ylabels)]
    else:
        opts += ['ytick=\\empty', 'at={(s3p%d.south east)}' % (pi - 1), 'anchor=south west', 'xshift=%.2fcm' % GAP]
    s3.append('\\begin{axis}[%s]' % ', '.join(opts))
    for yb in (4.0, 10.4):
        s3.append('\\fill[rowtint] (axis cs:0,%.2f) rectangle (axis cs:100,%.2f);' % (yb - 0.45, yb + 0.45))
    s3.append('\\draw[slate, densely dashed, line width=0.5pt] (axis cs:50,-0.7) -- (axis cs:50,11.0);')
    for cls, ev, tag, name in S3EV:
        y = S3Y[(cls, 'pooled')] if ev == 'pooled' else S3Y[ev]
        col = 'accentblue' if cls == 'judge' else 'rmamber'
        pooled = ev == 'pooled'
        r = 2.3 if pooled else 1.7
        cs = contrast if isinstance(contrast, tuple) else (contrast,)
        for k, c in enumerate(cs):
            v = s3get(cls, ev, c)
            yy = y + ((-0.21 if k == 0 else 0.21) if len(cs) == 2 else 0.0)
            if v is None:
                if k == 0:
                    s3.append('\\node[font=\\sffamily\\fontsize{6.4}{7.6}\\selectfont, text=slate] at (axis cs:50,%.2f) {n/a};' % y)
                continue
            s3.append('\\draw[%s, line width=%.2fpt] (axis cs:%.2f,%.3f) -- (axis cs:%.2f,%.3f);' % (
                col, 0.9 if pooled else 0.6, v[1], yy, v[2], yy))
            fill = 'white' if (len(cs) == 2 and k == 0) else col
            s3.append('\\fill[white] (axis cs:%.2f,%.3f) circle (%.2fpt);' % (v[0], yy, r + 0.6))      # surface ring
            s3.append('\\filldraw[fill=%s, draw=%s, line width=0.6pt] (axis cs:%.2f,%.3f) circle (%.2fpt);' % (fill, col, v[0], yy, r))
            if pooled and len(cs) == 1:
                side = 'west' if v[2] < 80 else 'east'
                s3.append('\\node[font=\\sffamily\\fontsize{6.4}{7.6}\\selectfont\\bfseries, text=ink, fill=rowtint, anchor=%s, inner sep=1pt] at (axis cs:%.2f,%.3f) {%s};' % (
                    side, v[2] + 2.5 if side == 'west' else v[1] - 2.5, yy, f1(v[0])))
        if pooled and len(cs) == 2:                   # one label for both markers: "S / G"
            vs = [s3get(cls, ev, c) for c in cs]
            if all(vs):
                s3.append('\\node[font=\\sffamily\\fontsize{6.4}{7.6}\\selectfont\\bfseries, text=ink, fill=rowtint, anchor=west, inner sep=1pt] at (axis cs:%.2f,%.3f) {%s\\,/\\,%s};' % (
                    max(v[2] for v in vs) + 2.5, y, f1(vs[0][0]), f1(vs[1][0])))
    s3.append('\\end{axis}')
s3.append('\\node[font=%s, text=ink, anchor=north] at ([xshift=%.2fcm, yshift=-0.62cm]s3p0.south west) '
          '{Win rate $W$ of the first-named version (\\%%); 50 = no preference};' % (FS, (4 * W_CM + 3 * GAP) / 2))
s3.append('\\end{tikzpicture}')
write_all('fig_study3.tex', '\n'.join(s3) + '\n')

# Appendix table: per-item Round 2 chain results (Q7 & Q1/Q4/Q5) with subtle zebra tinting
rows_pi = []
for idx, it in enumerate(fc_items):
    cid = it['code']
    sub = 'Mech' if it['subtype'] == 'mechanism' else 'Proc'
    nrel = len(it['relations'])
    pq1 = q1['per_question'][cid]
    pq7 = q7['per_item'][cid]
    d_q = sf1(pq7['qwen']); d_g = sf1(pq7['gemini38f']); d_o = sf1(pq7['gpt54']); d_s = sf1(pq7['sonnet55'])
    mean4 = sf1((pq7['qwen'] + pq7['gemini38f'] + pq7['gpt54'] + pq7['sonnet55']) / 4.0)
    if cid in q4['per_question']:
        d_f = sf1(q4['per_question'][cid]['delta'])
        d_rl = sf1(q5['per_question'][cid]['delta_R_minus_L'])
    else:
        d_f = '---'; d_rl = '---'
    prefix = '\\rowcolor{rowtint} ' if idx % 2 == 1 else ''
    rows_pi.append('%s%s & %s & %d & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\' % (
        prefix, cid, sub, nrel, f0(pq1['P']), f0(pq1['L']), d_q, d_g, d_o, d_s, mean4, d_f, d_rl))
tab_pi = r"""%% Generated by paper/make_numbers.py. Do not edit by hand.
\begin{tabular}{@{}llrrrrrrrrrr@{}}
\toprule
Item & Type & $k$ & Qwen P & Qwen L & $\Delta$Qwen & $\Delta$Gem & $\Delta$GPT & $\Delta$Son & Mean $\Delta$ & F$-$L & R$-$L \\
\midrule
%s
\bottomrule
\end{tabular}
""" % '\n'.join(rows_pi)
write_all('tab_r2_per_item.tex', tab_pi)

# Appendix table: per-item Round 2 factor results (F01-F12)
rows_fa = []
for idx, it in enumerate(ff_items):
    cid = it['code']
    vp = fe_pq[cid]['P']; vl = fe_pq[cid]['L']
    prefix = '\\rowcolor{rowtint} ' if idx % 2 == 1 else ''
    rows_fa.append('%s%s & %d & %d & %d & %d/%d & %d & %d & %d & %d/%d \\\\' % (
        prefix, cid, vp['N'], vp['E'], vp['V'], vp['wrong'], vp['insufficient'],
        vl['N'], vl['E'], vl['V'], vl['wrong'], vl['insufficient']))
rows_fa.append('\\midrule')
rows_fa.append('\\rowcolor{icebg} \\textbf{Total} & \\textbf{%s} & \\textbf{%s} & \\textbf{%s} & \\textbf{%s/%s} & \\textbf{%s} & \\textbf{%s} & \\textbf{%s} & \\textbf{%s/%s} \\\\' % (
    N['rTwoFacTotNP'], N['rTwoFacTotEP'], N['rTwoFacTotVP'], N['rTwoFacWrongP'], N['rTwoFacInsuffP'],
    N['rTwoFacTotNL'], N['rTwoFacTotEL'], N['rTwoFacTotVL'], N['rTwoFacWrongL'], N['rTwoFacInsuffL']))
tab_fa = r"""%% Generated by paper/make_numbers.py. Do not edit by hand.
\begin{tabular}{@{}lcccc@{\hspace{10pt}}cccc@{}}
\toprule
 & \multicolumn{4}{c}{Prose (P)} & \multicolumn{4}{c}{List (L)} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Item & $N$ & $E$ & $V$ & W/I & $N$ & $E$ & $V$ & W/I \\
\midrule
%s
\bottomrule
\end{tabular}
""" % '\n'.join(rows_fa)
write_all('tab_r2_factors.tex', tab_fa)

# Appendix table: Round 2 span 3x3 inter-annotator confusion matrix (n=366)
st = sa2['all']['table']
span_labs = [('sentence', 'Within sentence'), ('block', 'Within block'), ('across', 'Across blocks')]
rows_sp = []
for idx, (k1, l1) in enumerate(span_labs):
    vals = [st.get('%s-%s' % (k1, k2), 0) for k2, _ in span_labs]
    prefix = '\\rowcolor{rowtint} ' if idx % 2 == 1 else ''
    rows_sp.append('%s%s & %d & %d & %d & %d \\\\' % (prefix, l1, vals[0], vals[1], vals[2], sum(vals)))
col_tots = [sum(st.get('%s-%s' % (k1, k2), 0) for k1, _ in span_labs) for k2, _ in span_labs]
rows_sp.append('\\midrule')
rows_sp.append('\\rowcolor{icebg} \\textbf{Total} & \\textbf{%d} & \\textbf{%d} & \\textbf{%d} & \\textbf{%d} \\\\' % (col_tots[0], col_tots[1], col_tots[2], sum(col_tots)))
tab_sp = r"""%% Generated by paper/make_numbers.py. Do not edit by hand.
\begin{tabular}{@{}lrrrr@{}}
\toprule
Ann.\ 1 $\backslash$ Ann.\ 2 & Within sent. & Within block & Across blocks & Total \\
\midrule
%s
\bottomrule
\end{tabular}
""" % '\n'.join(rows_sp)
write_all('tab_r2_span_cm.tex', tab_sp)

# Appendix table: complete Round 2 question catalog (40 items from items_v2.json)
def _tex_esc(s):
    return s.replace('\u2019', "'").replace('\u2018', "'").replace('\n', ' ').strip()

rows_it = []
for idx, it in enumerate(it2):
    cid = it['code']
    if it['use'] == 'calibration':
        role = 'Cal.'
    elif it['kind'] == 'chain':
        role = 'P/L/F/R' if int(cid[1:]) <= 12 else 'P/L'
    else:
        role = 'P/L'
    sub = {'mechanism': 'Mech.', 'procedure': 'Proc.', 'factor': 'Factor'}.get(it.get('subtype', 'factor'), 'Factor')
    nrel = '%d (%d)' % (len(it['relations']), sum(1 for r in it['relations'] if r['role'] == 'middle')) if it['kind'] == 'chain' else '---'
    prefix = '\\rowcolor{rowtint} ' if idx % 2 == 1 else ''
    rows_it.append('%s%s & %s & %s & %s & %s \\\\' % (prefix, cid, role, sub, nrel, _tex_esc(it['prompt'])))
tab_it = r"""%% Generated by paper/make_numbers.py. Do not edit by hand.
\begin{tabular}{@{}llllp{0.62\textwidth}@{}}
\toprule
ID & Cond. & Type & Rel.\ (mid) & Prompt \\
\midrule
%s
\bottomrule
\end{tabular}
""" % '\n'.join(rows_it)
write_all('tab_r2_items.tex', tab_it)

# Appendix table: Q6 cross-over annotator x version counts
q6av = r2['Q6_mechanical']['by_annotator_version']
q6_labs = ['P', 'S', 'X', 'E', 'I', 'N', 'U']
rows_q6 = []
for idx, (key, label) in enumerate([
        ('a1-A', 'Ann.\\ 1, A (prose, 1--20)'),
        ('a2-B', 'Ann.\\ 2, B (bullets, 1--20)'),
        ('a2-A', 'Ann.\\ 2, A (prose, 21--40)'),
        ('a1-B', 'Ann.\\ 1, B (bullets, 21--40)')]):
    d_ = q6av[key]
    vals = [d_.get(c, 0) for c in q6_labs]
    prefix = '\\rowcolor{rowtint} ' if idx % 2 == 1 else ''
    rows_q6.append('%s%s & %s & %d \\\\' % (prefix, label, ' & '.join(str(v) for v in vals), sum(vals)))
tab_q6 = r"""%% Generated by paper/make_numbers.py. Do not edit by hand.
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Cell & \lab{P} & \lab{S} & \lab{X} & \lab{E} & \lab{I} & \lab{N} & \lab{U} & Total \\
\midrule
%s
\bottomrule
\end{tabular}
""" % '\n'.join(rows_q6)
write_all('tab_r2_q6_detail.tex', tab_q6)

for d in OUT_DIRS:
    old = os.path.join(d, 'fig_density.tex')
    if os.path.exists(old):
        os.remove(old)
print('%d numbers written; figures and tables written to %s' % (len(N), ', '.join(OUT_DIRS)))
