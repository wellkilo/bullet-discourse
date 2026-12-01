#!/usr/bin/env python3
"""Provisional round-2 analysis from BOTH annotators' independent labels, before the third person's adjudication and
fact judgments (rules: coverage_experiment/第二轮实验_v2.2_题单与预注册增补.md and 方案_预注册草案_2026-11-23.md).
It takes the two annotators' labels as recorded and runs the pre-registered
scorer scripts/score_coverage_experiment.py on four provisional versions of its 'final' file, which bracket what the
adjudication can give:
  a1             annotator 1's labels wherever annotator 1 labelled the answer, annotator 2's elsewhere (the extension
                 cards were split between the two by item)
  a2             the same with the annotators swapped
  merged_narrow  answers both labelled: agreed labels kept; a relation written for one annotator and not for the other
                 becomes 'uncertain' (the scorer counts it as not written, and as written in the Q1 sensitivity analysis);
                 both written but different spans: the narrower span, with that annotator's layout
  merged_wide    the same, but the wider span
Answers only one annotator labelled keep that annotator's labels in every version. Factor answers enter the a1 and a2
versions only: merging two factor lists is the adjudicator's job. Factor agreement uses an automatic one-to-one alignment
by evidence position (line and relative place in the line; the Chinese translation keeps the English line structure)
and factor-name overlap; the pre-registered alignment is made by a person by meaning and evidence, so it is provisional.
Not available before the third person: factor V and V/N (facts), errors in F answers, causal claims R added to its P source.
Also reports, per version, where the required relations sit relative to the joints (descriptive, as in
score_coverage_single_annotator.py, with item-bootstrap intervals) and the agreement on spans.
Usage (in analysis_pivot/):
  python3 -I scripts/score_coverage_provisional.py DATA_DIR KEY.json A1_SAVED_DIR A2_SAVED_DIR WORK_DIR OUT.json
  e.g. coverage_app_user1/data coverage_app_user1/data/key_RESEARCHER_ONLY.json coverage_app_user1/saved coverage_app/saved
       coverage_app/saved/provisional results/coverage_r2_provisional.json
WORK_DIR receives the answer-keyed labels, the provisional final files and the scorer's full outputs; the labels quote
the answers, so keep WORK_DIR inside a git-ignored saved/ folder. OUT.json holds counts and statistics only."""
import collections, json, math, os, random, re, statistics as st, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import score_coverage_experiment as S

VERSIONS = ('a1', 'a2', 'merged_narrow', 'merged_wide')
MODELS = ('qwen', 'gemini38f', 'gpt54', 'sonnet55')
RANK = {'sentence': 0, 'block': 1, 'across': 2}
PENDING = ['factor V and V/N, wrong and insufficient (third-person fact judgments)', 'errors in F answers (third person)',
           'causal claims R added to its P source (third person)', 'adjudicated labels (third person)',
           'factor alignment by a person (here automatic, by evidence position and name overlap)']


def load(p):
    return json.load(open(p, encoding='utf-8'))


def dump(obj, p):
    json.dump(obj, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def code_of(aid):
    return aid.split('@')[0].rsplit('-', 1)[0]


def aid_of(code, cond, m):
    return '%s-%s' % (code, cond) + ('' if m == 'qwen' else '@' + m)


# ------------------------------------------------------------------ provisional final files
def slim(rec):
    """the labels the scorer reads; evidence and timing stay in the annotators' files"""
    return dict(chain={k: dict(status=v.get('status'), span=v.get('span'), layout=list(v.get('layout') or []))
                       for k, v in (rec.get('chain') or {}).items()},
                factors=[dict(fid=f['fid'], level=f.get('level')) for f in rec.get('factors') or []],
                extra=dict(rec.get('extra') or {}))


def merge(r1, r2, rels, wide):
    ch = {}
    for r in rels:
        x1, x2 = (r1.get('chain') or {}).get(r['rid']) or {}, (r2.get('chain') or {}).get(r['rid']) or {}
        s1, s2 = x1.get('status'), x2.get('status')
        if s1 == s2 == 'written':
            k1 = (RANK.get(x1.get('span'), 0), len(x1.get('layout') or []))
            k2 = (RANK.get(x2.get('span'), 0), len(x2.get('layout') or []))
            pick = (x1 if k1 >= k2 else x2) if wide else (x1 if k1 <= k2 else x2)
            ch[r['rid']] = dict(status='written', span=pick.get('span'), layout=list(pick.get('layout') or []))
        elif s1 == s2:
            ch[r['rid']] = dict(status=s1, span=None, layout=[])
        else:                                       # written for one annotator only: left to the adjudicator
            w = x1 if s1 == 'written' else x2
            ch[r['rid']] = dict(status='uncertain', span=w.get('span'), layout=list(w.get('layout') or []))
    e1, e2 = r1.get('extra') or {}, r2.get('extra') or {}
    return dict(chain=ch, extra={x: v for x, v in {**e2, **e1}.items() if e1.get(x, v) == e2.get(x, v)})


def build(version, A, items, alignment):
    fin = {}
    for aid in sorted(set(A[1]) | set(A[2])):
        it = items.get(code_of(aid))
        if it is None:
            continue
        r1, r2 = A[1].get(aid), A[2].get(aid)
        if version in ('a1', 'a2'):
            first, second = (r1, r2) if version == 'a1' else (r2, r1)
            fin[aid] = slim(first if first is not None else second)
        elif it['kind'] == 'chain':
            fin[aid] = (merge(r1, r2, it['relations'], version == 'merged_wide') if r1 is not None and r2 is not None
                        else slim(r1 if r1 is not None else r2))
    return dict(version=version, note='PROVISIONAL, built from the two independent annotations; not adjudicated',
                cards=fin, alignment=alignment)


# ------------------------------------------------------------------ automatic factor alignment
def norm(s):
    return re.sub(r'\s+|\*\*', '', s or '').lower()


def locate(ev, en, zh, bins=10):
    """(line, bin) units an evidence string covers. The answer and its translation have the same lines, so a piece found
    in either gives the line and its relative place in it. Pieces are split at ' / ' and ellipses; a piece not found
    whole is split further into Latin runs and the rest (some quotes mix the translation with English)."""
    units = set()

    def find(p):
        q = norm(p)
        if len(q) < 4:
            return False
        for src in (zh, en):
            for i, line in enumerate(src):
                L = norm(line); o = L.find(q)
                if o >= 0:
                    a, b = o / len(L), (o + len(q)) / len(L)
                    units.update((i, k) for k in range(int(a * bins), max(int(a * bins) + 1, int(math.ceil(b * bins)))))
                    return True
        return False
    for p in re.split(r'\s*/\s*|…+|\.\.\.+', ev or ''):
        if not find(p):
            for run in re.split(r'([A-Za-z][A-Za-z0-9 ,;:\'"()\-]{6,})', p):
                find(run)
    return units


def bigrams(s):
    s = re.sub(r'[^\u4e00-\u9fffA-Za-z0-9]', '', s or '')
    return {s[i:i + 2] for i in range(len(s) - 1)}


def align(f1, f2, en, zh):
    U1 = {f['fid']: locate(f.get('evidence'), en, zh) for f in f1}
    U2 = {f['fid']: locate(f.get('evidence'), en, zh) for f in f2}
    cand = []
    for a in f1:
        for b in f2:
            u, v = U1[a['fid']], U2[b['fid']]
            ov = len(u & v) / min(len(u), len(v)) if u and v else 0.0
            ba, bb = bigrams(a.get('name')), bigrams(b.get('name'))
            nm = len(ba & bb) / len(ba | bb) if ba and bb else 0.0
            if ov >= 0.5 or nm >= 0.5:
                cand.append((round(ov + 0.5 * nm, 6), a['fid'], b['fid']))
    u1, u2, pairs = set(), set(), []
    for _, x, y in sorted(cand, reverse=True):
        if x not in u1 and y not in u2:
            u1.add(x); u2.add(y); pairs.append([x, y])
    return pairs, sum(not u for u in U1.values()), sum(not u for u in U2.values())


# ------------------------------------------------------------------ descriptive extras
def cluster_share(rows):
    """rows [(k, n)] per item: share sum k / sum n with an item bootstrap (seed and draws of the pre-registration)"""
    rows = [r for r in rows if r[1]]
    K, N = sum(k for k, _ in rows), sum(n for _, n in rows)
    if not N:
        return dict(share=None, k=0, n=0)
    rnd = random.Random(S.SEED); reps = []
    for _ in range(S.NBOOT):
        s = [rows[rnd.randrange(len(rows))] for _ in rows]; n = sum(x[1] for x in s)
        reps.append(100 * sum(x[0] for x in s) / n if n else 0.0)
    return dict(share=round(100 * K / N, 1), boot=[round(S.pct(reps, .025), 1), round(S.pct(reps, .975), 1)], k=K, n=N)


def joints(fin, items, chain, orig12, exclude=()):
    """exclude: answer ids left out (e.g. an answer that ignored the format instruction)"""
    def per_item(cond, models, codes, keys, layout=None):
        out = []
        for code in codes:
            k = n = 0
            for m in models:
                aid = aid_of(code, cond, m)
                rec = None if aid in exclude else fin.get(aid)
                for r in items[code]['relations'] if rec is not None else []:
                    x = rec['chain'].get(r['rid']) or {}
                    if x.get('status') == 'written':
                        n += 1
                        k += x.get('span') in keys and (layout is None or sorted(x.get('layout') or []) == layout)
            out.append((k, n))
        return out
    res = {}
    for name, models in [(m, (m,)) for m in MODELS] + [('four_models', MODELS)]:
        res[name] = dict(P_crossing_sentence_joints=cluster_share(per_item('P', models, chain, ('block', 'across'))),
                         L_crossing_item_joints=cluster_share(per_item('L', models, chain, ('across',))),
                         L_inside_one_block=cluster_share(per_item('L', models, chain, ('sentence', 'block'))),
                         # the prose unit applied to lists: the relation crosses any sentence boundary (inside one
                         # block or across blocks), comparable with P_crossing_sentence_joints
                         L_crossing_sentences=cluster_share(per_item('L', models, chain, ('block', 'across'))),
                         # stricter: inside one block AND that block is a list item (layout labels), not a lead-in or paragraph
                         L_inside_list_item=cluster_share(per_item('L', models, chain, ('sentence', 'block'), ['list_item'])))
    res['qwen_original12_across_blocks'] = {cond: cluster_share(per_item(cond, ('qwen',), orig12, ('across',))) for cond in 'PLFR'}
    return res


def span_agreement(A, items):
    pairs = {'qwen': [], 'extension': []}
    for aid in sorted(set(A[1]) & set(A[2])):
        it = items.get(code_of(aid))
        if not it or it['use'] != 'formal' or it['kind'] != 'chain':
            continue
        for r in it['relations']:
            x1, x2 = A[1][aid]['chain'].get(r['rid']) or {}, A[2][aid]['chain'].get(r['rid']) or {}
            if x1.get('status') == x2.get('status') == 'written':
                pairs['extension' if '@' in aid else 'qwen'].append((x1.get('span'), x2.get('span')))
    out = {}
    for k, v in list(pairs.items()) + [('all', pairs['qwen'] + pairs['extension'])]:
        n = len(v); po = sum(a == b for a, b in v) / n
        ca, cb = collections.Counter(a for a, _ in v), collections.Counter(b for _, b in v)
        pe = sum(ca[c] * cb[c] for c in RANK) / n / n
        out[k] = dict(n=n, agree=round(100 * po, 1), kappa=round((po - pe) / (1 - pe), 3),
                      weighted_kappa=S.kappa_weighted(v, cats=('sentence', 'block', 'across')),
                      a2_wider=sum(RANK[b] > RANK[a] for a, b in v), a1_wider=sum(RANK[a] > RANK[b] for a, b in v),
                      table={'%s-%s' % p: c for p, c in sorted(collections.Counter(v).items())})
    return out


def factor_means(fin, items):
    rows = {}
    for code, it in items.items():
        if it['use'] != 'formal' or it['kind'] != 'factor':
            continue
        p, l = fin.get(code + '-P'), fin.get(code + '-L')
        if p is None or l is None:
            continue
        cnt = lambda c: (len(c['factors']), sum(f['level'] == 2 for f in c['factors']))
        rows[code] = dict(P=cnt(p), L=cnt(l))
    if not rows:
        return None
    return dict(items=len(rows), mean_N={c: round(st.mean(r[c][0] for r in rows.values()), 2) for c in 'PL'},
                mean_E={c: round(st.mean(r[c][1] for r in rows.values()), 2) for c in 'PL'},
                delta_N_t=S.t_interval([r['L'][0] - r['P'][0] for r in rows.values()]),
                delta_E_t=S.t_interval([r['L'][1] - r['P'][1] for r in rows.values()]))


def compact(R):
    q1 = R['Q1_chain_coverage']; m = q1['main']; loo = m['leave_one_item_out']
    out = dict(Q1=dict({k: m[k] for k in ('questions', 'delta_t', 'delta_boot', 'verdict', 'delta_middle_t', 'delta_middle_boot',
                                          'by_subtype', 'without_C12', 'without_C09_C12')},
                       leave_one_out=dict(flips=loo['verdict_changes_when_dropping'], lowest=loo['lowest_lower_bound']),
                       uncertain_as_written=dict(delta_t=q1['uncertain_as_written']['delta_t'],
                                                 verdict=q1['uncertain_as_written']['verdict']),
                       per_question={c: {k: r[k] for k in ('P', 'L', 'delta')} for c, r in m['per_question'].items()}))
    out['Q2'] = {k: R['Q2_relocation'][k] for k in ('written_in_both', 'moved_into_one_item', 'share_wilson', 'share_boot',
                                                    'span_distribution')}
    fe = R['factor_elaboration']
    if fe['pairs_defined']:
        out['factor'] = {k: fe[k] for k in ('pairs_defined', 'delta_EN_t', 'delta_EN_boot', 'zero_factor_answers', 'delta_EN_zero_as_0_t')}
    out['Q4_fix'] = {k: R['Q4_fix'][k] for k in ('delta_t', 'delta_mid_t', 'complying')}
    out['Q5_rewrite'] = {k: R['Q5_rewrite'][k] for k in ('kept_share', 'delta_R_minus_P_t', 'delta_R_minus_L_t')}
    out['Q5_rewrite']['per_question'] = {c: {k: v[k] for k in ('written_P', 'kept_in_R', 'delta_R_minus_P', 'delta_R_minus_L')}
                                         for c, v in R['Q5_rewrite']['per_question'].items()}
    q7 = R.get('Q7_four_models')
    if q7:
        lo = q7['leave_one_item_out']
        out['Q7'] = dict({k: q7[k] for k in ('models', 'items', 'pooled_delta_t', 'pooled_delta_boot', 'verdict', 'pooled_delta_middle_t')},
                         leave_one_out=dict(flips=lo['verdict_changes_when_dropping'], lowest=lo['lowest_lower_bound']),
                         per_model={k: dict(delta_t=v['delta_t'], delta_middle_t=v['delta_middle_t'], items=v['items'],
                                            moved_into_one_item=[v['relocation']['moved_into_one_item'], v['relocation']['written_in_both']],
                                            moved_share_wilson=v['relocation']['share_wilson']) for k, v in q7['per_model'].items()},
                         per_item=q7['per_item'])
    out['extra_records'] = R['extra_records']['yes_of_n_formal']
    out['calibration'] = R['calibration']
    return out


# ------------------------------------------------------------------ main
def main():
    data, key_p, s1, s2, work, out = sys.argv[1:7]
    os.makedirs(work, exist_ok=True)
    items_p = os.path.join(ROOT, 'coverage_experiment/items_v2.json')
    man_p = os.path.join(ROOT, 'coverage_experiment/answer_manifest_v2.json')
    items = {i['code']: i for i in load(items_p)['items']}
    key = load(key_p)['cards']
    cards = {c['card']: c for c in load(os.path.join(data, 'cards.json'))['cards']}
    zh = load(os.path.join(data, 'translations_zh.json'))
    text_of = {key[c]['answer_id']: c for c in key}
    A, paths, mech = {}, {}, []
    for n, d in ((1, s1), (2, s2)):
        raw = load(os.path.join(d, 'annotator%d_coverage.json' % n))
        missing = [c for c in raw['cards'] if c not in key]
        if missing:
            sys.exit('annotator %d: cards not in the key: %s' % (n, missing[:5]))
        A[n] = {key[c]['answer_id']: v for c, v in raw['cards'].items()}
        paths[n] = os.path.join(work, 'annotator%d_by_answer.json' % n)
        dump(dict(annotator=raw['annotator'], cards=A[n]), paths[n])
        mp = os.path.join(d, 'annotator%d_mech.json' % n)
        mech.append(mp if os.path.exists(mp) else None)
    chain = sorted(c for c, i in items.items() if i['use'] == 'formal' and i['kind'] == 'chain')
    orig12 = [c for c in chain if not items[c].get('pl_only')]

    # automatic factor alignment on the answers both annotators coded
    alignment, al_stats = {}, collections.Counter()
    for aid in sorted(set(A[1]) & set(A[2])):
        it = items.get(code_of(aid))
        if not it or it['kind'] != 'factor':
            continue
        cid = text_of[aid]
        en = [l for l in cards[cid]['answer'].split('\n') if l.strip()]
        zl = [l for l in (zh.get(cid, {}).get('answer_zh') or '').split('\n') if l.strip()]
        if len(zl) != len(en):
            zl = []
        f1, f2 = A[1][aid].get('factors') or [], A[2][aid].get('factors') or []
        pairs, nl1, nl2 = align(f1, f2, en, zl)
        tag = it['use']
        al_stats[tag, 'a'] += len(f1); al_stats[tag, 'b'] += len(f2); al_stats[tag, 'm'] += len(pairs)
        al_stats[tag, 'unlocated_a1'] += nl1; al_stats[tag, 'unlocated_a2'] += nl2
        if tag == 'formal':
            alignment[aid] = dict(factors=pairs, method='automatic: evidence position and name overlap')
    dump(alignment, os.path.join(work, 'factor_alignment_automatic.json'))

    res = dict(note='PROVISIONAL: both annotators\' labels as recorded; no adjudication, no third-person fact judgments. '
                    'The pre-registered result is score_coverage_experiment.py on the adjudicated final file.',
               versions={'a1': "annotator 1's labels where annotator 1 labelled the answer, else annotator 2's",
                         'a2': "annotator 2's labels where annotator 2 labelled the answer, else annotator 1's",
                         'merged_narrow': 'agreed labels; written-vs-not disagreements as uncertain; span disagreements -> narrower span',
                         'merged_wide': 'as merged_narrow but span disagreements -> wider span'},
               not_available=PENDING, design=dict(
                   answers={'both': len(set(A[1]) & set(A[2])), 'a1_only': len(set(A[1]) - set(A[2])), 'a2_only': len(set(A[2]) - set(A[1]))}),
               factor_alignment_automatic={t: {k: al_stats[t, k] for k in ('a', 'b', 'm', 'unlocated_a1', 'unlocated_a2')}
                                           for t in ('formal', 'calibration')},
               span_agreement=span_agreement(A, items), by_version={})
    for v in VERSIONS:
        fin = build(v, A, items, alignment)
        fp, op = os.path.join(work, 'final_%s.json' % v), os.path.join(work, 'scored_%s.json' % v)
        dump(fin, fp)
        cmd = [sys.executable, '-I', os.path.join(HERE, 'score_coverage_experiment.py'), items_p, man_p, paths[1], paths[2], fp, op]
        if all(mech):
            cmd += ['--mech'] + mech
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            sys.exit('scorer failed on %s:\n%s' % (v, r.stderr))
        R = load(op)
        res['by_version'][v] = dict(compact(R), joints=joints(fin['cards'], items, chain, orig12),
                                    factor_counts=factor_means(fin['cards'], items))
        if v == 'a1':                                   # the same in every version: independent labels and the manifest
            ag = R['agreement']
            res['agreement'] = dict(chain_presence=ag['chain_presence'], extension_presence=R['Q7_four_models']['extension_agreement'],
                                    factor_alignment=dict(ag['factor_alignment'], note='automatic alignment'),
                                    factor_levels=dict(ag['factor_levels'], note='on automatically aligned factors'),
                                    extra_records=R['extra_records']['agreement'], annotation_minutes=ag['annotation_minutes'])
            res['Q3_connectives'] = {k: R['Q3_connectives'][k] for k in ('note', 'mean_delta', 'factor_minus_chain')}
            res['Q6_mechanical'] = R.get('Q6_mechanical')
        q1, q7 = res['by_version'][v]['Q1'], res['by_version'][v].get('Q7', {})
        print('%-13s Q1 %s %s | Q7 pooled %s %s' % (v, q1['delta_t'], q1['verdict']['-10.0'], q7.get('pooled_delta_t'),
                                                     q7.get('verdict', {}).get('-10.0')))
    dump(res, out)
    print('written to %s' % out)


if __name__ == '__main__':
    main()
