#!/usr/bin/env python3
"""Synthetic check of score_coverage_experiment.py before any real answer or label exists.

Builds fake answers and labels for the 28 items with known effects and checks that the scorer recovers them:
  - chain items: list answers drop intermediate links more often than prose answers (true L - P around -15 points
    overall, around -30 on intermediate links); relations written in both versions move into single items;
  - factor items: list answers propose more factors with the same number elaborated;
  - common measure B: lists lose edges on chain items but not on factor items (factor minus chain > 0);
  - the fix prompt restores intermediate links; the rewrite keeps most relations;
  - the second annotator agrees with the first except for random flips (kappa well above 0.4);
  - mechanical bullets: bulleted versions are labelled parallel more often.
Usage (in analysis_pivot/): python3 -I scripts/test_score_coverage_synthetic.py coverage_experiment/items_v2.json TMPDIR"""
import json, os, random, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    items_p, tmp = sys.argv[1], sys.argv[2]; os.makedirs(tmp, exist_ok=True)
    items = json.load(open(items_p, encoding='utf-8'))['items']; rnd = random.Random(7)
    man, a1, a2, fin = [], {}, {}, dict(cards={}, alignment={})
    for it in items:
        conds = ['P', 'L'] + (['F', 'R'] if it['use'] == 'formal' and it['kind'] == 'chain' and not it.get('pl_only') else [])
        for c in conds:
            aid = '%s-%s' % (it['code'], c); words = rnd.randint(170, 240)
            causal = (rnd.randint(5, 7) if c == 'P' else rnd.randint(2, 4)) if it['kind'] == 'chain' else rnd.randint(4, 6)
            man.append(dict(answer_id=aid, code=it['code'], condition=c, use=it['use'], kind=it['kind'], words=words, causal=causal,
                            complies=True, list=c != 'P'))
            card1 = dict(seconds=rnd.randint(200, 500))
            if it['kind'] == 'chain':
                ch = {}
                for r in it['relations']:
                    p = 0.85 if (c in 'PF' or r['role'] != 'middle') else 0.55
                    if c == 'R':
                        p = 0.75
                    st = 'written' if rnd.random() < p else 'not'
                    span = (rnd.choice(['block', 'across']) if c == 'P' else ('sentence' if rnd.random() < .7 else 'block'))
                    ch[r['rid']] = dict(status=st, span=span if st == 'written' else None,
                                        layout=['prose'] if c == 'P' else ['list_item'], evidence='...')
                card1['chain'] = ch
            else:
                n = rnd.randint(2, 4) + (1 if c == 'L' else 0)
                card1['factors'] = [dict(fid='f%d' % k, name='x', evidence='...', level=2 if k < 2 else rnd.choice([0, 1]))
                                    for k in range(n)]
            if it.get('extra'):
                card1['extra'] = {x['xid']: ('yes' if rnd.random() < .7 else 'no') for x in it['extra']}
            a1[aid] = card1
            # second annotator: random flips of presence and levels, one B edge fewer at times
            card2 = json.loads(json.dumps(card1))
            for v in card2.get('chain', {}).values():
                if rnd.random() < 0.08:
                    v['status'] = 'not' if v['status'] == 'written' else 'written'
            for f in card2.get('factors', []):
                if rnd.random() < 0.15:
                    f['level'] = rnd.choice([0, 1, 2])
            for k in card2.get('extra', {}):
                if rnd.random() < 0.1:
                    card2['extra'][k] = 'no' if card2['extra'][k] == 'yes' else 'yes'
            a2[aid] = card2
            final = dict(chain=card1.get('chain', {}),
                         factors=[dict(fid=f['fid'], level=f['level'], fact='supported' if rnd.random() < .9 else 'wrong')
                                  for f in card1.get('factors', [])])
            if 'extra' in card1:
                final['extra'] = card1['extra']
            if c == 'F':
                final['errors'] = rnd.choice([0, 0, 1])
            if c == 'R':
                final['added_vs_source'] = rnd.choice([0, 0, 1])
            fin['cards'][aid] = final
            fin['alignment'][aid] = dict(factors=[[f['fid'], f['fid']] for f in card2.get('factors', [])])
    # extension models: formal chain items, P and L, chain checklist only; split by item, 20% of items to both
    for tag in ('gpt54', 'sonnet55', 'gemini38f'):
        codes = [it['code'] for it in items if it['use'] == 'formal' and it['kind'] == 'chain']
        for j, code in enumerate(codes):
            who = 'both' if j < 5 else ('a1' if j % 2 else 'a2')
            it = next(i for i in items if i['code'] == code)
            for c in 'PL':
                aid = '%s-%s@%s' % (code, c, tag); ch = {}
                for r in it['relations']:
                    p = 0.85 if (c == 'P' or r['role'] != 'middle') else 0.6
                    stt = 'written' if rnd.random() < p else 'not'
                    ch[r['rid']] = dict(status=stt, span=(('block' if c == 'P' else 'sentence') if stt == 'written' else None),
                                        layout=['prose'] if c == 'P' else ['list_item'], evidence='...')
                card1 = dict(seconds=200, chain=ch); card2 = json.loads(json.dumps(card1))
                for v in card2['chain'].values():
                    if rnd.random() < 0.08:
                        v['status'] = 'not' if v['status'] == 'written' else 'written'
                if who in ('both', 'a1'):
                    a1[aid] = card1
                if who in ('both', 'a2'):
                    a2[aid] = card2 if who == 'both' else card1
                fin['cards'][aid] = dict(chain=card1['chain'])
    mech = []
    for k, ann in enumerate(('a1', 'a2')):
        lab = {}
        for pid in range(40):
            ver = 'A' if (pid < 20) == (k == 0) else 'B'
            pP = 0.20 if ver == 'A' else 0.45
            lab['m%02d' % pid] = dict(version=ver, label='P' if rnd.random() < pP else rnd.choice(['E', 'I', 'E', 'S']))
        mech.append(dict(annotator=ann, labels=lab))
    paths = {}
    for name, obj in (('manifest', dict(answers=man)), ('a1', dict(annotator='a1', cards=a1)), ('a2', dict(annotator='a2', cards=a2)),
                      ('final', fin), ('mech1', mech[0]), ('mech2', mech[1])):
        paths[name] = os.path.join(tmp, name + '.json'); json.dump(obj, open(paths[name], 'w', encoding='utf-8'), ensure_ascii=False)
    out = os.path.join(tmp, 'summary.json')
    subprocess.run([sys.executable, '-I', os.path.join(HERE, 'score_coverage_experiment.py'), items_p, paths['manifest'], paths['a1'],
                    paths['a2'], paths['final'], out, '--mech', paths['mech1'], paths['mech2']], check=True)
    R = json.load(open(out, encoding='utf-8'))
    q1 = R['Q1_chain_coverage']['main']
    assert q1['delta_t'][0] < 0 and q1['delta_middle_t'][0] < q1['delta_t'][0], 'Q1: lists lose intermediate links'
    assert R['Q2_relocation']['moved_into_one_item'] > 0, 'Q2: some relations move into single items'
    assert R['Q3_connectives']['factor_minus_chain'][0] > 0, 'Q3: lists lose connectives on chain items only'
    assert R['Q4_fix']['delta_mid_t'][0] > 0, 'Q4: the fix restores intermediate links'
    assert R['agreement']['chain_presence']['all']['kappa'] > 0.4, 'agreement above the review line'
    assert R['Q6_mechanical']['P']['B_minus_A_points'][0] > 0, 'Q6: bullets raise parallel labels'
    n_x = sum(len(i.get('extra') or []) for i in items if i['use'] == 'formal')
    assert all(R['extra_records']['yes_of_n_formal'][c][1] == n_x for c in 'PLFR'), 'extra records counted per condition'
    assert 'K02' in R['extra_records']['per_item'], 'calibration extra records kept apart'
    q7 = R['Q7_four_models']
    assert q7['models'] == ['qwen', 'gemini38f', 'gpt54', 'sonnet55'] and q7['items'] == 24, 'Q7 pools four models over 24 items'
    assert q7['pooled_delta_t'][0] < 0 and q7['extension_agreement']['kappa'] > 0.4, 'Q7 recovers the loss; overlap agreement'
    lo = q7['leave_one_item_out']
    assert len(lo['per_item_dropped']) == 24 and all(v[0] is not None for v in lo['per_item_dropped'].values()), 'leave-one-out per item'
    assert lo['full_verdict'] == q7['verdict'][str(-10.0)], 'leave-one-out full verdict matches Q7'
    assert 'leave_one_item_out' in q1, 'Q1 also has leave-one-out'
    print('synthetic check passed')


if __name__ == '__main__':
    main()
