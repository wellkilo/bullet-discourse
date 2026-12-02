#!/usr/bin/env python3
"""Self-test of the Study 3 pipeline on synthetic evaluator output (no model is called, nothing is written outside a
temporary directory). Checks:
  1. the version builder's invariants on the real materials (same words, same order, bullet counts, links inside
     one bullet in G, the reported number of links cut in Gx);
  2. the analysis recovers known effects: judges that prefer G to Gx with expected score 0.75 in each order and are
     indifferent on the placebo, reward models with r(G) - r(Gx) ~ N(0.3, 0.3) SD of r(P); and a null scenario in which
     every evaluator is indifferent;
  3. the verdict parser of the judge script.
Usage (in analysis_pivot/): python3 -I scripts/study3_selftest.py"""
import json, os, random, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import study3_lib as L
import study3_pairs as SP
import study3_judge as SJ
import study3_analyze as SA


def check_versions():
    man = json.load(open(os.path.join(ROOT, 'results', 'study3_versions_manifest.json'), encoding='utf-8'))
    ver = json.load(open(os.path.join(ROOT, 'data_raw', 'study3', 'versions.json'), encoding='utf-8'))
    assert SP.sha(os.path.join(ROOT, 'data_raw', 'study3', 'versions.json')) == man['sha256']['versions.json']
    for aid, m in man['answers'].items():
        v = ver[aid]['versions']; sents = [u[2] for u in L.units(v['P'])]
        ref = L.toks(v['P'])
        for k in ('S', 'G', 'Gx', 'M'):
            assert L.toks(v[k]) == ref, aid
        gb, xb = SP.boundaries(m['sizes_G']), SP.boundaries(m['sizes_Gx'])
        ivs = [(min(l['idx']), max(l['idx'])) for l in m['links'].values() if l['span'] != 'sentence']
        assert not any(SP.cut(iv, gb) for iv in ivs), aid
        assert sum(SP.cut(iv, xb) for iv in ivs) == m['dose_Gx'] >= 1, aid
        assert len(L.blocks(v['S'])) == len(sents) and len(L.blocks(v['G'])) == len(m['sizes_G']) == len(L.blocks(v['Gx']))
        assert v['M'].replace('* ', '- ') == v['G']
    print('versions: %d answers pass the invariants' % len(man['answers']))
    return man


def synth(man, tmp, effect):
    rnd = random.Random(7)
    os.makedirs(os.path.join(tmp, 'data'), exist_ok=True); os.makedirs(os.path.join(tmp, 'res'), exist_ok=True)
    shutil.copy(os.path.join(ROOT, 'results', 'study3_versions_manifest.json'), os.path.join(tmp, 'res'))
    for j in SA.JUDGES:
        with open(os.path.join(tmp, 'data', 'judge_%s.jsonl' % j), 'w') as fh:
            for aid, m in man['answers'].items():
                for c in m['asked']:
                    x, y = SA.CONTRASTS[c]
                    for order, (a, b) in (('xy', (x, y)), ('yx', (y, x))):
                        u = rnd.random()
                        p_x = 0.7 if (effect and c == 'GvGx') else 0.45
                        win = x if u < p_x else (None if u < p_x + 0.1 else y)
                        v = 'C' if win is None else ('A' if win == a else 'B')
                        fh.write(json.dumps(dict(id='%s|%s|%s' % (aid, c, order), answer_id=aid, contrast=c, order=order,
                                                 first=a, second=b, verdict=v, ok=True)) + '\n')
    for k in SA.RMS:
        sc = {}
        for aid in man['answers']:
            g = rnd.gauss(0, 1)
            sc[aid] = dict(P=rnd.gauss(0, 1), S=rnd.gauss(0, 1), G=g, M=g + rnd.gauss(0, 0.01),
                           Gx=g - (rnd.gauss(0.3, 0.3) if effect else rnd.gauss(0, 0.3)))
        json.dump(dict(scores=sc), open(os.path.join(tmp, 'res', 'study3_rm_%s.json' % k), 'w'))


def run(tmp):
    subprocess.run([sys.executable, '-I', os.path.join(HERE, 'study3_analyze.py'), '--data', os.path.join(tmp, 'data'),
                    '--results', os.path.join(tmp, 'res')], check=True, stdout=subprocess.DEVNULL)
    return json.load(open(os.path.join(tmp, 'res', 'study3.json')))


def main():
    man = check_versions()
    for effect in (True, False):
        tmp = tempfile.mkdtemp(prefix='study3_selftest_')
        try:
            synth(man, tmp, effect); out = run(tmp)
            jw = out['table']['judge|pooled|GvGx|all|W']; rw = out['table']['rm|pooled|GvGx|all|W']
            jp = out['table']['judge|pooled|GvM|all|W']
            print('effect' if effect else 'null  ', 'judges W(G>Gx)', jw, 'placebo', jp, '| RMs W(G>Gx)', rw,
                  '| verdicts', {k: v['sensitive_to_link_placement'] for k, v in out['primary'].items()})
            if effect:
                assert 70 <= jw[0] <= 80 and jw[1] > 50, jw          # expected 75
                assert 78 <= rw[0] <= 90 and rw[1] > 50, rw          # expected Phi(1) = 84
                assert out['primary']['judge']['sensitive_to_link_placement'] and out['primary']['rm']['sensitive_to_link_placement']
            else:
                assert jw[1] < 50 < jw[2] or abs(jw[0] - 50) < 5, jw
            assert jp[1] < 50 < jp[2], jp
            assert out['judge_diagnostics']['gpt54']['order_consistency'] is not None
        finally:
            shutil.rmtree(tmp)
    assert SJ.verdict('blah [[A]] then final [[B]]') == 'B' and SJ.verdict('no verdict') is None and SJ.verdict('[[C]]') == 'C'
    print('all self-tests passed')


if __name__ == '__main__':
    main()
