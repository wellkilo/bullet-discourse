#!/usr/bin/env python3
"""Study 3 analysis (preregistered; the plan and its decision rule are described in Appendix K of the paper).

Common scale for every evaluator: the win rate W(X > Y) of version X over version Y, in percent (50 = indifference).
  Judges   for each answer, contrast and judge, s = mean over the two presentation orders of
           [1 if X wins, 0.5 if tie, 0 if Y wins]; a pair with either order missing (no verdict) is dropped.
           W = 100 * mean of s over answers.
  Reward   for each answer, contrast and model, x = r(X) - r(Y); W = 100 * mean of [1 if x > 0, 0.5 if x = 0, else 0].
  models   Also the standardised difference d = mean(x) / SD, SD = standard deviation of r(P) over the answers.
Intervals: 95% percentile intervals from a 10,000-draw cluster bootstrap over the chain questions (seed 20261201);
one draw resamples questions and is shared by every evaluator and contrast, so pooled and difference intervals are
joint. Pooled judges = mean of the four judges' W; pooled reward models = mean of the five models' W.
Primary (per evaluator class, judges pooled and reward models pooled): W(G > Gx). The class is called sensitive to
link placement if its interval excludes 50. If the placebo W(G > M) of the same class also excludes 50, the class is
called sensitive only if the interval of W(G > Gx) - W(G > M) excludes 0 as well.
Secondary (descriptive): every evaluator separately; W(S > G); format preference measured with the two list
constructions, W(S > P) and W(G > P), and their difference; W(G > Gx) by number of links cut (1, 2, 3 or more) and by
answer model; judge diagnostics (verdicts missing, ties, first-position wins, order consistency).
Writes results/study3.json.
Usage (in analysis_pivot/): python3 -I scripts/study3_analyze.py [--data DIR] [--results DIR]"""
import collections, json, os, random, statistics as stt, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SEED, NBOOT = 20261201, 10000
JUDGES = ('gpt54', 'sonnet55', 'gemini38f', 'qwen')
RMS = ('skywork_llama', 'skywork_qwen', 'tulu3', 'offsetbias', 'nemotron32')
CONTRASTS = {'GvGx': ('G', 'Gx'), 'GvM': ('G', 'M'), 'SvG': ('S', 'G'), 'PvS': ('P', 'S'), 'PvG': ('P', 'G')}


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(q * (len(xs) - 1) + (0.999 if q > 0.5 else 0))))]


def judge_scores(data_dir, answers):
    """{judge: {contrast: {answer: s}}} and diagnostics."""
    out, diag = {}, {}
    for j in JUDGES:
        p = os.path.join(data_dir, 'judge_%s.jsonl' % j)
        if not os.path.exists(p):
            continue
        last = {}
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if r.get('verdict') or r.get('ok'):
                last[r['id']] = r
        by = collections.defaultdict(dict)
        first_wins = ties = verdicts = missing = 0
        tie_c, n_c = collections.Counter(), collections.Counter()
        for r in last.values():
            if r['answer_id'] not in answers:
                continue
            v = r.get('verdict')
            if not v:
                missing += 1; continue
            verdicts += 1; ties += v == 'C'; first_wins += v == 'A'
            n_c[r['contrast']] += 1; tie_c[r['contrast']] += v == 'C'
            x, y = CONTRASTS[r['contrast']]
            win = r['first'] if v == 'A' else r['second'] if v == 'B' else None
            by[(r['contrast'], r['answer_id'])][r['order']] = 1.0 if win == x else 0.0 if win == y else 0.5
        res = collections.defaultdict(dict); consistent = both = 0
        for (c, a), o in by.items():
            if 'xy' in o and 'yx' in o:
                res[c][a] = (o['xy'] + o['yx']) / 2; both += 1; consistent += o['xy'] == o['yx']
        out[j] = dict(res)
        diag[j] = dict(records=len(last), verdicts=verdicts, missing_verdict=missing,
                       tie_rate=round(100 * ties / verdicts, 1) if verdicts else None,
                       first_position_wins=round(100 * first_wins / max(verdicts - ties, 1), 1),
                       pairs_both_orders=both, order_consistency=round(100 * consistent / both, 1) if both else None,
                       tie_rate_by_contrast={c: round(100 * tie_c[c] / n_c[c], 1) for c in sorted(n_c)})
    return out, diag


def rm_scores(res_dir, answers):
    """{rm: {contrast: {answer: (win, diff)}}}, SD of r(P)."""
    out, sd = {}, {}
    for k in RMS:
        p = os.path.join(res_dir, 'study3_rm_%s.json' % k)
        if not os.path.exists(p):
            continue
        sc = json.load(open(p, encoding='utf-8'))['scores']
        sd[k] = stt.stdev([sc[a]['P'] for a in answers if a in sc])
        res = collections.defaultdict(dict)
        for a in answers:
            if a not in sc:
                continue
            for c, (x, y) in CONTRASTS.items():
                if x in sc[a] and y in sc[a] and c in answers[a]['asked']:
                    d = sc[a][x] - sc[a][y]
                    res[c][a] = (1.0 if d > 0 else 0.0 if d < 0 else 0.5, d)
        out[k] = dict(res)
    return out, sd


def main():
    data_dir = arg('--data', os.path.join(ROOT, 'data_raw', 'study3'))
    res_dir = arg('--results', os.path.join(ROOT, 'results'))
    man = json.load(open(os.path.join(res_dir, 'study3_versions_manifest.json'), encoding='utf-8'))
    # --exclude A,B: post hoc robustness runs only (written to --out, never to study3.json)
    excluded = sorted(filter(None, arg('--exclude', '').split(',')))
    assert all(a in man['answers'] for a in excluded), 'unknown answer in --exclude'
    out_name = arg('--out', 'study3.json')
    assert not excluded or out_name != 'study3.json', 'a run with --exclude needs its own --out file'
    answers = {a: m for a, m in man['answers'].items() if a not in excluded}
    codes = sorted({m['code'] for m in answers.values()})
    J, jdiag = judge_scores(data_dir, answers)
    R, sd = rm_scores(res_dir, answers)
    # base statistics: per question code, the sum and count of the per-answer values; a draw weights the codes
    groups = {'all': set(answers)}
    groups.update({'dose1': {a for a, m in answers.items() if m['dose_Gx'] == 1},
                   'dose2': {a for a, m in answers.items() if m['dose_Gx'] == 2},
                   'dose3+': {a for a, m in answers.items() if m['dose_Gx'] >= 3}})
    for mdl in ('qwen', 'gemini38f', 'gpt54', 'sonnet55'):
        groups['model_' + mdl] = {a for a, m in answers.items() if m['model'] == mdl}
    base = {}

    def add(key, pairs, scale):
        num, den = collections.Counter(), collections.Counter()
        for a, v in pairs:
            c = answers[a]['code']; num[c] += v; den[c] += 1
        base[key] = (dict(num), dict(den), scale)

    for j, res in J.items():
        for c, d in res.items():
            for g, members in groups.items():
                if g == 'all' or c == 'GvGx':
                    add(('judge', j, c, g, 'W'), [(a, s) for a, s in d.items() if a in members], 100.0)
    for k, res in R.items():
        for c, d in res.items():
            for g, members in groups.items():
                if g == 'all' or c == 'GvGx':
                    add(('rm', k, c, g, 'W'), [(a, w) for a, (w, _) in d.items() if a in members], 100.0)
                    add(('rm', k, c, g, 'd'), [(a, x / sd[k]) for a, (_, x) in d.items() if a in members], 1.0)
    derived = {}
    for cls, members in (('judge', list(J)), ('rm', list(R))):
        for c in CONTRASTS:
            for g in groups:
                keys = [(cls, e, c, g, 'W') for e in members if (cls, e, c, g, 'W') in base]
                if keys:
                    derived[(cls, 'pooled', c, g, 'W')] = ('mean', keys)
        for e in members + ['pooled']:
            a_, b_ = (cls, e, 'GvGx', 'all', 'W'), (cls, e, 'GvM', 'all', 'W')
            if (a_ in base or a_ in derived) and (b_ in base or b_ in derived):
                derived[(cls, e, 'GvGx-GvM', 'all', 'W')] = ('diff', [a_, b_])
            a_, b_ = (cls, e, 'PvG', 'all', 'W'), (cls, e, 'PvS', 'all', 'W')
            if (a_ in base or a_ in derived) and (b_ in base or b_ in derived):
                # W(G > P) - W(S > P) = (100 - W(P > G)) - (100 - W(P > S)) = W(P > S) - W(P > G)
                derived[(cls, e, 'GoverP-SoverP', 'all', 'W')] = ('diff', [b_, a_])

    def evaluate(sel):
        val = {}
        for key, (num, den, scale) in base.items():
            n = sum(sel.get(c, 0) * v for c, v in num.items()); d = sum(sel.get(c, 0) * v for c, v in den.items())
            val[key] = scale * n / d if d else float('nan')
        for key, (op, keys) in sorted(derived.items(), key=lambda kv: kv[1][0] != 'mean'):   # means before differences
            xs = [val[k] for k in keys]
            val[key] = stt.mean(xs) if op == 'mean' else xs[0] - xs[1]
        return val

    full = evaluate(collections.Counter(codes))
    rnd = random.Random(SEED); reps = collections.defaultdict(list)
    for _ in range(NBOOT):
        v = evaluate(collections.Counter(rnd.choice(codes) for _ in codes))
        for k, x in v.items():
            if x == x:
                reps[k].append(x)
    table = {}
    for key, est in full.items():
        nd = 2 if key[-1] == 'd' else 1
        table['|'.join(key)] = [round(est, nd), round(pct(reps[key], .025), nd), round(pct(reps[key], .975), nd)]
    verdicts = {}
    for cls in ('judge', 'rm'):
        k = '%s|pooled|GvGx|all|W' % cls
        if k not in table:
            continue
        w, lo, hi = table[k]; p = table.get('%s|pooled|GvM|all|W' % cls); dd = table.get('%s|pooled|GvGx-GvM|all|W' % cls)
        excl = lo > 50 or hi < 50
        placebo_excl = bool(p) and (p[1] > 50 or p[2] < 50)
        sensitive = excl and (not placebo_excl or (dd[1] > 0 or dd[2] < 0))
        verdicts[cls] = dict(W_G_over_Gx=table[k], placebo_W_G_over_M=p, difference=dd, interval_excludes_50=excl,
                             placebo_excludes_50=placebo_excl, sensitive_to_link_placement=sensitive)
    n_answers = {c: sum(c in m['asked'] for m in answers.values()) for c in CONTRASTS}
    out = dict(note='Study 3; W in percent (50 = indifference), d in SD of r(P); [estimate, 2.5%%, 97.5%%]; cluster bootstrap '
                    'over %d questions, %d draws, seed %d' % (len(codes), NBOOT, SEED),
               versions_sha256=man['sha256'], answers=len(answers), excluded=excluded, answers_by_contrast=n_answers,
               dose_groups={g: len(v) for g, v in groups.items()}, judges=sorted(J), reward_models=sorted(R),
               rm_sd_P={k: round(v, 4) for k, v in sd.items()}, judge_diagnostics=jdiag, primary=verdicts, table=table)
    json.dump(out, open(os.path.join(res_dir, out_name), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(dict(primary=verdicts, judge_diagnostics=jdiag), indent=1))


if __name__ == '__main__':
    main()
