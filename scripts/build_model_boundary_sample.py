#!/usr/bin/env python3
"""Annotation package for the model-side counterpart of the GUM finding in section 4: which relations cross the
boundary between two sister list items in model answers (Arena 2025, explanatory questions), labelled by people with
the label set of the relation trial (I, S, E, X, P, N, U), beside GUM item boundaries whose eRST relation is known.

Sample (fixed seed, drawn before any label exists):
  Arena  --per-type boundaries for each of why, how-mech, explain (default 80): the Figure 3b population; one answer
         per conversation; boundaries between two sister items that both have no nested items and at least three
         words; one boundary per answer, drawn uniformly.
  GUM    --gum anchors (default 60): sister item boundaries in the written genres without reddit, drawn uniformly,
         with the eRST relation at the boundary kept in the key only.
Every boundary is shown with the question (Arena) or the heading context (GUM), the lead-in and the whole list, with
the two items marked; layout is visible, as it was for the eRST annotators. Two annotators get the same boundaries in
different random orders; the source is not named, although style may reveal it.
Stratified by period (--periods): the same rule in each of Arena 55k (2023: models released April 2023 - early 2024),
Arena 100k (June - August 2024) and Arena 140k (April - July 2025), --per-type boundaries per question type and
period; the second argument is then the data_raw root and --frozen names the 2025 snapshot.
Added strata (2026-11-17; drawn after all of the above from a separate random stream, so the boundaries above are the
same with or without them; only the case numbers and orders change):
  --api2026 N   list boundaries from the 2026 API answers to the 400 Arena explanatory questions (analyze_api_2026,
                answers kept as in the paper), N per question type; of these, --gpt6 K per type come from the three
                GPT-6 models and N - K from the other models. Within each group a prompt is used once; the model is
                drawn among those whose answer to that prompt has a candidate boundary.
  --prose N     boundaries between two adjacent sentences of one prose paragraph (outside lists, headings, tables and
                code; both sentences at least three words) in the answers of every period (2023-2025, and 2026 when
                --api2026 is given), N per question type and period, one per conversation (2026: per prompt). The key
                records whether the second sentence opens with a linking connective (ling_profile.opener), so marked
                and unmarked boundaries can be reported apart, as in Table 3.
Usage: python3 -I build_model_boundary_sample.py gum_root arena_all.jsonl.gz outdir [--per-type 80] [--gum 60] [--seed 20261112]
       python3 -I build_model_boundary_sample.py gum_root data_raw outdir --periods --frozen arena_all.jsonl.gz --per-type 34
               [--api2026 34 --gpt6 12 --prose 8]"""
import collections, csv, gzip, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ling_profile as lp                         # noqa: E402
from gum_struct import read_rs4, relations, strip_rel  # noqa: E402

CLS = {'causal-cause': 'I', 'causal-result': 'I', 'contingency-condition': 'I', 'explanation-evidence': 'I',
       'explanation-justify': 'I', 'explanation-motivation': 'I', 'purpose-goal': 'I', 'adversative-concession': 'I',
       'joint-sequence': 'S', 'elaboration-additional': 'E', 'restatement-partial': 'E', 'adversative-contrast': 'X',
       'adversative-antithesis': 'X', 'joint-list': 'P', 'joint-disjunction': 'P', 'joint-other': 'P'}


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def nwords(s):
    return sum(map(lp.is_word, lp.tokenize(s)))


def arena_candidates(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fh:
        return candidates_from_rows(json.loads(l) for l in fh)


def period_rows(root, frozen):
    """Arena answers of the three periods, as records of the 2025 snapshot (id, side, model, prompt, resp, period):
    2023 = Arena 55k (models released April 2023 - early 2024), 2024 = Arena 100k (June - August 2024),
    2025 = Arena 140k (April - July 2025). Filters as in temporal_sources.py."""
    import temporal_sources as ts
    pq = os.path.join(root, 'arena_100k', 'arena-explorer-preference-100k.parquet')
    srcs = (('2023', ts.arena55k(root)), ('2024', ts.arena100k_parquet(root) if os.path.exists(pq) else ts.arena100k(root)),
            ('2025', ts.arena140k(frozen)))
    out = collections.defaultdict(list)
    for per, it in srcs:
        for r in it:
            out[per].append(dict(id=r['cluster'], side=r['side'], model=r['model'], prompt=r['prompt'], resp=r['resp'],
                                 period=per))
    return out


def api2026_rows(root):
    """The 2026 API answers to the 400 Arena explanatory questions, as period_rows records (id = prompt id, side = model
    file tag), with the developer as family; answers kept as analyze_api_2026 keeps them."""
    from analyze_api_2026 import META, run_path, load
    P = {}
    for l in open(os.path.join(root, 'api_runs', 'prompts', 'arena_explanatory_400.jsonl'), encoding='utf-8'):
        x = json.loads(l); P[x['id']] = x['prompt']
    out = []
    for tag, (name, co, role, _) in META.items():
        p = run_path(root, 'arena', tag)
        if role != '2026' or not os.path.exists(p):
            continue
        ok, _, _ = load(p)
        for i in sorted(ok):
            out.append(dict(id=i, side=tag, model=name, family=co, prompt=P[i], resp=ok[i]['answer'], period='2026'))
    return out


SPLIT = re.compile(r'(?<=[.!?])["”’)\]]*\s+(?=["“(]?[A-Z0-9])')     # the sentence split of ling_profile.prose_sentences


def prose_paragraphs(clean, list_spans):
    """Prose paragraphs as lists of raw sentences, with the line filter of ling_profile.prose_sentences."""
    inside = set()
    for a, b in list_spans:
        inside.update(range(a, b))
    paras, cur = [], []
    for idx, l in enumerate(clean):
        if l is None or idx in inside or not l.strip() or l.lstrip().startswith(('#', '|', '>')) or \
                re.match(r'^\s*(\*\*|__)[^*_]+(\*\*|__)\s*:?\s*$', l) or \
                re.match(r'^\s*([-*_]\s*){3,}$', l) or lp.LIST_RX.match(l):
            if cur:
                paras.append(' '.join(cur)); cur = []
            continue
        cur.append(l.strip())
    if cur:
        paras.append(' '.join(cur))
    return [[x.strip() for x in SPLIT.split(p) if x.strip()] for p in paras]


def prose_candidates(rows):
    """Answers (explanatory questions, 25 words or more) with at least one pair of adjacent prose sentences of three
    words or more each."""
    by_type = collections.defaultdict(list); seen = set()
    for r in rows:
        k = (r['id'], r['side'])
        if k in seen:
            continue
        seen.add(k)
        q = lp.qtype(r['prompt'])
        if q not in ('why', 'how-mech', 'explain') or len(r['resp'].split()) < 25:
            continue
        lists, clean = lp.md_lists(r['resp'])
        paras = prose_paragraphs(clean, [(x['start'], x['end']) for x in lists])
        cands = [(pi, si) for pi, ss in enumerate(paras) for si in range(len(ss) - 1)
                 if nwords(ss[si]) >= 3 and nwords(ss[si + 1]) >= 3]
        if cands:
            by_type[q].append(dict(row=r, paras=paras, cands=cands, has_list=bool(lists)))
    return by_type


def render_prose(c, pi, si):
    ss = list(c['paras'][pi])
    ss[si] = '⟦A ' + ss[si] + ' A⟧'; ss[si + 1] = '⟦B ' + ss[si + 1] + ' B⟧'
    return '[One paragraph of the answer]\n' + ' '.join(ss)


def candidates_from_rows(rows):
    by_type = collections.defaultdict(list); seen = set()
    for r in rows:
        k = (r['id'], r['side'])
        if k in seen:
            continue
        seen.add(k)
        q = lp.qtype(r['prompt'])
        if q not in ('why', 'how-mech', 'explain') or len(r['resp'].split()) < 25:
            continue
        lists, clean = lp.md_lists(r['resp'])
        cands = []
        for li, ls in enumerate(lists):
            its = ls['items']
            for kx in range(len(its) - 1):
                a, b = its[kx], its[kx + 1]
                if a['children'] or b['children']:
                    continue
                ta, tb = ' '.join(a['text']), ' '.join(b['text'])
                if nwords(ta) >= 3 and nwords(tb) >= 3:
                    cands.append((li, kx))
        if cands:
            by_type[q].append(dict(row=r, lists=lists, cands=cands))
    return by_type


def render_arena(c, li, kx):
    ls = c['lists'][li]; out = []
    for l in ls['lead']:
        out.append(l)
    for i, it in enumerate(ls['items']):
        mark = '- ' if ls['type'] == 'unordered' else '%d. ' % (i + 1)
        text = ' '.join(it['text'])
        if i == kx:
            text = '⟦A ' + text + ' A⟧'
        elif i == kx + 1:
            text = '⟦B ' + text + ' B⟧'
        if it['children']:
            text += '  [nested items omitted]'
        out.append(mark + text)
    return '\n'.join(out)


def detok(words):
    s = ' '.join(lp.merge_clitics(words))
    s = re.sub(r' ([.,;:!?%)\]])', r'\1', s); s = re.sub(r'([(\[$]) ', r'\1', s)
    s = re.sub(r'" (.*?) "', r'"\1"', s); s = re.sub(r"(\w) ([’'])(\s)", r"\1\2\3", s)
    return s


def gum_candidates(root):
    out = []
    for u in lp.gum_units(root):
        d = u['doc']; toks = u['toks']
        nodes, kids, sig, types, sec, pos = read_rs4(os.path.join(root, 'rst', 'rstweb', d + '.rs4'))
        if pos != len(toks):
            continue
        gold = collections.defaultdict(list)
        for r in relations(nodes, kids, sig, types):
            gold[r['j']].append(strip_rel(r['rel']))
        own = collections.OrderedDict(); meta = {}
        for i, t in enumerate(toks):
            if t['items']:
                iid, lid, typ = t['items'][-1]
                own.setdefault(iid, []).append(i); meta[iid] = (lid, typ)
        parents = collections.defaultdict(set)
        for t in toks:
            for x in t['items'][:-1]:
                parents[x[0]].add(t['items'][-1][0])
        by_list = collections.OrderedDict()
        for iid in own:
            by_list.setdefault(meta[iid][0], []).append(iid)
        for lid, iids in by_list.items():
            first = own[iids[0]][0]
            lead_idx = []
            k = first - 1
            if k >= 0 and not toks[k]['items']:
                s, h = toks[k]['s'], toks[k]['head']
                while k >= 0 and not toks[k]['items'] and ((s is not None and toks[k]['s'] == s) or (h is not None and toks[k]['head'] == h)):
                    lead_idx.insert(0, k); k -= 1
            heading = []
            for kk in range(first - 1, -1, -1):
                if toks[kk]['head'] is not None:
                    hid = toks[kk]['head']; heading = [x['word'] for x in toks if x['head'] == hid]; break
            items = [dict(text=detok([toks[i]['word'] for i in own[iid]]), children=bool(parents.get(iid)),
                          last=own[iid][-1]) for iid in iids]
            for kx in range(len(items) - 1):
                a, b = items[kx], items[kx + 1]
                if a['children'] or b['children'] or nwords(a['text']) < 3 or nwords(b['text']) < 3:
                    continue
                rels = gold.get(a['last'], [])
                out.append(dict(doc=d, list_type=meta[iids[0]][1], lead=detok([toks[i]['word'] for i in lead_idx]),
                                heading=detok(heading), items=items, k=kx, gold_relations=rels,
                                gold_class=[CLS.get(x, 'other') for x in rels]))
    return out


def render_gum(c):
    out = []
    if c['heading']:
        out.append('Section heading: ' + c['heading'])
    if c['lead'] and c['lead'] != c['heading']:
        out.append(c['lead'])
    for i, it in enumerate(c['items']):
        mark = '- ' if c['list_type'] == 'unordered' else '%d. ' % (i + 1)
        text = it['text']
        if i == c['k']:
            text = '⟦A ' + text + ' A⟧'
        elif i == c['k'] + 1:
            text = '⟦B ' + text + ' B⟧'
        out.append(mark + text)
    return '\n'.join(out)


GUIDE = '''# List-item relation annotation

For each case, label the relation between the two marked items, ⟦A … A⟧ and ⟦B … B⟧, as the text states it.
Read the question or heading, the lead-in and the whole list first. Judge the content of A and B; the bullets and
numbers do not decide the label. Use one label:
  I  the text supports an implication between A and B: so / because / if could be added without changing the
     meaning, or one item denies an expectation raised by the other (cause, result, condition, concession, purpose,
     evidence). That a reader could invent a link does not count: the text itself must support it.
  S  no such link, but swapping A and B would change the meaning: steps or events in time order.
  E  swapping would change the meaning: one item is a detail, instance or restatement of the other.
  X  A and B are compared symmetrically for a difference.
  P  symmetric and independent: each relates to the same topic, question or heading, not to the other item.
  N  no relation can be seen.
  U  the text suggests a link but does not give enough to support it.
For I, also write the direction: AB if A is the cause, condition or evidence and B the result or claim, BA if the
other way round. Write one row per case in your CSV (case, label, direction, note). Do not consult other annotators,
any key file, or any AI tool.
'''


GUIDE2 = '''# Relation annotation: list items and sentences

For each case, label the relation between the two marked units, ⟦A … A⟧ and ⟦B … B⟧, as the text states it. The two
units are either two neighbouring items of a list or two neighbouring sentences of a paragraph. Read the question or
heading, and the lead-in and the whole list or paragraph, first. Judge the content of A and B; bullets and numbers do
not decide the label. Use one label:
  I  the text supports an implication between A and B: so / because / if could be added without changing the
     meaning, or one unit denies an expectation raised by the other (cause, result, condition, concession, purpose,
     evidence). That a reader could invent a link does not count: the text itself must support it.
  S  no such link, but swapping A and B would change the meaning: steps or events in time order.
  E  swapping would change the meaning: one unit is a detail, instance or restatement of the other.
  X  A and B are compared symmetrically for a difference.
  P  symmetric and independent: each relates to the same topic, question or heading, not to the other unit.
  N  no relation can be seen.
  U  the text suggests a link but does not give enough to support it.
For I, also write the direction: AB if A is the cause, condition or evidence and B the result or claim, BA if the
other way round. Write one row per case in your CSV (case, label, direction, note). Do not consult other annotators,
any key file, or any AI tool.
'''


def main():
    gum, arena, out = sys.argv[1], sys.argv[2], sys.argv[3]
    per_n, ng, seed = arg('--per-type', 80), arg('--gum', 60), arg('--seed', 20261112)
    rnd = random.Random(seed); os.makedirs(out, exist_ok=True)
    cases = []
    if '--periods' in sys.argv:          # stratified by period: arena is then the data_raw root, --frozen the 2025 file
        P = period_rows(arena, arg('--frozen', ''))
        strata = [(per, candidates_from_rows(P[per])) for per in ('2023', '2024', '2025')]
    else:
        strata = [('2025', arena_candidates(arena))]
    pool_sizes = {}
    for per, A in strata:
        for q in ('why', 'how-mech', 'explain'):
            conv = collections.OrderedDict()
            for c in A[q]:
                conv.setdefault(c['row']['id'], []).append(c)
            convs = list(conv.items())
            pool_sizes[per + ' ' + q] = dict(answers=len(A[q]), conversations=len(convs),
                                             boundaries=sum(len(c['cands']) for c in A[q]))
            for cid, cs in rnd.sample(convs, min(per_n, len(convs))):
                c = rnd.choice(cs); li, kx = rnd.choice(c['cands'])
                r = c['row']
                cases.append(dict(source='model', period=per, qtype=q, conversation_id=r['id'], side=r['side'],
                                  model=r['model'], family=lp.fam(r['model']), list_type=c['lists'][li]['type'],
                                  list_index=li, k=kx + 1, question=r['prompt'], text=render_arena(c, li, kx)))
    G = gum_candidates(gum); pool_sizes['gum'] = dict(boundaries=len(G), docs=len({g['doc'] for g in G}))
    for g in rnd.sample(G, min(ng, len(G))):
        cases.append(dict(source='human', qtype='gum_' + re.match(r'GUM_([a-z]+)_', g['doc']).group(1), doc=g['doc'],
                          list_type=g['list_type'], k=g['k'] + 1, gold_relations=g['gold_relations'],
                          gold_class=g['gold_class'], question=None, text=render_gum(g)))
    n26, k6, npr = arg('--api2026', 0), arg('--gpt6', 0), arg('--prose', 0)
    if n26 or npr:                       # added strata: a separate stream, so the draws above do not change
        rx = random.Random(seed + 1000)
        rows26 = api2026_rows(arena) if n26 else []
        if n26:
            A26 = candidates_from_rows(rows26)
            for q in ('why', 'how-mech', 'explain'):
                for grp, n in (('gpt6', k6), ('other', n26 - k6)):
                    byp = collections.OrderedDict()
                    for c in A26[q]:
                        if c['row']['side'].startswith('openrouter__gpt-6') == (grp == 'gpt6'):
                            byp.setdefault(c['row']['id'], []).append(c)
                    pool_sizes['2026 %s %s' % (q, grp)] = dict(prompts=len(byp), answers=sum(len(v) for v in byp.values()),
                                                                boundaries=sum(len(c['cands']) for v in byp.values() for c in v))
                    for pid, cs in rx.sample(list(byp.items()), min(n, len(byp))):
                        c = rx.choice(cs); li, kx = rx.choice(c['cands']); r = c['row']
                        cases.append(dict(source='model', unit='item', period='2026', group26=grp, qtype=q,
                                          conversation_id=r['id'], side=r['side'], model=r['model'], family=r['family'],
                                          list_type=c['lists'][li]['type'], list_index=li, k=kx + 1, question=r['prompt'],
                                          text=render_arena(c, li, kx)))
        if npr:
            PR = P if '--periods' in sys.argv else {'2025': []}
            pstrata = [(per, prose_candidates(PR[per])) for per in sorted(PR)] + ([('2026', prose_candidates(rows26))] if n26 else [])
            for per, A in pstrata:
                for q in ('why', 'how-mech', 'explain'):
                    conv = collections.OrderedDict()
                    for c in A[q]:
                        conv.setdefault(c['row']['id'], []).append(c)
                    pool_sizes['prose %s %s' % (per, q)] = dict(answers=len(A[q]), conversations=len(conv),
                                                               boundaries=sum(len(c['cands']) for c in A[q]))
                    for cid, cs in rx.sample(list(conv.items()), min(npr, len(conv))):
                        c = rx.choice(cs); pi, si = rx.choice(c['cands']); r = c['row']
                        b = c['paras'][pi][si + 1]; t = lp.tokenize(b); isl, rest, _ = lp.label_split(t)
                        o = lp.opener(t) or (lp.opener(rest) if isl else None)
                        cases.append(dict(source='model', unit='sentence', period=per, qtype=q, conversation_id=r['id'],
                                          side=r['side'], model=r['model'], family=r.get('family') or lp.fam(r['model']),
                                          has_list=c['has_list'], b_opener=o, b_linked=o in lp.LINKING,
                                          question=r['prompt'], text=render_prose(c, pi, si)))
    ids = list(range(1, len(cases) + 1)); rnd.shuffle(ids)
    for c, i in zip(cases, ids):
        c['case'] = i
    cases.sort(key=lambda c: c['case'])
    json.dump(dict(note='RESEARCHER ONLY. Do not show to annotators. Sample drawn before any label, seed %d.' % seed,
                   seed=seed, pool=pool_sizes, cases=cases), open(os.path.join(out, 'boundary_key_RESEARCHER_ONLY.json'), 'w',
                                                                  encoding='utf-8'), ensure_ascii=False, indent=1)
    for a in (1, 2):
        order = [c for c in cases]; random.Random(seed + a).shuffle(order)
        lines = [GUIDE2 if (n26 or npr) else GUIDE]
        for c in order:
            lines.append('## Case %d' % c['case'])
            lines.append('')
            if c['question']:
                lines.append('Question: ' + c['question'].strip())
                lines.append('')
            lines.append(c['text'])
            lines.append('')
            lines.append('Label: ____   Direction (I only): ____')
            lines.append('')
        open(os.path.join(out, 'boundary_annotator%d.txt' % a), 'w', encoding='utf-8').write('\n'.join(lines))
        with open(os.path.join(out, 'boundary_annotator%d_blank.csv' % a), 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh); w.writerow(['case', 'label', 'direction', 'note'])
            for c in order:
                w.writerow([c['case'], '', '', ''])
    print(json.dumps(dict(cases=len(cases), by_source=collections.Counter(c['source'] for c in cases),
                          by_type=collections.Counter(c['qtype'] for c in cases),
                          by_period=collections.Counter(c.get('period') for c in cases),
                          by_unit=collections.Counter(c.get('unit', 'item') for c in cases if c['source'] == 'model'),
                          by_group26=collections.Counter(c.get('group26') for c in cases if c.get('group26')),
                          pool=pool_sizes), ensure_ascii=False))


if __name__ == '__main__':
    main()
