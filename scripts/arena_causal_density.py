#!/usr/bin/env python3
"""Within-prompt contrast of explicit causal marking: list answers against prose answers to the same why- or
how-mechanism prompt in the Arena data (both sides of one conversation). Mechanical and descriptive: it counts
causal connectives per 100 words, a proxy that cannot tell an unmarked cut from a mechanism left out, and the two
answers come from different models. Population and family rules as in Figure 3b (short prompts that set no format,
answers of at least 25 words).
Usage: python3 -I arena_causal_density.py out.json sample1.jsonl [sample2.jsonl ...]"""
import json, re, sys, random, statistics as st, collections

Q = [('why', re.compile(r'^\s*(why|how come)\b', re.I)),
     ('how-mech', re.compile(r'^\s*how (do|does|did|is|are|was|were)\b(?! i\b| you\b| we\b)', re.I)),
     ('how-to', re.compile(r'^\s*(how (to|do i|can i|should i|do you|can you|could i)|steps? to)\b', re.I)),
     ('enumerate', re.compile(r'^\s*(list|name|give me|suggest|recommend|what are (some|the))\b|\b(top \d+|best \w+ for)\b', re.I)),
     ('explain', re.compile(r'^\s*(explain|describe|what is|what are|what causes|what happens)\b', re.I))]
FMT = re.compile(r'(in|as|using) (a )?(bullet|list|table|paragraph|prose)|bullet|step by step|step-by-step|one word|sentence|paragraphs?\b', re.I)
ITEM = re.compile(r'^\s{0,12}(?:[-*•+]\s+|\d{1,2}[.)]\s+)')
CAUSAL = re.compile(r"\b(because|therefore|thus|hence|as a result|consequently|which means|this means|that means|"
                    r"leads? to|leading to|led to|causes|causing|caused|results? in|resulting in|due to|in turn|thereby|"
                    r"so that|that's why|that is why|this is why)\b", re.I)


def qtype(p):
    if len(p.split()) > 40 or FMT.search(p):
        return None
    for n, rx in Q:
        if rx.search(p):
            return n


def items(resp):
    fence = False; n = 0
    for l in resp.split('\n'):
        if l.strip().startswith('```'):
            fence = not fence; continue
        if not fence and ITEM.match(l):
            n += 1
    return n


def main():
    out = sys.argv[1]; seen = set(); conv = collections.defaultdict(dict)
    for f in sys.argv[2:]:
        for line in open(f, encoding='utf-8'):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            k = (r['id'], r['side'])
            if k in seen:
                continue
            seen.add(k)
            q = qtype(r['prompt'])
            w = len(r['resp'].split())
            if q is None or w < 25:
                continue
            conv[r['id']][r['side']] = dict(q=q, model=r['model'], w=w, n_items=items(r['resp']),
                                           causal=len(CAUSAL.findall(r['resp'])))
    res = {}
    for fam in ('why', 'how-mech', 'explain', 'how-to', 'enumerate'):
        pairs = []
        for cid, sides in conv.items():
            if len(sides) != 2 or sides['a']['q'] != fam:
                continue
            a, b = sides['a'], sides['b']
            L = [s for s in (a, b) if s['n_items'] >= 2]; Pr = [s for s in (a, b) if s['n_items'] == 0]
            if len(L) == 1 and len(Pr) == 1 and L[0]['model'] != Pr[0]['model']:
                pairs.append((100 * L[0]['causal'] / L[0]['w'], 100 * Pr[0]['causal'] / Pr[0]['w'], L[0]['w'], Pr[0]['w']))
        if not pairs:
            continue
        d = [l - p for l, p, _, _ in pairs]
        rng = random.Random(7); boots = []
        for _ in range(2000):
            s = [d[rng.randrange(len(d))] for _ in d]; boots.append(st.mean(s))
        boots.sort()
        res[fam] = dict(pairs=len(pairs), list_per100=round(st.mean(p[0] for p in pairs), 2), prose_per100=round(st.mean(p[1] for p in pairs), 2),
                        mean_diff=round(st.mean(d), 2), ci95=[round(boots[49], 2), round(boots[1949], 2)],
                        share_list_lower=round(sum(x < 0 for x in d) / len(d), 3), ties=sum(x == 0 for x in d),
                        list_words_median=sorted(p[2] for p in pairs)[len(pairs) // 2], prose_words_median=sorted(p[3] for p in pairs)[len(pairs) // 2])
    res['note'] = ('Pairs: the two answers to one prompt, one with two or more list items and one with none, from different models. '
                   'Causal connectives per 100 words; mean list minus prose with a bootstrap 95% interval over pairs. Descriptive only.')
    json.dump(res, open(out, 'w'), indent=1)
    for k, v in res.items():
        print(k, v)


if __name__ == '__main__':
    main()
