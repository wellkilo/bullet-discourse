#!/usr/bin/env python3
"""Linguistic profile of lists: human-written documents (GUM, written genres) against model answers (Arena 2025), with
one automatic pipeline on both sides (section 4, Table 10). Descriptive only; no relation labels are produced.

What it measures, with the same rules on both sides:
  lists      share of numbered lists; items per list; words per item; items of two or more sentences; items that end
             in terminal punctuation; label items (a label of at most six words, then a colon, before the text);
             lists in which every item is a label item.
  item       the opener of the next item: an explicit connective of Table 11 (implication-bearing, sequence, additive,
  boundary   contrast, elaboration; ambiguous connectives such as since, when, but are counted apart), a demonstrative
             (this, these, that, those, such) or nothing; checked at the start of the item and right after a label.
             Lexical chains: whether the next item repeats a content word of the item just before it, against the
             item two before it (same items, so length is held fixed); the excess is a proxy for linear progression
             (Danes 1974), which chains show and parallel sets do not.
  prose      the same opener classes at sentence boundaries outside lists, so each source is compared with itself.
  within     causal connectives per 100 words inside items.
Validation: on GUM, the opener detector is compared with the gold eRST dm signals of the same boundaries.
Clusters: a GUM document, an Arena conversation (both answers share a prompt); 95% intervals by cluster bootstrap.
Population of the Arena side: the Figure 3b population (English, no code, single turn, prompt of at most 40 words
that sets no format, answer of at least 25 words), question types why, how-mech, explain, how-to, enumerate.
GUM: the written genres of section 4 without reddit (its text is masked in the public release).
Usage: python3 -I ling_profile.py gum_root arena_all.jsonl[.gz] out.json [--boot 1000]"""
import collections, gzip, json, os, random, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gum_struct import read_rs4, relations, strip_rel  # noqa: E402

TOKRX = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*|[^\sA-Za-z0-9]")

# ---------------------------------------------------------------- lexicon (Table 11, abridged; lower case, tokens)
# Only expressions that can link a unit to the unit before it count as boundary marking. A subordinator that opens a
# unit ("If you heat it, it melts"; "Because ..., ...") usually relates two parts of that same unit, so it is counted
# apart ('sub') and never as marking of the boundary.
IMPL = ['so', 'therefore', 'thus', 'hence', 'consequently', 'as a result', 'as a consequence', 'accordingly',
        "that's why", 'that is why', "this is why", 'which is why', 'for this reason', 'for that reason', 'due to this',
        'because of this', 'because of that', 'this means', 'which means', 'that means', 'in turn', 'as such', 'thereby',
        'otherwise', 'nevertheless', 'nonetheless', 'even so', 'in that case', 'then again']
ALTLEX = re.compile(r"^(this|that|which|it|these) (in turn |then |also |further |ultimately |eventually |often |can |may |will |"
                    r"could |would )?(leads?|led|causes?|caused|results?|resulted|means|meant|allows?|enables?|makes?|"
                    r"creates?|triggers?|produces?|prevents?|forces?|lead|cause|result|allow|enable|make|create|trigger|"
                    r"produce|prevent|force)\b|^(this|that|it) (is|was|happens|occurs|works) (because|due to|why|so)\b")
AMB = ['but', 'however', 'yet', 'still']          # contrast or concession, linking to the unit before
TEMP = ['then', 'next', 'after that', 'afterwards', 'afterward', 'subsequently', 'eventually', 'later', 'meanwhile',
        'finally', 'lastly', 'first', 'firstly', 'second', 'secondly', 'third', 'thirdly', 'later on']
ADD = ['also', 'additionally', 'in addition', 'moreover', 'furthermore', 'plus', 'another', 'similarly', 'likewise',
       'besides', 'on top of that', 'and', 'or', 'alternatively', 'equally', 'in the same way']
CONTR = ['on the other hand', 'in contrast', 'by contrast', 'instead', 'conversely', 'on the contrary']
ELAB = ['for example', 'for instance', 'e.g.', 'specifically', 'in particular', 'in other words', 'that is', 'i.e.',
        'namely', 'in fact', 'indeed']
SUB = ['because', 'if', 'unless', 'only if', 'as long as', 'provided that', 'in case', 'although', 'though',
       'even though', 'even if', 'since', 'when', 'whenever', 'once', 'while', 'whereas', 'as', 'despite',
       'in spite of', 'in order to', 'so that', 'before', 'after', 'until', 'unlike']
DEM = ['this', 'these', 'that', 'those', 'such']
CLASSES = [('impl', IMPL), ('elab', ELAB), ('contr', CONTR), ('temp', TEMP), ('add', ADD), ('amb', AMB), ('sub', SUB),
           ('dem', DEM)]
PHRASES = sorted(((tuple(TOKRX.findall(p)), c) for c, ps in CLASSES for p in ps), key=lambda x: -len(x[0]))
LINKING = ('impl', 'amb', 'temp', 'add', 'contr', 'elab')
CAUSAL_IN = re.compile(r"\b(because|therefore|thus|hence|as a result|consequently|which means|this means|that means|"
                       r"leads? to|leading to|led to|causes|causing|caused|results? in|resulting in|due to|in turn|thereby|"
                       r"so that|that's why|that is why|this is why)\b")
STOP = set('''a an the and or but if of to in on at by for with from as is are was were be been being it its this that these
those there their they them he she his her we our you your i me my not no so do does did can could will would should may might
must have has had than then also very more most much many some any each such into about over under out up down just only
other which who whom what when where why how all both either neither one two three first second new well even because
while through between during before after again further own same too s t don't can't it's'''.split())

SENT_END = {'.', '!', '?'}
CLOSERS = set('"\'”’)]*_`')


def is_word(t):
    return any(ch.isalnum() for ch in t)


def stem(w):
    for suf in ('ingly', 'ings', 'ing', 'edly', 'ies', 'ied', 'ed', 'es', 'ly', 's'):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def content(tokens):
    return {stem(t.lower()) for t in tokens if t.isalpha() and len(t) >= 3 and t.lower() not in STOP}


def opener(tokens):
    """Class of the expression that opens a unit: one of LINKING, 'sub', 'dem', or None."""
    low = [t.lower().replace('’', "'") for t in tokens]
    while low and not is_word(low[0]):
        low = low[1:]
    if not low:
        return None
    if ALTLEX.match(' '.join(low[:6])):
        return 'impl'
    for ph, c in PHRASES:
        if tuple(low[:len(ph)]) != ph:
            continue
        nxt = low[len(ph)] if len(low) > len(ph) else ''
        if ph == ('so',) and nxt not in (',', 'the', 'a', 'an', 'it', 'they', 'this', 'that', 'we', 'you', 'he', 'she',
                                         'there', 'when', 'if', 'in', 'its', 'their', 'these', 'those', 'your', 'our',
                                         'his', 'her', 'i', 'people', 'one'):
            continue                      # "So many ...", "So far": not the connective
        if ph in (('first',), ('second',), ('third',)) and nxt != ',':
            continue                      # "First impressions": an ordinal adjective
        if ph == ('that', 'is') and nxt != ',':
            continue                      # "That is a problem": not "that is,"
        if ph == ('another',) and nxt in ('way', 'option', 'one', 'reason', 'factor', 'tip', 'thing', 'important', 'key',
                                          'common', 'major', 'possibility', 'benefit', 'consideration', 'idea'):
            return 'add'
        if ph == ('as',) and nxt in ('a', 'an', 'well', 'much', 'many', 'long', 'soon', 'far', 'for', 'such', 'part',
                                     'with', 'of', 'to', 'in'):
            continue                      # "As a rule", "As well": not the subordinator
        if ph == ('still',) and nxt not in (',',):
            continue                      # "Still water ...": an adjective
        return c
    return None


def label_split(tokens):
    """(is_label, text after the label, colon?). A label: 1-6 words, then a colon or an en/em dash, then more words."""
    words = 0
    for i, t in enumerate(tokens[:9]):
        if t in (':', '–', '—'):
            if 1 <= words <= 6 and any(is_word(x) for x in tokens[i + 1:]):
                return True, tokens[i + 1:], t == ':'
            return False, tokens, False
        if t in SENT_END:
            return False, tokens, False
        if is_word(t):
            words += 1
    return False, tokens, False


def n_sentences(tokens):
    n = 0
    for i, t in enumerate(tokens):
        if t in SENT_END:
            j = i + 1
            while j < len(tokens) and tokens[j] in CLOSERS:
                j += 1
            if j >= len(tokens) or (tokens[j][:1].isupper() or tokens[j][:1].isdigit()):
                n += 1
    tail = [t for t in tokens if t not in CLOSERS]
    if tail and tail[-1] not in SENT_END:
        n += 1
    return max(n, 1)


def terminal(tokens):
    tail = [t for t in tokens if t not in CLOSERS]
    return bool(tail) and tail[-1] in SENT_END


# ---------------------------------------------------------------- Arena side
Q = [('why', re.compile(r'^\s*(why|how come)\b', re.I)),
     ('how-mech', re.compile(r'^\s*how (do|does|did|is|are|was|were)\b(?! i\b| you\b| we\b)', re.I)),
     ('how-to', re.compile(r'^\s*(how (to|do i|can i|should i|do you|can you|could i)|steps? to)\b', re.I)),
     ('enumerate', re.compile(r'^\s*(list|name|give me|suggest|recommend|what are (some|the))\b|\b(top \d+|best \w+ for)\b', re.I)),
     ('explain', re.compile(r'^\s*(explain|describe|what is|what are|what causes|what happens)\b', re.I))]
FMT = re.compile(r'(in|as|using) (a )?(bullet|list|table|paragraph|prose)|bullet|step by step|step-by-step|one word|'
                 r'sentence|paragraphs?\b', re.I)
GROUP = {'why': 'explanatory', 'how-mech': 'explanatory', 'explain': 'explanatory', 'how-to': 'how-to',
         'enumerate': 'enumerate'}


def qtype(p):
    if len(p.split()) > 40 or FMT.search(p):
        return None
    for n, rx in Q:
        if rx.search(p):
            return n
    return None


def fam(m):
    m = m.lower()
    for k, v in (('claude', 'Anthropic'), ('gemini', 'Google'), ('gemma', 'Google'), ('gpt', 'OpenAI'), ('o3', 'OpenAI'),
                 ('o4', 'OpenAI'), ('chatgpt', 'OpenAI'), ('qwen', 'Qwen'), ('qwq', 'Qwen'), ('deepseek', 'DeepSeek'),
                 ('magistral', 'Mistral'), ('mistral', 'Mistral'), ('grok', 'xAI'), ('llama', 'Meta'),
                 ('command', 'Cohere'), ('nova', 'Amazon'), ('hunyuan', 'Tencent'), ('kimi', 'Moonshot'),
                 ('minimax', 'MiniMax')):
        if k in m:
            return v
    return 'other'


LIST_RX = re.compile(r'^(\s*)(?:([-*•+])|(\d{1,2})[.)])\s+(.*)$')


def md_clean(s):
    s = re.sub(r'!\[[^\]]*\]\([^)]*\)', ' ', s)
    s = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', s)
    s = re.sub(r'<[^>]{1,40}>', ' ', s)
    return re.sub(r'[*_`#]', '', s).strip()


def tokenize(s):
    return TOKRX.findall(md_clean(s))


def md_lists(resp):
    """Every run of same-level sister items (bullets or numbers) with up to two lead-in lines.
    Item: own text (item line plus indented continuation lines), whether it has nested items, raw first line."""
    lines = resp.split('\n'); fence = False; clean = []
    for l in lines:
        if l.strip().startswith('```'):
            fence = not fence; clean.append(None); continue
        clean.append(None if fence else l.rstrip().replace('\t', '    '))
    out = []; i = 0; used = set()
    while i < len(clean):
        l = clean[i]; m = LIST_RX.match(l) if l is not None else None
        if not m or i in used:
            i += 1; continue
        indent = len(m.group(1)); typ = 'unordered' if m.group(2) else 'ordered'
        items = []; j = i; blank = 0
        while j < len(clean):
            l2 = clean[j]
            if l2 is None:
                break
            if not l2.strip():
                blank += 1
                if blank > 1:
                    break
                j += 1; continue
            m2 = LIST_RX.match(l2); ind2 = len(l2) - len(l2.lstrip())
            if m2 and ind2 == indent:
                t2 = 'unordered' if m2.group(2) else 'ordered'
                if t2 != typ:
                    break
                items.append(dict(raw=m2.group(4).strip(), text=[m2.group(4).strip()], children=False)); used.add(j)
                blank = 0; j += 1; continue
            if items and ind2 > indent:
                if m2:
                    items[-1]['children'] = True
                elif not items[-1]['children']:
                    items[-1]['text'].append(l2.strip())
                blank = 0; j += 1; continue
            break
        lead = []; k = i - 1
        while k >= 0 and len(lead) < 2:
            if clean[k] is None:
                break
            if clean[k].strip():
                if LIST_RX.match(clean[k]):
                    break
                lead.insert(0, clean[k].strip())
            elif lead:
                break
            k -= 1
        out.append(dict(type=typ, lead=lead, items=items, start=i, end=j))
        i += 1                            # nested runs inside are lists of their own, as in GUM
    return out, clean


def prose_sentences(clean, list_spans):
    """Sentence token lists per prose paragraph (lines outside lists, headings, tables and code)."""
    inside = set()
    for a, b in list_spans:
        inside.update(range(a, b))
    paras, cur = [], []
    for idx, l in enumerate(clean):
        if l is None or idx in inside or not l.strip() or l.lstrip().startswith(('#', '|', '>')) or \
                re.match(r'^\s*(\*\*|__)[^*_]+(\*\*|__)\s*:?\s*$', l) or \
                re.match(r'^\s*([-*_]\s*){3,}$', l) or LIST_RX.match(l):
            if cur:
                paras.append(' '.join(cur)); cur = []
            continue
        cur.append(l.strip())
    if cur:
        paras.append(' '.join(cur))
    out = []
    for p in paras:
        sents = [tokenize(s) for s in re.split(r'(?<=[.!?])["”’)\]]*\s+(?=["“(]?[A-Z0-9])', p)]
        sents = [s for s in sents if sum(map(is_word, s)) >= 3]
        if len(sents) >= 2:
            out.append(sents)
    return out


def arena_units(path):
    opener_f = gzip.open if path.endswith('.gz') else open
    seen = set()
    with opener_f(path, 'rt', encoding='utf-8') as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            k = (r['id'], r['side'])
            if k in seen:
                continue
            seen.add(k)
            q = qtype(r['prompt'])
            if q is None or len(r['resp'].split()) < 25:
                continue
            lists, clean = md_lists(r['resp'])
            L = []
            for ls in lists:
                items = []
                for it in ls['items']:
                    raw = it['raw']
                    bold = bool(re.match(r'^(\*\*|__)[^*_]{1,80}(\*\*|__)\s*\S', raw)) and not re.match(r'^(\*\*|__).*(\*\*|__)\s*$', raw)
                    items.append(dict(tokens=tokenize(' '.join(it['text'])), children=it['children'], bold=bold))
                L.append(dict(type=ls['type'], lead=tokenize(' '.join(ls['lead'])), items=items))
            yield dict(cluster='A:' + r['id'], source='model', qtype=q, group=GROUP[q], family=fam(r['model']),
                       lists=L, prose=prose_sentences(clean, [(x['start'], x['end']) for x in lists]))


# ---------------------------------------------------------------- GUM side
TAG = re.compile(r'^<(/?)([a-zA-Z0-9_]+)([^>]*?)(/?)>\s*$')
WRITTEN = {'academic', 'bio', 'essay', 'fiction', 'letter', 'news', 'textbook', 'voyage', 'whow'}   # reddit masked
CLITIC = {"n't", "'s", "'re", "'ve", "'ll", "'d", "'m", "n’t", "’s", "’re", "’ve", "’ll", "’d", "’m"}


def read_gum(path):
    toks = []; items = []; lists = []; lid = iid = sid = pid = hid = 0; cur = dict(s=None, p=None, head=None); bold = 0
    with open(path, encoding='utf8') as fh:
        for line in fh:
            line = line.rstrip('\n')
            if not line.strip():
                continue
            m = TAG.match(line)
            if m:
                close, name, attrs, empty = m.groups()
                if empty:
                    continue
                if not close:
                    if name == 's':
                        sid += 1; cur['s'] = sid
                    elif name == 'p':
                        pid += 1; cur['p'] = pid
                    elif name == 'head':
                        hid += 1; cur['head'] = hid
                    elif name == 'hi' and 'bold' in attrs:
                        bold += 1
                    elif name == 'list':
                        lid += 1; t = re.search(r'type="([a-z]+)"', attrs)
                        lists.append((lid, t.group(1) if t else 'unordered'))
                    elif name == 'item':
                        iid += 1; items.append((iid, lists[-1][0] if lists else 0, lists[-1][1] if lists else 'unordered'))
                else:
                    if name in ('s', 'p', 'head'):
                        cur[name] = None
                    elif name == 'hi' and bold:
                        bold -= 1
                    elif name == 'list' and lists:
                        lists.pop()
                    elif name == 'item' and items:
                        items.pop()
                continue
            toks.append(dict(word=line.split('\t')[0], s=cur['s'], p=cur['p'], head=cur['head'], items=tuple(items),
                             bold=bold > 0))
    return toks


def merge_clitics(words):
    """Undo GUM's splitting of clitics and of hyphenated words, so that GUM text can be tokenized like Arena text."""
    out = []; i = 0
    while i < len(words):
        w = words[i]
        if out and w.lower() in CLITIC:
            out[-1] += w
        elif w == '-' and out and is_word(out[-1]) and i + 1 < len(words) and is_word(words[i + 1]):
            out[-1] += '-' + words[i + 1]; i += 1
        else:
            out.append(w)
        i += 1
    return out


def gum_tokens(words):
    return tokenize(' '.join(merge_clitics(words)))


def gum_units(root):
    docs = sorted(f[:-4] for f in os.listdir(os.path.join(root, 'xml')) if f.startswith('GUM_'))
    for d in docs:
        g = re.match(r'GUM_([a-z]+)_', d).group(1)
        if g not in WRITTEN:
            continue
        toks = read_gum(os.path.join(root, 'xml', d + '.xml'))
        # lists: innermost item of each token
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
        for iid, idx in own.items():
            by_list.setdefault(meta[iid][0], []).append(iid)
        L = []
        for lid, iids in by_list.items():
            first = own[iids[0]][0]
            lead = []
            if first > 0 and not toks[first - 1]['items']:
                s = toks[first - 1]['s']; h = toks[first - 1]['head']
                k = first - 1
                while k >= 0 and not toks[k]['items'] and ((s is not None and toks[k]['s'] == s) or (h is not None and toks[k]['head'] == h)):
                    lead.insert(0, toks[k]['word']); k -= 1
            items = []
            for iid in iids:
                idx = own[iid]; w = gum_tokens([toks[i]['word'] for i in idx])
                b = [toks[i]['bold'] for i in idx if is_word(toks[i]['word'])]
                items.append(dict(tokens=w, children=bool(parents.get(iid)), bold=bool(b) and b[0] and not all(b),
                                  first=idx[0], last=idx[-1]))
            L.append(dict(type=meta[iids[0]][1], lead=gum_tokens(lead), items=items))
        # prose: sentences of the same paragraph, outside lists and headings
        sents = collections.OrderedDict()
        for i, t in enumerate(toks):
            if t['items'] or t['head'] is not None or t['s'] is None:
                continue
            sents.setdefault((t['p'], t['s']), []).append(i)
        paras = collections.OrderedDict()
        for (p, s), idx in sents.items():
            paras.setdefault(p, []).append(idx)
        prose = []
        for p, ss in paras.items():
            if p is None:
                continue
            ss = [x for x in ss if sum(is_word(toks[i]['word']) for i in x) >= 3]
            if len(ss) >= 2:
                prose.append([gum_tokens([toks[i]['word'] for i in x]) for x in ss])
        yield dict(cluster='G:' + d, source='human', qtype=g, group='how-to' if g == 'whow' else 'expository',
                   family='human', lists=L, prose=prose, doc=d, toks=toks)


# ---------------------------------------------------------------- measures
def describe_list(ls):
    """Per-list records: item rows and boundary rows."""
    rows_i, rows_b = [], []
    its = ls['items']
    labs = [label_split(it['tokens']) for it in its]
    for it, (isl, rest, colon) in zip(its, labs):
        w = [t for t in it['tokens'] if is_word(t)]
        if not w:
            continue
        rows_i.append(dict(words=len(w), multi=n_sentences(it['tokens']) >= 2, term=terminal(it['tokens']),
                           label=isl and colon, label_any=isl, bold=it['bold'],
                           causal=len(CAUSAL_IN.findall(' '.join(t.lower() for t in it['tokens']))), children=it['children']))
    for k in range(len(its) - 1):
        a, b = its[k], its[k + 1]
        if not any(map(is_word, a['tokens'])) or not any(map(is_word, b['tokens'])):
            continue
        isl, rest, _ = labs[k + 1]
        o_start = opener(b['tokens']); o_label = opener(rest) if isl else None
        o = o_start or o_label
        cb, ca = content(b['tokens']), content(a['tokens'])
        row = dict(op=o, op_start=o_start, chain=bool(cb & ca), simple=not a['children'] and not b['children'])
        if k >= 1:
            cz = content(its[k - 1]['tokens'])
            row['chain1'] = bool(cb & ca); row['chain2'] = bool(cb & cz)
        rows_b.append(row)
    return rows_i, rows_b


def boot_ratio(per_cluster, B, seed=7):
    """per_cluster: list of (num, den). Returns (estimate, lo, hi) in percent."""
    pcs = [x for x in per_cluster if x[1] > 0]
    if not pcs:
        return None
    est = 100 * sum(x[0] for x in pcs) / sum(x[1] for x in pcs)
    if B <= 0 or len(pcs) < 2:
        return [round(est, 2), None, None]
    rnd = random.Random(seed); v = []
    n = len(pcs)
    for _ in range(B):
        s = rnd.choices(pcs, k=n)
        den = sum(x[1] for x in s)
        v.append(100 * sum(x[0] for x in s) / den if den else 0)
    v.sort()
    return [round(est, 2), round(v[int(0.025 * B)], 2), round(v[int(0.975 * B) - 1], 2)]


def boot_diff(per_cluster, B, seed=7):
    """per_cluster: list of (a, b, den): percentage difference (a - b)/den."""
    pcs = [x for x in per_cluster if x[2] > 0]
    if not pcs:
        return None
    est = 100 * (sum(x[0] for x in pcs) - sum(x[1] for x in pcs)) / sum(x[2] for x in pcs)
    if B <= 0 or len(pcs) < 2:
        return [round(est, 2), None, None]
    rnd = random.Random(seed); v = []
    for _ in range(B):
        s = rnd.choices(pcs, k=len(pcs)); den = sum(x[2] for x in s)
        v.append(100 * (sum(x[0] for x in s) - sum(x[1] for x in s)) / den if den else 0)
    v.sort()
    return [round(est, 2), round(v[int(0.025 * B)], 2), round(v[int(0.975 * B) - 1], 2)]


OPS = ['impl', 'amb', 'temp', 'add', 'contr', 'elab', 'sub', 'dem']


def profile(units, B):
    C = collections.defaultdict(lambda: collections.Counter()); words = []; ilen = []
    n_lists = n_items = n_bound = n_sb = 0; clusters = set(); list_clusters = set(); n_units = 0
    for u in units:
        n_units += 1; clusters.add(u['cluster'])
        c = C[u['cluster']]
        if u['lists']:
            list_clusters.add(u['cluster'])
        for ls in u['lists']:
            ri, rb = describe_list(ls)
            if len(ls['items']) < 2 or not ri:
                continue
            n_lists += 1; c['lists'] += 1; c['ordered'] += ls['type'] == 'ordered'
            c['label_all'] += all(r['label'] for r in ri) and len(ri) >= 2
            c['list_items'] += len(ri)
            for r in ri:
                n_items += 1; c['items'] += 1; ilen.append(r['words'])
                for f in ('multi', 'term', 'label', 'label_any', 'bold', 'children'):
                    c['i_' + f] += r[f]
                c['i_words'] += r['words']; c['i_causal'] += r['causal']
            for r in rb:
                n_bound += 1; c['b'] += 1
                c['b_none'] += r['op'] is None; c['b_any'] += r['op'] in LINKING
                for o in OPS:
                    c['b_' + o] += r['op'] == o
                c['b_start_impl'] += r['op_start'] == 'impl'
                if 'chain1' in r:
                    c['c_den'] += 1; c['c1'] += r['chain1']; c['c2'] += r['chain2']
                if r['simple']:
                    c['bs'] += 1; c['bs_impl'] += r['op'] == 'impl'; c['bs_none'] += r['op'] is None
        for para in u['prose']:
            for s1, s2 in zip(para, para[1:]):
                o = opener(s2); n_sb += 1; c['s'] += 1
                c['s_none'] += o is None; c['s_any'] += o in LINKING
                for x in OPS:
                    c['s_' + x] += o == x
    pc = lambda num, den: boot_ratio([(C[k][num], C[k][den]) for k in C], B)
    res = dict(units=n_units, clusters=len(clusters), clusters_with_lists=len(list_clusters), lists=n_lists,
               items=n_items, item_boundaries=n_bound, sentence_boundaries=n_sb,
               words_per_item_median=st.median(ilen) if ilen else None,
               words_per_item_mean=round(st.mean(ilen), 1) if ilen else None,
               items_per_list_mean=round(n_items / n_lists, 2) if n_lists else None,
               ordered_lists=pc('ordered', 'lists'), label_all_lists=pc('label_all', 'lists'),
               items_multi_sentence=pc('i_multi', 'items'), items_terminal_punct=pc('i_term', 'items'),
               items_label_colon=pc('i_label', 'items'), items_label_colon_or_dash=pc('i_label_any', 'items'),
               items_bold_lead=pc('i_bold', 'items'), items_with_nested=pc('i_children', 'items'),
               causal_per_100_words_in_items=pc('i_causal', 'i_words'),
               item_opener={o: pc('b_' + o, 'b') for o in OPS + ['none', 'any']},
               item_opener_impl_at_start_only=pc('b_start_impl', 'b'),
               item_opener_simple_items=dict(n=sum(C[k]['bs'] for k in C), impl=pc('bs_impl', 'bs'), none=pc('bs_none', 'bs')),
               sentence_opener={o: pc('s_' + o, 's') for o in OPS + ['none', 'any']},
               chain_adjacent=pc('c1', 'c_den'), chain_two_back=pc('c2', 'c_den'),
               chain_excess=boot_diff([(C[k]['c1'], C[k]['c2'], C[k]['c_den']) for k in C], B),
               chain_n=sum(C[k]['c_den'] for k in C))
    return res


def validate(root):
    """Opener detector against the gold eRST dm signals of GUM (written genres, reddit excluded): a unit counts as
    opening with a gold connective when eRST marks its first word as a dm signal, whatever relation that signal serves.
    Sentence boundaries inside prose paragraphs and boundaries between sister items are checked."""
    CLS = {'causal-cause': 'impl', 'causal-result': 'impl', 'contingency-condition': 'impl', 'explanation-evidence': 'impl',
           'explanation-justify': 'impl', 'explanation-motivation': 'impl', 'purpose-goal': 'impl',
           'adversative-concession': 'impl', 'joint-sequence': 'seq', 'elaboration-additional': 'elab',
           'restatement-partial': 'elab', 'adversative-contrast': 'contr', 'adversative-antithesis': 'contr',
           'joint-list': 'indep', 'joint-disjunction': 'indep', 'joint-other': 'indep'}
    out = collections.defaultdict(collections.Counter); sense = collections.Counter(); misaligned = 0
    for u in gum_units(root):
        d = u['doc']; toks = u['toks']
        nodes, kids, sig, types, sec, pos = read_rs4(os.path.join(root, 'rst', 'rstweb', d + '.rs4'))
        if pos != len(toks):
            misaligned += 1; continue
        dm = {}
        for sid, lst in sig.items():
            rel = strip_rel(nodes[sid]['rel']) if sid in nodes else ''
            for typ, sub, tk in lst:
                if typ == 'dm' and tk:
                    for x in tk.split(','):
                        if x.strip().isdigit():
                            dm[int(x) - 1] = CLS.get(rel, 'other')
        bounds = []
        for i in range(len(toks) - 1):
            a, b = toks[i], toks[i + 1]
            if a['items'] or b['items'] or a['head'] is not None or b['head'] is not None:
                continue
            if a['s'] != b['s'] and a['p'] == b['p'] and a['p'] is not None:
                bounds.append(('sentence', i + 1))
        own = collections.defaultdict(list)
        for i, t in enumerate(toks):
            if t['items']:
                own[(t['items'][-1][1], t['items'][-1][0])].append(i)
        by_list = collections.defaultdict(list)
        for (lid, iid), idx in own.items():
            by_list[lid].append((iid, idx))
        for lid, its in by_list.items():
            its.sort()
            for (i1, x1), (i2, x2) in zip(its, its[1:]):
                bounds.append(('item', x2[0]))
        for kind, j in bounds:
            jw = j
            while jw < len(toks) and not is_word(toks[jw]['word']):
                jw += 1
            det = opener(gum_tokens([t['word'] for t in toks[j:j + 10]]))
            gd = jw in dm
            o = out[kind]; o['n'] += 1
            for name, hit in (('linking', det in LINKING), ('any', det in LINKING or det == 'sub')):
                o[name + '_det'] += hit; o[name + '_both'] += hit and gd
            o['gold'] += gd
            if det in LINKING and gd:
                sense[(det, dm[jw])] += 1
    res = dict(rule='gold: eRST marks the first word of the unit as a dm signal; detector: the opener rules of this '
                    'script ("linking" excludes subordinators, "any" includes them)', misaligned_docs=misaligned)
    for kind, o in out.items():
        r = dict(boundaries=o['n'], gold_dm_first_word=o['gold'])
        for name in ('linking', 'any'):
            r[name] = dict(detected=o[name + '_det'], both=o[name + '_both'],
                           precision=round(100 * o[name + '_both'] / o[name + '_det'], 1) if o[name + '_det'] else None,
                           recall=round(100 * o[name + '_both'] / o['gold'], 1) if o['gold'] else None)
        res[kind] = r
    res['class_when_both_detector_by_gold_relation'] = {'%s|%s' % k: v for k, v in sense.most_common()}
    return res


def main():
    gum, arena, out = sys.argv[1], sys.argv[2], sys.argv[3]
    B = int(sys.argv[sys.argv.index('--boot') + 1]) if '--boot' in sys.argv else 1000
    G = list(gum_units(gum))
    A = list(arena_units(arena))
    for u in G:
        u.pop('toks', None)
    res = dict(note='Automatic, descriptive profile; identical rules on both sides; no relation labels. Intervals: 95%% '
                    'cluster bootstrap (GUM document, Arena conversation), %d resamples.' % B,
               gum_commit=open(os.path.join(gum, 'COMMIT_USED.txt')).read().strip() if os.path.exists(os.path.join(gum, 'COMMIT_USED.txt')) else None,
               human={}, model={}, model_by_family={})
    res['human']['all'] = profile(G, B)
    for g in ('how-to', 'expository'):
        res['human'][g] = profile([u for u in G if u['group'] == g], B)
    res['model']['all'] = profile(A, B)
    for g in ('explanatory', 'how-to', 'enumerate'):
        res['model'][g] = profile([u for u in A if u['group'] == g], B)
    for q in ('why', 'how-mech', 'explain'):
        res['model'][q] = profile([u for u in A if u['qtype'] == q], B)
    fams = collections.Counter(u['family'] for u in A if u['group'] == 'explanatory')
    for f, n in fams.most_common():
        if n >= 100:
            res['model_by_family'][f] = profile([u for u in A if u['group'] == 'explanatory' and u['family'] == f], 0)
    res['validation_on_gum_gold'] = validate(gum)
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()
