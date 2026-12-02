#!/usr/bin/env python3
"""Shared helpers for the follow-up analyses of Study 2 (rewrite segmentation, rewrites by more models, Study 3).

Layout parsing
  blocks(text)      Markdown answer -> list of blocks, each {'kind': 'heading'|'item'|'para', 'level', 'marker', 'text'}.
                    An item is a line opening with -, *, +, a bullet sign, or "1." / "1)", with its continuation
                    lines; a paragraph is a run of non-blank lines that open no item; a heading is a '#' line or a line
                    that is wholly bold or ends with ':' and holds no sentence ending.
  sentences(text)   Sentence split for model English: ends at . ! ? (with closing quotes or brackets) before
                    whitespace and an upper-case letter, a digit, a quote, or a bracket; not after common
                    abbreviations, initials, or inside a decimal number.
  units(text)       [(block_index, sentence_text)] in reading order, the unit used everywhere below.

Evidence location
  Annotator 1 quoted English evidence; annotator 2 quoted the literal Chinese translation shown beside the English
  (line by line). locate_en() maps an English quote to sentence indices by word-trigram containment;
  locate_zh() maps a Chinese quote to Chinese sentences by character-bigram containment and then to English
  sentences of the same line by position, when the line has the same number of sentences in both languages.

Texts come from the annotation app data (coverage_app_user1/data/, git-ignored), never from git."""
import json, os, re, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
APP1 = os.path.join(ROOT, 'coverage_app_user1', 'data')
EXPORT = os.path.join(ROOT, 'coverage_adjudication_app', 'saved', 'export')

# ---------------------------------------------------------------- loading


def load_texts():
    """answer_id -> {'answer', 'question', 'code', 'condition', 'model', 'answer_zh'} for all 248 Study 2 answers."""
    cards = json.load(open(os.path.join(APP1, 'cards.json'), encoding='utf-8'))['cards']
    key = json.load(open(os.path.join(APP1, 'key_RESEARCHER_ONLY.json'), encoding='utf-8'))['cards']
    zh = json.load(open(os.path.join(APP1, 'translations_zh.json'), encoding='utf-8'))
    out = {}
    for c in cards:
        k = key[c['card']]
        out[k['answer_id']] = dict(answer=c['answer'], question=c['question'], code=k['code'],
                                   condition=k['condition'], model=k['model'],
                                   answer_zh=(zh.get(c['card']) or {}).get('answer_zh'))
    return out


def load_final():
    return json.load(open(os.path.join(EXPORT, 'final.json'), encoding='utf-8'))['cards']


def load_annotator(n):
    return json.load(open(os.path.join(EXPORT, 'annotator%d_by_answer.json' % n), encoding='utf-8'))['cards']


def model_of(answer_id):
    return answer_id.partition('@')[2] or 'qwen'


# ---------------------------------------------------------------- layout

ITEM = re.compile(r'^(\s*)(?:([-*+•●▪])|(\d{1,2})[.)])\s+(.*)$')
HEAD = re.compile(r'^\s*#{1,6}\s+(.*)$')


def _is_heading(line):
    s = line.strip()
    if HEAD.match(s):
        return True
    core = s.strip('*_ ').strip()
    if re.fullmatch(r'(\*\*|__)[^*_]+(\*\*|__):?', s):       # a wholly bold line
        return True
    return bool(core) and s.endswith(':') and len(core.split()) <= 8 and not re.search(r'[.!?]\s', core)


def blocks(text):
    """Split a Markdown answer into headings, list items (with level and marker), and paragraphs."""
    out, cur = [], None

    def flush():
        nonlocal cur
        if cur is not None:
            cur['text'] = re.sub(r'\s+', ' ', cur['text']).strip()
            if cur['text']:
                out.append(cur)
        cur = None

    for raw in text.replace('\r\n', '\n').split('\n'):
        if not raw.strip():
            flush(); continue
        m = ITEM.match(raw)
        if m and not re.match(r'^\s*\*\*[^*]', raw):          # "**Bold** text" opens a paragraph, not an item
            flush()
            cur = dict(kind='item', level=len(m.group(1).expandtabs(4)) // 2,
                       marker=m.group(2) or (m.group(3) + '.'), text=m.group(4))
            continue
        if _is_heading(raw):
            flush(); out.append(dict(kind='heading', level=0, marker='', text=HEAD.sub(r'\1', raw).strip())); continue
        if cur is None:
            cur = dict(kind='para', level=0, marker='', text=raw.strip())
        else:                                                      # continuation line of an item or paragraph
            cur['text'] += ' ' + raw.strip()
    flush()
    return out


ABBR = {'e.g', 'i.e', 'etc', 'vs', 'dr', 'mr', 'mrs', 'ms', 'st', 'approx', 'no', 'fig', 'cf', 'al', 'ca', 'u.s',
        'a.m', 'p.m', 'jr', 'sr', 'inc', 'ltd', 'co', 'mt', 'est', 'resp'}
END = re.compile(r'([.!?]+["\'”’)\]*_]*)(\s+)(?=["\'“‘(\[*_]*[A-Z0-9$])')


def sentences(text):
    text = re.sub(r'\s+', ' ', text).strip()
    if not text:
        return []
    out, start = [], 0
    for m in END.finditer(text):
        end = m.end(1)
        prev = re.search(r'([A-Za-z][A-Za-z.]*)\.?$', text[start:m.start(1) + 1].rstrip('.!?'))
        word = (prev.group(1) if prev else '').lower().rstrip('.')
        if m.group(1).startswith('.') and (word in ABBR or re.fullmatch(r'[a-z]', word or '-')):
            continue                                               # an abbreviation or an initial
        out.append(text[start:end].strip()); start = m.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


def units(text):
    """[(block_index, block_kind, sentence)] in reading order."""
    res = []
    for bi, b in enumerate(blocks(text)):
        for s in (sentences(b['text']) if b['kind'] != 'heading' else [b['text']]):
            res.append((bi, b['kind'], s))
    return res


# ---------------------------------------------------------------- normalising and matching


def norm(s):
    s = unicodedata.normalize('NFKC', s)
    s = s.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    s = re.sub(r'[*_`#>]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip().lower()


def toks(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", norm(s))


def grams(tokens, n=3):
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def containment(part, whole, n=3):
    """Share of the word n-grams of `part` that occur in `whole`."""
    g = grams(toks(part), n)
    return len(g & grams(toks(whole), n)) / len(g) if g else 0.0


def locate_en(evidence, sents, thr=0.5):
    """Indices of the English sentences that an English evidence quote covers, and the share of the quote they explain."""
    pieces = [p for p in re.split(r'\.\.\.|…|\n', evidence or '') if p.strip()]
    eg = set().union(*[grams(toks(p)) for p in pieces]) if pieces else set()
    if not eg:
        return [], 0.0
    hit, covered = [], set()
    for i, s in enumerate(sents):
        sg = grams(toks(s))
        if sg and len(sg & eg) / len(sg) >= thr:
            hit.append(i); covered |= sg & eg
        elif sg and len(sg & eg) >= 4 and len(sg & eg) / len(eg) >= 0.6:   # a quote of part of a long sentence
            hit.append(i); covered |= sg & eg
    return hit, len(covered) / len(eg)


ZH_END = re.compile(r'(?<=[。！？])["”’）)]*')


def zh_sentences(line):
    parts, start = [], 0
    for m in re.finditer(r'[。！？]["”’）)]*', line):
        parts.append(line[start:m.end()].strip()); start = m.end()
    if line[start:].strip():
        parts.append(line[start:].strip())
    return [p for p in parts if p]


def zh_grams(s):
    s = re.sub(r'[\s*_`#>\-•:：,，、;；.。!！?？"“”\'‘’()（）]', '', s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def zh_line_map(answer, answer_zh):
    """Map each English unit index to (line, Chinese sentence) when the line-by-line translation has the same number
    of sentences per line; returns {unit_index: zh_sentence} (may be partial)."""
    en_lines = [l for l in answer.replace('\r\n', '\n').split('\n') if l.strip()]
    zh_lines = [l for l in (answer_zh or '').replace('\r\n', '\n').split('\n') if l.strip()]
    if len(en_lines) != len(zh_lines):
        return {}
    mapping, ui = {}, 0
    for el, zl in zip(en_lines, zh_lines):
        m = ITEM.match(el)
        body = m.group(4) if m else HEAD.sub(r'\1', el)
        es = sentences(body) if not _is_heading(el) else [body.strip()]
        zs = zh_sentences(ITEM.sub(r'\4', zl) if ITEM.match(zl) else zl) if not _is_heading(el) else [zl.strip()]
        if len(es) == len(zs):
            for j in range(len(es)):
                mapping[ui + j] = zs[j]
        ui += len(es)
    return mapping


def locate_zh(evidence, answer, answer_zh, n_units, thr=0.5):
    mp = zh_line_map(answer, answer_zh)
    eg = zh_grams(evidence or '')
    if not eg or not mp:
        return [], 0.0, len(mp) / max(n_units, 1)
    hit, covered = [], set()
    for i in range(n_units):
        z = mp.get(i)
        if z is None:
            continue
        zg = zh_grams(z)
        if zg and len(zg & eg) / len(zg) >= thr:
            hit.append(i); covered |= zg & eg
    return hit, len(covered) / len(eg), len(mp) / max(n_units, 1)


# ---------------------------------------------------------------- link location in prose answers


def span_ok(span, idx, unit_list):
    """Is a located set of sentence indices consistent with the adjudicated span class?"""
    if not idx:
        return False
    blocks_hit = {unit_list[i][0] for i in idx}
    if span == 'sentence':
        return len(idx) == 1
    if span == 'block':
        return len(idx) >= 2 and len(blocks_hit) == 1
    if span == 'across':
        return len(idx) >= 2 and len(blocks_hit) >= 2
    return False


def locate_links(answer_id, texts, final, a1, a2, cover_min=0.8):
    """For every link the adjudicated labels mark written in this answer: the sentence indices that realise it.
    Tries annotator 1's English quote, then annotator 2's Chinese quote; a location is accepted only if it explains
    at least `cover_min` of the quote and agrees with the adjudicated span class. Returns
    {rid: {'span', 'idx' or None, 'source', 'why'}} and the unit list."""
    t = texts[answer_id]; ul = units(t['answer']); sents = [u[2] for u in ul]
    res = {}
    for rid, lab in (final.get(answer_id, {}).get('chain') or {}).items():
        if lab.get('status') != 'written':
            continue
        span = lab.get('span'); tried = []
        e1 = ((a1.get(answer_id) or {}).get('chain') or {}).get(rid, {}).get('evidence')
        if e1:
            idx, cov = locate_en(e1, sents)
            if cov >= cover_min and span_ok(span, idx, ul):
                res[rid] = dict(span=span, idx=idx, source='a1', why=''); continue
            tried.append('a1 cov %.2f n %d' % (cov, len(idx)))
        e2 = ((a2.get(answer_id) or {}).get('chain') or {}).get(rid, {}).get('evidence')
        if e2:
            idx, cov, mapped = locate_zh(e2, t['answer'], t['answer_zh'], len(ul))
            if cov >= cover_min and span_ok(span, idx, ul):
                res[rid] = dict(span=span, idx=idx, source='a2', why=''); continue
            tried.append('a2 cov %.2f n %d mapped %.2f' % (cov, len(idx), mapped))
        res[rid] = dict(span=span, idx=None, source=None, why='; '.join(tried) or 'no evidence')
    return res, ul
