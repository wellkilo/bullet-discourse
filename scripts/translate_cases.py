#!/usr/bin/env python3
"""Chinese reference translations for the annotation app (annotation_app/), so that annotators can check their reading
of the English. The English text is what they label; the translation is shown beside it as an aid only.

A translation can change exactly what the annotation measures: Chinese prose readily adds connectives (因此, 所以, 但是 …)
where the English has none, and an added connective turns an unstated relation into a stated one. The prompt therefore
asks for a literal, line-by-line translation that adds, drops, merges and reorders nothing, and keeps the unit markers
⟦A … A⟧ / ⟦B … B⟧ and the list prefixes in place. Every result is checked:
  - the same number of lines, each with the same unit markers and the same list prefix as its source line;
  - inside the two marked units, the number of relation connectives in the Chinese may not exceed the number of
    relation connectives in the English (CONN_EN / CONN_ZH); a case that adds one is retranslated once, with the extra
    words named and the English connectives that must stay listed, and the attempt whose count is closest to the
    English is kept (a bare "remove the connectives" made the model drop genuine ones too); a case that still adds one
    keeps the flag 'added_connective' for the researcher to review by hand.
Degenerate runs (a phrase repeated ten times or more) are replaced by placeholders and restored untranslated.
Fixed notes such as "[One paragraph of the answer]" are kept out of the model's hands and replaced by fixed Chinese.

Input: annotation_app/data/main_annotator1.json (all main cases; annotator 2 has the same cases) and practice.json.
Output: annotation_app/data/translations_zh.json, written after every case, so runs resume where they stopped.
The API key comes from the environment, never from a file in the project.
Usage: python3 -I translate_cases.py annotation_app/data [--model deepseek-ai/DeepSeek-V3] [--workers 10] [--limit N]
       python3 -I translate_cases.py annotation_app/data --report     # summary of the output file, no API calls"""
import datetime, hashlib, json, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE, KEYVAR = 'https://api.siliconflow.cn/v1', 'SILICONFLOW_API_KEY'
FIXED = {'[One paragraph of the answer]': '[回答中的一段]', '[One paragraph of the text]': '[文中的一段]',
         '[nested items omitted]': '[下级条目从略]'}
HEAD = 'Section heading: '
PREFIX = re.compile(r'^(\s*(?:[-*+•]|\d+[.)])\s+)')
MARKS = ('⟦A', 'A⟧', '⟦B', 'B⟧')
CONN_EN = re.compile(r"\b(so|because|therefore|thus|hence|since|consequently|accordingly|as a result|which means|this means|"
                     r"due to|owing to|thanks to|lead(?:s|ing)? to|led to|contribut(?:e|es|ed|ing) to|results? in|resulting in|caus(?:e|es|ed|ing)|in the case of|if|unless|although|though|"
                     r"even though|but|however|yet|whereas|while|nevertheless|instead|so that|in order to)\b", re.I)
CONN_ZH = re.compile(r'因此|所以|因为|由于|从而|于是|因而|以致|导致|如果|假如|若是|除非|虽然|尽管|但是|然而|不过|可是|'
                     r'(?<!冷)却|反而|而是|以便')   # 结果 and 为了 left out: mostly the noun "result" and purpose "to"
SYSTEM = """你是严谨的英译中译者，为语言学标注任务提供参考译文。标注者要判断两个相邻单位之间的篇章关系，所以译文必须逐行直译，不得改变原文表达出来的关系。

规则：
1. 输入是 JSON：question（可能为空）和 lines（逐行原文）。输出 JSON：{"question": 译文, "lines": [逐行译文]}，lines 的条数必须与输入完全相同，一一对应；空行输出空字符串。
2. 原样保留以下符号，位置不变：单位标记 ⟦A、A⟧、⟦B、B⟧（标记之间只放对应文字的译文）；行首的列表符号和编号（如 "- "、"* "、"1. "、"2) "）；加粗符号 **；表格竖线 |；代码、公式、网址、数字和单位。
3. 不要增加原文没有的连接词或关系词，例如 因此、所以、因为、由于、从而、于是、导致、如果、虽然、但是、然而、而且、此外、同时、首先、其次。原文没有连接词的地方，中文也不加，哪怕读起来生硬。原文有的连接词照实翻译。
4. 不要合并、拆分或调换句子，不要省略内容，不要补充解释，不要改正原文的错误。
5. 专有名词用通行译名，没有通行译名的保留英文。
6. 只输出 JSON，不要任何其他文字。"""
LOCK = threading.Lock()


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def split_fixed(line):
    """Fixed notes and the 'Section heading:' label are handled here, not by the model."""
    s = line.strip()
    if s in FIXED:
        return 'fixed', FIXED[s]
    return 'text', line


def call(key, model, msgs, max_tokens):
    body = dict(model=model, messages=msgs, temperature=0, max_tokens=max_tokens, stream=False)
    req = urllib.request.Request(BASE + '/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
                                          'User-Agent': 'research-script/1.0'})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.load(r)
            return d['choices'][0]['message']['content'], d.get('usage', {})
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(5 * 2 ** attempt); continue
            raise RuntimeError('HTTP %d: %s' % (e.code, e.read()[:300]))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < 5:
                time.sleep(5 * 2 ** attempt); continue
            raise RuntimeError(str(e))


def parse(content):
    s = content.strip()
    s = re.sub(r'^```(?:json)?\s*|\s*```$', '', s)
    i, j = s.find('{'), s.rfind('}')
    return json.loads(s[i:j + 1])


def units(text):
    """Text inside the two marked units."""
    return ' '.join(re.findall(r'⟦A(.*?)A⟧', text, re.S) + re.findall(r'⟦B(.*?)B⟧', text, re.S))


def check(src_lines, zh_lines):
    """Structural problems (a list of strings; empty means the translation is usable)."""
    bad = []
    if len(zh_lines) != len(src_lines):
        return ['line count %d != %d' % (len(zh_lines), len(src_lines))]
    for i, (s, z) in enumerate(zip(src_lines, zh_lines)):
        if not isinstance(z, str):
            bad.append('line %d not a string' % i); continue
        if [s.count(m) for m in MARKS] != [z.count(m) for m in MARKS]:
            bad.append('line %d markers' % i)
        ps, pz = PREFIX.match(s), PREFIX.match(z)
        if bool(ps) != bool(pz) or (ps and ps.group(1).strip() != pz.group(1).strip()):
            bad.append('line %d list prefix' % i)
        if s.strip() and not z.strip():
            bad.append('line %d empty' % i)
    return bad


def added(src, zh):
    """Relation connectives inside the marked units: Chinese words beyond the English count."""
    ne, wz = len(CONN_EN.findall(units(src))), CONN_ZH.findall(units(zh))
    return wz if len(wz) > ne else []


RUN = re.compile(r'((.{2,40}?)(?:\s*>\s*|\s+))\1{9,}')   # a phrase repeated ten times or more in a row


def collapse_runs(text):
    """Degenerate model output (a phrase repeated hundreds of times) makes the translator loop too. Each such run is
    replaced by a placeholder that the model keeps, and restored verbatim, untranslated, afterwards."""
    runs = []

    def sub(m):
        runs.append(m.group(0)); return '[[RUN%d]]' % len(runs)
    return RUN.sub(sub, text), runs


def translate(key, model, question, text):
    text, runs = collapse_runs(text)
    if runs:
        r = translate(key, model, question, text)
        for i, s in enumerate(runs, 1):
            r['text_zh'] = r['text_zh'].replace('[[RUN%d]]' % i, s)
            r['flags'] = r['flags'] + ([] if s in r['text_zh'] else ['failed'])
        r['collapsed_runs'] = len(runs)
        return r
    lines = text.split('\n')
    kinds = [split_fixed(l) for l in lines]
    heads = [l.startswith(HEAD) for l in lines]
    send = [('' if k == 'fixed' else (v[len(HEAD):] if h else v)) for (k, v), h in zip(kinds, heads)]
    user = json.dumps(dict(question=question or '', lines=send), ensure_ascii=False)
    msgs = [dict(role='system', content=SYSTEM), dict(role='user', content=user)]
    usage, log, cands = {}, [], []
    n_en = len(CONN_EN.findall(units(text)))
    for attempt in range(4):
        content, u = call(key, model, msgs, max_tokens=min(8000, 600 + 3 * len(text)))
        for k2, v2 in (u or {}).items():
            if isinstance(v2, int):
                usage[k2] = usage.get(k2, 0) + v2
        try:
            out = parse(content)
            zl = [str(x) if x is not None else '' for x in out.get('lines', [])]
        except (ValueError, AttributeError) as e:
            log.append('attempt %d: bad json' % attempt); msgs = msgs[:2]; continue
        zl = [(v if k == 'fixed' else ('小节标题：' + z if h else z)) for (k, v), h, z in
              zip(kinds, heads, zl + [''] * max(0, len(lines) - len(zl)))] if len(zl) == len(lines) else zl
        bad = check(lines, zl)
        zq = str(out.get('question') or '')
        if bad:
            log.append('attempt %d: %s' % (attempt, '; '.join(bad[:4])))
            msgs = msgs[:2] + [dict(role='assistant', content=content),
                               dict(role='user', content='上面的输出有问题：%s。请严格按规则重新输出完整 JSON，lines 必须与输入逐条对应，'
                                                         '保留单位标记和行首列表符号。' % '；'.join(bad[:6]))]
            continue
        zh = '\n'.join(zl)
        cands.append((zh, zq))
        extra = added(text, zh)
        if not extra or len(cands) >= 2:
            break
        # One retry that names both sides: the words that may lack an English counterpart, and the English connectives
        # that must stay. (A bare "remove the connectives" made the model strip genuine ones as well.)
        keep = sorted(set(w.lower() for w in CONN_EN.findall(units(text))))
        log.append('attempt %d: added connectives %s' % (attempt, ''.join(extra)))
        msgs = msgs[:2] + [dict(role='assistant', content=content), dict(role='user', content=(
            '⟦A⟧ 和 ⟦B⟧ 的译文里，这些连接词或关系词在原文中可能没有对应：%s。请只删去原文确实没有对应词的那些。%s'
            '其余部分保持不变，重新输出完整 JSON。') % ('、'.join(sorted(set(extra))),
            ('原文这两个单位里本来就有的连接词（%s）必须照实译出，不能删。' % ', '.join(keep)) if keep else ''))]
    if not cands:
        return dict(question_zh='', text_zh='', flags=['failed'], attempts=attempt + 1, log=log, usage=usage)
    # keep the attempt whose connective count inside the units is closest to the English; ties go to the first
    zh, zq = min(cands, key=lambda c: abs(len(CONN_ZH.findall(units(c[0]))) - n_en))
    extra = added(text, zh)
    return dict(question_zh=zq, text_zh=zh, flags=['added_connective:' + ''.join(sorted(set(extra)))] if extra else [],
                attempts=attempt + 1, candidates=len(cands), log=log, usage=usage)


def translate_long(key, model, question, text, chunk=1800):
    """Texts longer than `chunk` characters go in runs of whole lines (one call each), so that no single call has to
    return several thousand tokens; a marked unit never spans lines, so the checks hold per run as for a whole case."""
    lines, runs, cur = text.split('\n'), [], []
    for l in lines:
        if cur and sum(len(x) + 1 for x in cur) + len(l) > chunk:
            runs.append(cur); cur = []
        cur.append(l)
    runs.append(cur)
    parts = [translate(key, model, question if i == 0 else '', '\n'.join(r)) for i, r in enumerate(runs)]
    usage = {}
    for p in parts:
        for k2, v2 in p['usage'].items():
            usage[k2] = usage.get(k2, 0) + v2
    if any('failed' in p['flags'] for p in parts):
        return dict(question_zh='', text_zh='', flags=['failed'], attempts=sum(p['attempts'] for p in parts),
                    log=[x for p in parts for x in p['log']], usage=usage)
    zh = '\n'.join(p['text_zh'] for p in parts)
    extra = added(text, zh)
    return dict(question_zh=parts[0]['question_zh'], text_zh=zh, attempts=sum(p['attempts'] for p in parts),
                flags=['added_connective:' + ''.join(sorted(set(extra)))] if extra else [], chunks=len(runs),
                log=[x for p in parts for x in p['log']], usage=usage)


def report(path):
    d = json.load(open(path, encoding='utf-8'))
    for part in ('main', 'practice'):
        xs = d.get(part, {})
        fl = [k for k, v in xs.items() if v['flags']]
        print('%s: %d translated, %d flagged, %d failed' % (part, len(xs), len(fl), sum('failed' in v['flags'] for v in xs.values())))
        for k in fl[:40]:
            print('  ', k, xs[k]['flags'])
    u = d.get('usage_total', {})
    print('tokens:', u)


def main():
    root = sys.argv[1]
    out = os.path.join(root, 'translations_zh.json')
    if '--report' in sys.argv:
        return report(out)
    key = os.environ.get(KEYVAR) or sys.exit('missing %s: set it in the environment first' % KEYVAR)
    model, workers, limit = arg('--model', 'deepseek-ai/DeepSeek-V3'), arg('--workers', 10), arg('--limit', 0)
    main_cases = json.load(open(os.path.join(root, 'main_annotator1.json'), encoding='utf-8'))['cases']
    prac = json.load(open(os.path.join(root, 'practice.json'), encoding='utf-8'))['cases']
    sha = hashlib.sha256(SYSTEM.encode()).hexdigest()[:12]
    d = json.load(open(out, encoding='utf-8')) if os.path.exists(out) else {}
    if d and (d.get('model') != model or d.get('prompt_sha') != sha):
        sys.exit('%s was made with another model or prompt; move it away to start over' % out)
    d.update(note='Reference translations for annotators; the English text is what is labeled. Machine translation, '
                  'literal, line by line, checked for markers, list prefixes and added connectives (see translate_cases.py).',
             model=model, provider='siliconflow', prompt_sha=sha, system_prompt=SYSTEM)
    d.setdefault('main', {}); d.setdefault('practice', {}); d.setdefault('usage_total', {})
    jobs = [('practice', c['case'], '', c['text']) for c in prac if c['case'] not in d['practice']] + \
           [('main', str(c['case']), c.get('question') or '', c['text']) for c in main_cases if str(c['case']) not in d['main']]
    if limit:
        jobs = jobs[:limit]
    print('%d to translate with %s (%d workers)' % (len(jobs), model, workers), flush=True)
    done = [0]

    def work(job):
        part, case, q, text = job
        try:
            r = (translate_long if len(text) > 2500 else translate)(key, model, q, text)
        except RuntimeError as e:
            r = dict(question_zh='', text_zh='', flags=['failed'], attempts=0, log=[str(e)], usage={})
        r['created'] = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
        with LOCK:
            d[part][case] = r
            for k2, v2 in r['usage'].items():
                d['usage_total'][k2] = d['usage_total'].get(k2, 0) + v2
            tmp = out + '.tmp'
            json.dump(d, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            os.replace(tmp, out)
            done[0] += 1
            if done[0] % 20 == 0 or r['flags']:
                print('%d/%d  %s %s %s' % (done[0], len(jobs), part, case, r['flags'] or ''), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, jobs))
    report(out)


if __name__ == '__main__':
    main()
