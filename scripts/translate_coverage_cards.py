#!/usr/bin/env python3
"""Chinese reference translations for the round-2 annotation cards (coverage_app/data/cards.json). Annotators label the
English; the translation is an aid shown under it.

Reuses translate_cases.py (the round-1 translator: literal, line by line, list prefixes kept, checked and retried).
The only change is the scope of the added-connective check. In round 1 it looked inside the two marked units; here the
whole answer is the unit of annotation, so a connective that the Chinese adds anywhere could turn an unstated relation
into a stated one. The check therefore runs on the whole text: an answer whose Chinese has more relation connectives than
the English is retranslated once, and if it still has more it keeps the flag 'added_connective' for review by hand.

Output, both in coverage_app/data/ (out of git):
  translations_zh.json      {CARD: {"answer_zh": ..., "question_zh": ...}}, read by app.py, shipped with the cards
  translations_zh_log.json  model, prompt hash, flags, attempts and token use per card (researcher side)
Runs resume: cards already in the log are skipped. With --fix, flagged cards get a second pass instead: each line whose
Chinese has more relation connectives than its English line is retranslated alone (up to two tries), with the English
connectives of that line named; a new line is kept only if it passes the structure check and adds none. Key from the environment.
Usage (in analysis_pivot/): python3 -I scripts/translate_coverage_cards.py coverage_app/data [--model deepseek-ai/DeepSeek-V3]
                            [--workers 8] [--limit N] [--fix]"""
import datetime, hashlib, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import translate_cases as T

T.units = lambda text: text            # the whole answer is the unit: check added connectives everywhere
_check = T.check


def _check_no_marks(src, zh):
    """Round-2 answers carry no unit markers, but the shared prompt mentions them and the model sometimes wraps names
    such as 'Process A' in ⟦ ⟧. When the source has none, the brackets are dropped from the Chinese (in place) before the
    structure check."""
    if not any(m in s for s in src for m in T.MARKS):
        for i, z in enumerate(zh):
            if isinstance(z, str):
                zh[i] = z.replace('⟦', '').replace('⟧', '')
    return _check(src, zh)


T.check = _check_no_marks
LOCK = threading.Lock()


def fix_card(key, model, en, zh):
    el, zl, fixed = en.split('\n'), zh.split('\n'), 0
    usage = {}
    for i, (a, b) in enumerate(zip(el, zl)):
        ne, extra = len(T.CONN_EN.findall(a)), T.CONN_ZH.findall(b)
        if len(extra) <= ne:
            continue
        keep = sorted(set(w.lower() for w in T.CONN_EN.findall(a)))
        note = (('这一行原文里的连接词只有：%s。照实译出它们，不要再加别的连接词或关系词。' % ', '.join(keep)) if keep else
                '这一行原文没有连接词或关系词，译文也不要出现 因为、由于、因此、所以、从而、如果、虽然、尽管、但是、导致 等词，读起来生硬也可以。')
        msgs = [dict(role='system', content=T.SYSTEM), dict(role='user', content=json.dumps(dict(question='', lines=[a]), ensure_ascii=False)
                + '\n\n' + note + '上一次的译文是：' + b + '，其中多出了：' + '、'.join(extra) + '。')]
        for _ in range(2):
            content, u = T.call(key, model, msgs, max_tokens=min(4000, 400 + 3 * len(a)))
            for k, v in (u or {}).items():
                if isinstance(v, int):
                    usage[k] = usage.get(k, 0) + v
            try:
                z = str(T.parse(content)['lines'][0])
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            if not T.check([a], [z]) and len(T.CONN_ZH.findall(z)) <= ne:
                zl[i] = z; fixed += 1
                break
    return '\n'.join(zl), fixed, usage


def main():
    root = sys.argv[1]
    out, logp = os.path.join(root, 'translations_zh.json'), os.path.join(root, 'translations_zh_log.json')
    key = os.environ.get(T.KEYVAR) or sys.exit('missing %s: set it in the environment first' % T.KEYVAR)
    model, workers, limit = T.arg('--model', 'deepseek-ai/DeepSeek-V3'), T.arg('--workers', 8), T.arg('--limit', 0)
    cards = json.load(open(os.path.join(root, 'cards.json'), encoding='utf-8'))['cards']
    sha = hashlib.sha256(T.SYSTEM.encode()).hexdigest()[:12]
    log = json.load(open(logp, encoding='utf-8')) if os.path.exists(logp) else {}
    if log and (log.get('model') != model or log.get('prompt_sha') != sha):
        sys.exit('%s was made with another model or prompt; move it away to start over' % logp)
    log.update(note='Reference translations for the round-2 cards; annotators label the English. Literal, line by line, '
                    'checked for list prefixes and for connectives added anywhere in the answer (translate_coverage_cards.py).',
               model=model, provider='siliconflow', prompt_sha=sha)
    log.setdefault('cards', {}); log.setdefault('usage_total', {})
    zh = json.load(open(out, encoding='utf-8')) if os.path.exists(out) else {}
    if '--fix' in sys.argv:
        for c in cards:
            rec = log['cards'].get(c['card'])
            if not rec or not any(f.startswith('added_connective') for f in rec['flags']):
                continue
            new, n, u = fix_card(key, model, c['answer'], zh[c['card']]['answer_zh'])
            zh[c['card']]['answer_zh'] = new
            left = T.added(c['answer'], new)
            rec['flags'] = ['added_connective:' + ''.join(sorted(set(left)))] if left else []
            rec['fix_pass'] = dict(lines_fixed=n, usage=u)
            for k, v in u.items():
                log['usage_total'][k] = log['usage_total'].get(k, 0) + v
            print(c['card'], 'lines fixed', n, 'still flagged' if left else 'clean', flush=True)
        for p, obj in ((out, zh), (logp, log)):
            json.dump(obj, open(p + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            os.replace(p + '.tmp', p)
        print('flagged after the fix pass:', {k: v['flags'] for k, v in log['cards'].items() if v['flags']})
        return
    jobs = [c for c in cards if c['card'] not in log['cards']]
    if limit:
        jobs = jobs[:limit]
    print('%d cards to translate with %s (%d workers)' % (len(jobs), model, workers), flush=True)
    done = [0]

    def work(c):
        try:
            r = (T.translate_long if len(c['answer']) > 2500 else T.translate)(key, model, c['question'], c['answer'])
        except RuntimeError as e:
            r = dict(question_zh='', text_zh='', flags=['failed'], attempts=0, log=[str(e)], usage={})
        with LOCK:
            log['cards'][c['card']] = dict(flags=r['flags'], attempts=r.get('attempts'), log=r.get('log', []), usage=r['usage'],
                                           created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
            for k, v in r['usage'].items():
                log['usage_total'][k] = log['usage_total'].get(k, 0) + v
            if 'failed' not in r['flags']:
                zh[c['card']] = dict(answer_zh=r['text_zh'], question_zh=r['question_zh'])
            for p, obj in ((out, zh), (logp, log)):
                json.dump(obj, open(p + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
                os.replace(p + '.tmp', p)
            done[0] += 1
            if done[0] % 20 == 0 or r['flags']:
                print('%d/%d  %s %s' % (done[0], len(jobs), c['card'], r['flags'] or ''), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, jobs))
    fl = {k: v['flags'] for k, v in log['cards'].items() if v['flags']}
    print('translated %d of %d cards; flagged %d: %s' % (len(zh), len(cards), len(fl), fl))
    print('tokens:', log['usage_total'])


if __name__ == '__main__':
    main()
