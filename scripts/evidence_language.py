#!/usr/bin/env python3
"""Language of the Study 2 annotators' evidence quotes (English original or the Chinese reading-aid translation).

Annotators were instructed to base labels and evidence on the English text; this records what each annotator actually
quoted, so the paper can say so. A quote counts as Chinese if it contains any CJK character.
Writes results/study2_evidence_language.json. Usage: python3 -I scripts/evidence_language.py"""
import collections, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study3_lib as L

CJK = re.compile(r'[一-鿿]')


def main():
    out = {}
    for n in (1, 2):
        c = collections.Counter()
        for card in L.load_annotator(n).values():
            for part in ('chain', 'factors', 'extra'):
                sec = card.get(part)
                for lab in (sec.values() if isinstance(sec, dict) else (sec or [])):
                    ev = lab.get('evidence') if isinstance(lab, dict) else None
                    if ev:
                        c['zh' if CJK.search(ev) else 'en'] += 1
        out['annotator%d' % n] = dict(quotes=c['en'] + c['zh'], english=c['en'], chinese=c['zh'],
                                     share_chinese=round(100 * c['zh'] / max(c['en'] + c['zh'], 1), 1))
    json.dump(out, open(os.path.join(L.ROOT, 'results', 'study2_evidence_language.json'), 'w'), indent=1)
    print(out)


if __name__ == '__main__':
    main()
