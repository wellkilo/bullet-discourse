#!/usr/bin/env python3
"""Shared parsers for GUM: TEI token/structure layer and eRST (.rs4) trees."""
import re, os, glob
import xml.etree.ElementTree as ET

TAG = re.compile(r'^<(/?)([a-zA-Z0-9_]+)([^>]*?)(/?)>\s*$')

def read_tei(path):
    """return list of token dicts (0-based index): sentence, para, head, list stack, item stack"""
    toks = []
    stack = []
    sid = pid = hid = iid = lid = 0
    cur = {'s': None, 'p': None, 'head': None}
    items = []   # stack of (item id, list id, list type)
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
                    elif name == 'list':
                        lid += 1
                        t = re.search(r'type="([a-z]+)"', attrs)
                        stack.append(('list', lid, t.group(1) if t else 'unordered'))
                    elif name == 'item':
                        iid += 1
                        l = [x for x in stack if x[0] == 'list']
                        items.append((iid, l[-1][1] if l else 0, l[-1][2] if l else 'unordered'))
                else:
                    if name == 's':
                        cur['s'] = None
                    elif name == 'p':
                        cur['p'] = None
                    elif name == 'head':
                        cur['head'] = None
                    elif name == 'list':
                        if stack and stack[-1][0] == 'list':
                            stack.pop()
                    elif name == 'item':
                        if items:
                            items.pop()
                continue
            toks.append(dict(word=line.split('\t')[0], s=cur['s'], p=cur['p'], head=cur['head'],
                             items=tuple(items), depth=len([x for x in stack if x[0] == 'list'])))
    return toks

def junction(toks, i):
    """boundary between token i and i+1 (0-based)"""
    a, b = toks[i], toks[i+1]
    if a['head'] is not None or b['head'] is not None:
        if a['head'] != b['head']:
            return 'heading'
    ia, ib = a['items'], b['items']
    if ia != ib:
        # same list, different items at the innermost shared list?
        la = {x[1] for x in ia}; lb = {x[1] for x in ib}
        shared = la & lb
        if ia and ib and shared:
            # item break inside a shared list (possibly nested)
            typ = [x[2] for x in ia if x[1] in shared][-1]
            return 'item-ordered' if typ == 'ordered' else 'item-bullet'
        return 'list-edge'
    if a['s'] == b['s'] and a['s'] is not None:
        return 'clause'
    if a['p'] == b['p']:
        return 'sentence'
    return 'paragraph'

ORDER = ['clause', 'sentence', 'paragraph', 'list-edge', 'item-bullet', 'item-ordered', 'heading']

def read_rs4(path):
    tree = ET.parse(path).getroot()
    types = {r.get('name'): r.get('type') for r in tree.find('header').find('relations')}
    body = tree.find('body')
    nodes = {}
    pos = 0
    order = []
    for e in body:
        if e.tag == 'segment':
            w = (e.text or '').split()
            nodes[e.get('id')] = dict(id=e.get('id'), kind='seg', parent=e.get('parent'), rel=e.get('relname') or '',
                                      start=pos, end=pos+len(w)-1, text=' '.join(w))
            pos += len(w)
            order.append(e.get('id'))
        elif e.tag == 'group':
            nodes[e.get('id')] = dict(id=e.get('id'), kind=e.get('type'), parent=e.get('parent'), rel=e.get('relname') or '')
    kids = {}
    for n in nodes.values():
        if n['parent'] and n['parent'] in nodes:
            kids.setdefault(n['parent'], []).append(n['id'])
    def cover(i, seen=()):
        n = nodes[i]
        if 'cov' in n:
            return n['cov']
        if i in seen:
            return None
        lo, hi = n.get('start'), n.get('end')
        for k in kids.get(i, []):
            c = cover(k, seen + (i,))
            if c:
                lo = c[0] if lo is None else min(lo, c[0])
                hi = c[1] if hi is None else max(hi, c[1])
        n['cov'] = (lo, hi) if lo is not None else None
        return n['cov']
    for i in nodes:
        cover(i)
    sig = {}
    sb = body.find('signals')
    if sb is not None:
        for s in sb:
            sig.setdefault(s.get('source'), []).append((s.get('type'), s.get('subtype'), s.get('tokens') or ''))
    sec = []
    sc = body.find('secedges')
    if sc is not None:
        for s in sc:
            sec.append((s.get('source'), s.get('target'), s.get('relname')))
    return nodes, kids, sig, types, sec, pos

def strip_rel(r):
    return re.sub(r'_(r|m)$', '', r)

def relations(nodes, kids, sig, types):
    """yield relation instances: rel, type, left span, right span, junction token index, signals"""
    out = []
    for i, n in nodes.items():
        r = n['rel']
        if not r or r == 'span' or not n['parent'] or n['parent'] not in nodes:
            continue
        base = strip_rel(r)
        p = nodes[n['parent']]
        if types.get(r, types.get(base)) == 'multinuc' or r.endswith('_m'):
            continue
        # satellite: nucleus coverage is the parent's coverage excluding this satellite's own subtree
        if n.get('cov') is None:
            continue
        # own text of nucleus side: nearest edge
        pk = [k for k in kids.get(n['parent'], []) if k != i]
        lo, hi = n['cov']
        pc = p.get('cov')
        if pc is None:
            continue
        if p['kind'] == 'seg':
            ns, ne = p['start'], p['end']
        else:
            sp = [nodes[k]['cov'] for k in pk if nodes[k].get('cov') and nodes[k]['rel'] in ('span',) or nodes[k].get('kind') is None]
            ns, ne = p.get('start'), p.get('end')
            cand = [nodes[k]['cov'] for k in pk if nodes[k].get('cov')]
            if cand:
                ns = min(c[0] for c in cand); ne = max(c[1] for c in cand)
            if ns is None:
                continue
        if hi < ns:
            j = hi
        elif lo > ne:
            j = lo - 1
        elif ns < lo:
            j = lo - 1
        else:
            j = hi
        out.append(dict(rel=base, kind='sat', sat=i, cov=n['cov'], nuc=(ns, ne), j=j, sig=sig.get(i, []),
                        sat_first=lo < ns))
    # multinuclear: consecutive children
    for i, n in nodes.items():
        if n['kind'] != 'multinuc':
            continue
        ch = [k for k in kids.get(i, []) if strip_rel(nodes[k]['rel']) != 'span'
              and (types.get(nodes[k]['rel'], '') == 'multinuc' or nodes[k]['rel'].endswith('_m'))]
        ch = [k for k in ch if nodes[k].get('cov')]
        ch.sort(key=lambda k: nodes[k]['cov'][0])
        for a, b in zip(ch, ch[1:]):
            rel = strip_rel(nodes[b]['rel'])
            out.append(dict(rel=rel, kind='multi', sat=b, cov=nodes[b]['cov'], nuc=nodes[a]['cov'],
                            j=nodes[a]['cov'][1], sig=sig.get(b, []) + sig.get(a, []) if False else sig.get(b, []),
                            sig_a=sig.get(a, []), sat_first=False, n_kids=len(ch)))
    return out
