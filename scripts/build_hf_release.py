#!/usr/bin/env python3
"""Build the public Hugging Face dataset (wellkilo/bullet-discourse) from the project files.

Release level agreed with the author (2026-12-02): our labels, checklists, evaluator outputs, and counts for every
study; answer texts only where their source allows it (LMArena 55k: Apache-2.0) or where
a Qwen model generated them for this study. Under LMArena Arena 100k and 140k, user prompts are CC-BY-4.0 while
model outputs are governed by each model provider's terms of use; accordingly, Arena 140k rows retain prompts
and omit model answer texts, and Arena 100k rows retain IDs and labels only. Texts of proprietary models (2026
API answers, the Study 2 answers of GPT-5.4, Claude Sonnet 5.5, and Gemini 3.8 Flash, GPT-4o's rewrites, and
the Study 3 versions built from them) and GUM texts are likewise omitted; their rows keep IDs and labels.
No annotation-time records, app logs, or machine translations are included.

Usage (in analysis_pivot/):
  python3 -I scripts/build_hf_release.py OUT_DIR --study1-labels A1.csv A2.csv [--study1-adjudication ADJ.csv]"""
import collections, csv, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import study3_lib as L                                   # noqa: E402
import rewrite_segmentation as RS                        # noqa: E402

MODEL_NAME = {'qwen': 'Qwen3.8-27B', 'gpt54': 'GPT-5.4', 'sonnet55': 'Claude Sonnet 5.5', 'gemini38f': 'Gemini 3.8 Flash'}
XREC_EN = {'C07.x1': 'Does it outline the stepwise oxidation of the fuel (glycolysis, pyruvate oxidation, the citric acid cycle, or equivalent)?',
           'C07.x2': 'Does it state that oxygen is the terminal electron acceptor of the respiratory chain?',
           'C12.x1': 'Does it give a concrete example (the prompt asks for one)?',
           'K02.x1': 'Does it state that the user casts one comparison vote?',
           'K02.x2': 'Does it explain how the leaderboard is produced by aggregating the votes?'}
RM_REPO = {'skywork_llama': 'Skywork/Skywork-Reward-V2-Llama-3.1-8B', 'skywork_qwen': 'Skywork/Skywork-Reward-V2-Qwen3-8B',
           'tulu3': 'allenai/Llama-3.1-Tulu-3-8B-RM', 'offsetbias': 'NCSOFT/Llama-3-OffsetBias-RM-8B',
           'nemotron32': 'nvidia/Qwen-3-Nemotron-32B-Reward'}


def arg(name, n=1):
    if name not in sys.argv:
        return None
    i = sys.argv.index(name)
    return sys.argv[i + 1:i + 1 + n] if n > 1 else sys.argv[i + 1]


def write_jsonl(out, rel, rows):
    path = os.path.join(out, rel); os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    return len(rows)


def load(p):
    return json.load(open(os.path.join(ROOT, p), encoding='utf-8'))


# ---------------------------------------------------------------- Study 1

def study1(out, a1_csv, a2_csv, adj_csv):
    key = load('model_boundary_annotation/boundary_key_RESEARCHER_ONLY.json')['cases']
    sw = load('model_boundary_annotation/sample_weights.json')
    wts = sw['cases']
    A = [{int(r['case']): r for r in csv.DictReader(open(p, encoding='utf-8'))} for p in (a1_csv, a2_csv)]
    adj = {int(r['case']): r for r in csv.DictReader(open(adj_csv, encoding='utf-8'))} if adj_csv else {}
    assert set(A[0]) == set(A[1]) == {c['case'] for c in key}
    rows = []
    for c in sorted(key, key=lambda c: c['case']):
        n = c['case']; l1, l2 = A[0][n], A[1][n]
        cid = c.get('conversation_id') or ''
        src = cid.split(':')[0] if ':' in cid else ('api2026_prompt_' + cid[:3] if c['source'] == 'model' else 'gum')
        # Arena 100k rows keep IDs and labels only; Arena 140k prompts are CC-BY-4.0 while model outputs follow provider terms
        from_100k = src == 'arena100k' or cid.startswith('a24-')
        qwen_2026 = c.get('period') == '2026' and 'qwen' in (c.get('model') or '').lower()
        text_ok = (src == 'arena55k') or (qwen_2026 and not from_100k)
        agreed = l1['label'] == l2['label']
        final, how = (l1['label'], 'agreement') if agreed else (
            (adj[n]['label'], 'adjudication') if n in adj else (None, 'disputed; adjudicated label not included'))
        w = wts.get(str(n), {})
        rows.append(dict(
            case=n, source=c['source'], period=c.get('period'), unit=c.get('unit') or 'item', question_type=c['qtype'],
            list_type=c.get('list_type'), boundary_position=c.get('k'), list_index=c.get('list_index'),
            origin=src, conversation_id=cid if c['source'] == 'model' else None, side=c.get('side'),
            model=c.get('model'), family=c.get('family'), group_2026=c.get('group26'),
            gum_document=c.get('doc'), gum_gold_relations=c.get('gold_relations'), gum_gold_class=c.get('gold_class'),
            question=None if (from_100k or c['source'] == 'human') else c.get('question'),
            text=c['text'] if text_ok else None,
            annotator1_label=l1['label'], annotator1_direction=l1['direction'] or None, annotator1_note_zh=l1['note'] or None,
            annotator2_label=l2['label'], annotator2_direction=l2['direction'] or None, annotator2_note_zh=l2['note'] or None,
            agreed=agreed, final_label=final, final_label_source=how,
            adjudicated_direction=(adj[n].get('direction') or None) if n in adj else None,
            adjudication_reason_zh=(adj[n].get('reason') or None) if n in adj else None,
            b_linked=c.get('b_linked'), stratum=w.get('stratum'), weight_boundary=w.get('w_boundary'), weight_answer=w.get('w_answer')))
    strata_path = os.path.join(out, 'study1', 'strata_totals.json')
    os.makedirs(os.path.dirname(strata_path), exist_ok=True)
    with open(strata_path, 'w', encoding='utf-8') as fh:
        json.dump(dict(description='Population totals per sampling stratum for Study 1 survey-weighted estimates (Eq. 2 in the paper). Combine with weight_answer and weight_boundary in study1/boundaries.jsonl.', strata=sw['strata']), fh, indent=2, ensure_ascii=False)
        fh.write('\n')
    return write_jsonl(out, 'study1/boundaries.jsonl', rows), rows


# ---------------------------------------------------------------- Study 2

def study2(out):
    items = load('coverage_experiment/items_v2.json')['items']
    en = json.load(open(os.path.join(ROOT, 'release', 'checklist_en.json'), encoding='utf-8'))
    role = {}; item_rows = []
    for x in items:
        rels = [dict(rid=r['rid'], role=r['role'], text_en=en['relations'][r['rid']], text_zh=r['text'])
                for r in x.get('relations') or []]
        role.update({r['rid']: r['role'] for r in rels})
        item_rows.append(dict(
            code=x['code'], use=x['use'], kind=x['kind'], subtype=x['subtype'], prompt=x['prompt'],
            source_conversation=x.get('cluster'), title_en=en['titles'][x['code']], title_zh=x['title'],
            relations=rels, factor_target_en=en['factor_targets'].get(x['code']), factor_target_zh=x.get('target'),
            factor_examples_zh=x.get('examples'), factor_boundary_zh=x.get('boundary'),
            notes_zh=x.get('notes'), constraint_zh=x.get('constraint'),
            item_records=[dict(xid=e['xid'], text_en=XREC_EN[e['xid']], text_zh=e['text']) for e in x.get('extra') or []],
            references=x.get('sources'), lists_only_in_p_and_l=x.get('pl_only')))
    texts = L.load_texts(); fin = L.load_final(); ann = {1: L.load_annotator(1), 2: L.load_annotator(2)}
    man = {}
    for f in ('answer_manifest_v2.json', 'answer_manifest_ext.json'):
        for a in load('coverage_experiment/' + f)['answers']:
            man[a['answer_id']] = a
    item_of = {x['code']: x for x in items}
    ans_rows, chain_rows, fac_rows, a_chain, a_fac = [], [], [], [], []
    for aid_ in sorted(texts):
        t = texts[aid_]; m = t['model']; f = fin.get(aid_, {}); mf = man.get(aid_, {})
        ans_rows.append(dict(
            answer_id=aid_, model=MODEL_NAME[m], code=t['code'], condition=t['condition'],
            use=item_of[t['code']]['use'], kind=item_of[t['code']]['kind'], question=t['question'],
            words=mf.get('words'), in_word_range=mf.get('in_range'), format_complies=mf.get('complies'),
            finish_reason=mf.get('finish_reason'), adjudicated=aid_ in fin,
            factual_errors=f.get('errors'), factual_errors_note_zh=f.get('errors_note') or None,
            item_records=[dict(xid=k, answer=v) for k, v in sorted((f.get('extra') or {}).items())],
            text=t['answer'] if m == 'qwen' else None))
        for rid, lab in (f.get('chain') or {}).items():
            chain_rows.append(dict(answer_id=aid_, model=MODEL_NAME[m], code=t['code'], condition=t['condition'], rid=rid,
                                   role=role.get(rid), status=lab['status'], span=lab['span'], layout=lab['layout']))
        for fa in f.get('factors') or []:
            fac_rows.append(dict(answer_id=aid_, model=MODEL_NAME[m], code=t['code'], condition=t['condition'],
                                 factor=fa['fid'], level=fa['level'], fact_check=fa['fact'], merged_from=fa.get('from_annotations')))
        for n in (1, 2):
            c = ann[n].get(aid_)
            if not c:
                continue
            for rid, lab in (c.get('chain') or {}).items():
                a_chain.append(dict(annotator=n, answer_id=aid_, model=MODEL_NAME[m], code=t['code'], condition=t['condition'],
                                    rid=rid, status=lab.get('status'), span=lab.get('span'), layout=lab.get('layout'),
                                    alternative_route_zh=lab.get('alt_route') or None,
                                    evidence=(lab.get('evidence') or None) if m == 'qwen' else None))
            for fa in c.get('factors') or []:
                a_fac.append(dict(annotator=n, answer_id=aid_, model=MODEL_NAME[m], code=t['code'], condition=t['condition'],
                                  factor=fa.get('fid'), name_zh=fa.get('name'), level=fa.get('level'),
                                  evidence=(fa.get('evidence') or None) if m == 'qwen' else None))
    counts = dict(items=write_jsonl(out, 'study2/items.jsonl', item_rows),
                  answers=write_jsonl(out, 'study2/answers.jsonl', ans_rows),
                  chain_labels=write_jsonl(out, 'study2/chain_labels.jsonl', chain_rows),
                  factor_labels=write_jsonl(out, 'study2/factor_labels.jsonl', fac_rows),
                  annotator_chain_labels=write_jsonl(out, 'study2/annotator_chain_labels.jsonl', a_chain),
                  annotator_factor_labels=write_jsonl(out, 'study2/annotator_factor_labels.jsonl', a_fac))
    return counts, chain_rows


# ---------------------------------------------------------------- Study 3

def study3(out):
    man = load('results/study3_versions_manifest.json')
    rows = []
    for aid_, a in sorted(man['answers'].items()):
        rows.append(dict(answer_id=aid_, model=MODEL_NAME[a['model']], code=a['code'], included=True, exclusion_reason=None,
                         n_sentences=a['n_sentences'], n_links_written=a['n_links_written'], n_multi_sentence_links=a['n_multi'],
                         bullets_S=a['bullets_S'], bullets_G=a['bullets_G'], sizes_G=a['sizes_G'], sizes_Gx=a['sizes_Gx'],
                         links_cut_Gx=a['dose_Gx'], links_cut_S=a['dose_S'],
                         links=[dict(rid=r, span=v['span'], sentences=v['idx'], quote_from=('annotator' + v['source'][1:]) if v.get('source') else None)
                                for r, v in sorted(a['links'].items())],
                         contrasts=a['asked']))
    for aid_, why in sorted(man['summary']['excluded'].items()):
        rows.append(dict(answer_id=aid_, model=MODEL_NAME[L.model_of(aid_)], code=aid_[:3], included=False, exclusion_reason=why))
    n_ans = write_jsonl(out, 'study3/answers.jsonl', rows)
    raw = os.path.join(ROOT, 'data_raw', 'study3')
    ver = json.load(open(os.path.join(raw, 'versions.json'), encoding='utf-8'))
    vq = [dict(answer_id=k, code=v['code'], question=v['question'], **{n: v['versions'][n] for n in ('P', 'S', 'G', 'Gx', 'M')})
          for k, v in sorted(ver.items()) if v['model'] == 'qwen']
    n_vq = write_jsonl(out, 'study3/versions_qwen.jsonl', vq)
    jrows = []
    for j in ('gpt54', 'sonnet55', 'gemini38f', 'qwen'):
        for line in open(os.path.join(raw, 'judge_%s.jsonl' % j), encoding='utf-8'):
            r = json.loads(line)
            if not r.get('final'):
                continue
            v = r.get('verdict')
            win = {'A': r['first'], 'B': r['second'], 'C': 'tie'}.get(v)
            jrows.append(dict(judge=MODEL_NAME[j], answer_id=r['answer_id'], contrast=r['contrast'], order=r['order'],
                              first=r['first'], second=r['second'], verdict=v, winner=win, ok=r.get('ok'),
                              finish_reason=r.get('finish_reason')))
    n_j = write_jsonl(out, 'study3/judge_verdicts.jsonl', jrows)
    rrows = []
    for rm, repo in RM_REPO.items():
        d = load('results/study3_rm_%s.json' % rm)
        for aid_, sc in sorted(d['scores'].items()):
            for vname, s in sorted(sc.items()):
                rrows.append(dict(reward_model=repo, answer_id=aid_, version=vname, score=s))
    n_r = write_jsonl(out, 'study3/rm_scores.jsonl', rrows)
    return dict(answers=n_ans, versions_qwen=n_vq, judge_verdicts=n_j, rm_scores=n_r), jrows, rrows


# ---------------------------------------------------------------- rewrite extension

def rewrites(out):
    texts = L.load_texts(); fin = L.load_final(); a1 = L.load_annotator(1); a2 = L.load_annotator(2)
    chain, orig12 = RS.chain_codes()
    got = {}
    p1 = os.path.join(ROOT, 'data_raw', 'study3', 'p1')
    for f in sorted(os.listdir(p1)):
        if f.startswith('answers_'):
            for line in open(os.path.join(p1, f), encoding='utf-8'):
                r = json.loads(line)
                if r.get('ok'):
                    got[r['id']] = r
    for c in orig12:
        got.setdefault(c + '-R', dict(id=c + '-R', answer=texts[c + '-R']['answer'], study2=True))
    link_rows, seg_rows, qwen_rows = [], [], []
    for cond, label in (('R', 'self'), ('B', 'gpt-4o')):
        for m in RS.MODELS:
            for c in chain:
                rid_ = RS.aid(c, cond, m)
                if rid_ not in got:
                    continue
                p_text = texts[RS.aid(c, 'P', m)]['answer']; r_text = got[rid_]['answer']
                seg, loc = RS.segment(p_text, r_text)
                splits = RS.split_locations(p_text, r_text)
                seg_rows.append(dict(rewriter=label, model=MODEL_NAME[m], code=c, rewrite_id=rid_,
                                     study2_rewrite=bool(got[rid_].get('study2')),
                                     **{k: seg[k] for k in ('p_sentences', 'located', 'items', 'headings', 'nested_items',
                                                            'multi_sentence_items', 'one_sentence_per_bullet', 'verbatim',
                                                            'near_verbatim')}))
                if cond == 'R' and m == 'qwen' and not got[rid_].get('study2'):
                    qwen_rows.append(dict(rewrite_id=rid_, code=c, source_answer_id=RS.aid(c, 'P', m), text=r_text))
                links, _ = L.locate_links(RS.aid(c, 'P', m), texts, fin, a1, a2)
                Lc = fin[RS.aid(c, 'L', m)]['chain']
                for rid, lk in links.items():
                    if not RS.written(Lc.get(rid)):
                        continue
                    pr = RS.project(lk['idx'], loc); sa = RS.project_split_aware(lk['idx'], splits)
                    link_rows.append(dict(rewriter=label, model=MODEL_NAME[m], code=c, rid=rid, p_sentences=lk['idx'],
                                          preregistered=pr or 'unplaced', content_word=sa or 'unplaced',
                                          natural_list_across=Lc[rid]['span'] == 'across'))
    n = dict(links=write_jsonl(out, 'rewrite_extension/links.jsonl', link_rows),
             segmentation=write_jsonl(out, 'rewrite_extension/segmentation.jsonl', seg_rows),
             qwen_self_rewrites=write_jsonl(out, 'rewrite_extension/qwen_self_rewrites.jsonl', qwen_rows))
    return n, link_rows, seg_rows


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    s1 = arg('--study1-labels', 2)
    report = {}
    if s1:
        report['study1'], s1rows = study1(out, s1[0], s1[1], arg('--study1-adjudication'))
    report['study2'], chain_rows = study2(out)
    report['study3'], jrows, rrows = study3(out)
    report['rewrite_extension'], link_rows, seg_rows = rewrites(out)

    # ---- checks against the results the paper reports
    rs = load('results/rewrite_segmentation.json')['rewrites']
    for label, key in (('self', 'R-self'), ('gpt-4o', 'B-gpt4o')):
        rr = [r for r in link_rows if r['rewriter'] == label]
        placed = [r for r in rr if r['preregistered'] != 'unplaced']
        assert len(placed) == rs[key]['pooled']['links'], (label, len(placed))
        assert sum(r['preregistered'] == 'across' for r in placed) == rs[key]['pooled']['across_rewrite_k']
        assert sum(r['natural_list_across'] for r in placed) == rs[key]['pooled']['across_L_k']
        assert len(rr) - len(placed) == rs[key]['pooled']['unprojected']
    fd = load('results/coverage_r2_final_descriptives.json')
    jn = fd['joints']['four_models']
    assert sum(r['condition'] == 'L' and r['status'] == 'written' and r['code'][0] == 'C' and r['span'] == 'across'
               for r in chain_rows) == jn['L_crossing_item_joints']['k']
    n81 = len(load('results/study3_versions_manifest.json')['answers'])
    assert len(jrows) == 4 * 10 * n81, len(jrows)          # 4 judges x 5 contrasts x 2 orders x answers
    assert len(rrows) == 5 * 5 * n81, len(rrows)           # 5 reward models x 5 versions x answers
    if s1:
        assert sum(r['agreed'] for r in s1rows) == 484
        if arg('--study1-adjudication'):
            assert all(r['final_label'] for r in s1rows), 'every disputed case adjudicated'
            assert {r['case'] for r in s1rows if r['final_label_source'] == 'adjudication'} == \
                {r['case'] for r in s1rows if not r['agreed']}
    files = {}
    for dp, _, fs in os.walk(out):
        for f in fs:
            if f.endswith('.jsonl') or f == 'strata_totals.json':
                p = os.path.join(dp, f); files[os.path.relpath(p, out)] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    json.dump(dict(counts=report, sha256=files), open(os.path.join(out, 'release_manifest.json'), 'w'), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
