#!/usr/bin/env python3
"""Verify checksums and reproduce headline point estimates directly from the Hugging Face release.

Standard library only (Python 3.10+).

Usage:
    hf download wellkilo/bullet-discourse --repo-type dataset --local-dir ./hf_data
    python3 scripts/reproduce_from_hf.py --data-dir ./hf_data
"""
import argparse
import collections
import hashlib
import json
import os
import statistics


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_checksums(data_dir):
    manifest_path = os.path.join(data_dir, "release_manifest.json")
    manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
    ok = 0
    for rel, expected in sorted(manifest["sha256"].items()):
        full = os.path.join(data_dir, rel)
        h = hashlib.sha256(open(full, "rb").read()).hexdigest()
        if h != expected:
            raise AssertionError(f"SHA-256 mismatch on {rel}: {h} != {expected}")
        ok += 1
    print(f"[OK] SHA-256 verified for all {ok} data files.")


def reproduce_study1(data_dir):
    rows = load_jsonl(os.path.join(data_dir, "study1", "boundaries.jsonl"))
    strata = json.load(open(os.path.join(data_dir, "study1", "strata_totals.json"), "r", encoding="utf-8"))["strata"]

    def hajek(subset_rows, pred, weight_key="weight_answer", total_key="answers"):
        by_period = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in subset_rows:
            by_period[r["period"]][r["stratum"]].append(r)
        period_vals = []
        for per in sorted(by_period):
            num_p = 0.0
            den_p = 0.0
            for st, srows in by_period[per].items():
                n_st = strata[st][total_key]
                w_sum = sum(r[weight_key] for r in srows)
                if w_sum == 0:
                    continue
                rate = sum(r[weight_key] for r in srows if pred(r)) / w_sum
                num_p += n_st * rate
                den_p += n_st
            period_vals.append(num_p / den_p)
        return 100.0 * sum(period_vals) / len(period_vals)

    list_rows = [r for r in rows if r["source"] == "model" and r["unit"] == "item"]
    prose_rows = [r for r in rows if r["source"] == "model" and r["unit"] == "sentence"]
    unmarked_prose = [r for r in prose_rows if r["b_linked"] is False]
    gum_rows = [r for r in rows if r["source"] == "human"]

    list_i = hajek(list_rows, lambda r: r["final_label"] == "I")
    prose_i = hajek(prose_rows, lambda r: r["final_label"] == "I")
    unmarked_i = hajek(unmarked_prose, lambda r: r["final_label"] == "I")
    list_coord = hajek(list_rows, lambda r: r["final_label"] in {"P", "S", "X"})
    prose_sub = hajek(prose_rows, lambda r: r["final_label"] in {"E", "I"})
    gum_i = 100.0 * sum(1 for r in gum_rows if r["final_label"] == "I") / len(gum_rows)

    print("\n=== Study 1: Boundary Annotation (Table 2 & Figure 2) ===")
    print(f"  Total labeled boundaries          : {len(rows)}")
    print(f"  Model list items, I (pooled)      : {list_i:.1f}%  (paper: 1.5%)")
    print(f"  Model prose sentences, I (pooled) : {prose_i:.1f}%  (paper: 25.5%)")
    print(f"  Model prose unmarked, I           : {unmarked_i:.1f}%  (paper: 22.9%)")
    print(f"  Human GUM anchors, I (n={len(gum_rows)})       : {gum_i:.1f}%  (paper: 0.0%)")
    print(f"  P2 contrast (list - prose)        : {list_i - prose_i:+.1f} pp (paper: -24.0 pp)")
    print(f"  Model list items, coordinate      : {list_coord:.1f}%  (paper: 93.1%)")
    print(f"  Model prose sentences, subordinate: {prose_sub:.1f}%  (paper: 78.3%)")


def reproduce_study2(data_dir):
    labels = load_jsonl(os.path.join(data_dir, "study2", "chain_labels.jsonl"))
    rw_links = load_jsonl(os.path.join(data_dir, "rewrite_extension", "links.jsonl"))

    formal_codes = {f"C{i:02d}" for i in range(1, 25)}
    cov = collections.defaultdict(list)
    for r in labels:
        if r["code"] in formal_codes and r["condition"] in {"P", "L"}:
            cov[(r["model"], r["code"], r["condition"])].append(1 if r["status"] == "written" else 0)

    models = sorted({k[0] for k in cov})
    item_means = []
    per_model = collections.defaultdict(list)
    for code in sorted(formal_codes):
        deltas = []
        for m in models:
            p_vals = cov[(m, code, "P")]
            l_vals = cov[(m, code, "L")]
            d = 100.0 * (sum(l_vals) / len(l_vals) - sum(p_vals) / len(p_vals))
            deltas.append(d)
            per_model[m].append(d)
        item_means.append(sum(deltas) / len(deltas))

    q7 = sum(item_means) / len(item_means)

    p_written = [r for r in labels if r["code"] in formal_codes and r["condition"] == "P" and r["status"] == "written"]
    l_written = [r for r in labels if r["code"] in formal_codes and r["condition"] == "L" and r["status"] == "written"]
    psi_p = 100.0 * sum(1 for r in p_written if r["span"] in {"block", "across"}) / len(p_written)
    psi_l = 100.0 * sum(1 for r in l_written if r["span"] == "across") / len(l_written)
    iota_l = 100.0 * sum(1 for r in l_written if r["span"] in {"sentence", "block"} and r["layout"] == ["list_item"]) / len(l_written)

    print("\n=== Study 2 & Rewrite Extension (Table 5, Figure 4, Table 15) ===")
    print(f"  Pooled 4-model Delta_Q7 (L - P)   : {q7:+.2f} pp (paper: +0.57 pp)")
    for m in models:
        print(f"    {m:18s}              : {statistics.mean(per_model[m]):+.2f} pp")
    print(f"  P stated links cross sentences    : {psi_p:.1f}%  (paper: 55.4%)")
    print(f"  L stated links cross blocks       : {psi_l:.1f}%  (paper: 22.4%)")
    print(f"  L stated links inside 1 item      : {iota_l:.1f}%  (paper: 75.6%, {sum(1 for r in l_written if r['span'] in {'sentence', 'block'} and r['layout'] == ['list_item'])}/{len(l_written)})")

    # Both preregistered and post-hoc content_word denominators count only {"inside", "across"}
    # ("split" and "unplaced" rows are excluded from the denominator, matching rewrite_segmentation.py).
    for rewriter, label in [("self", "Self-rewrites"), ("gpt-4o", "GPT-4o rewrites")]:
        sub_all = [r for r in rw_links if r["rewriter"] == rewriter]
        pre = [r for r in sub_all if r["preregistered"] in {"inside", "across"}]
        cw = [r for r in sub_all if r["content_word"] in {"inside", "across"}]
        cw_split = sum(1 for r in sub_all if r["content_word"] == "split")
        pre_rw = 100.0 * sum(1 for r in pre if r["preregistered"] == "across") / len(pre)
        pre_l = 100.0 * sum(1 for r in pre if r["natural_list_across"]) / len(pre)
        cw_rw = 100.0 * sum(1 for r in cw if r["content_word"] == "across") / len(cw)
        cw_l = 100.0 * sum(1 for r in cw if r["natural_list_across"]) / len(cw)
        print(f"  {label:16s} (prereg)         : {len(pre)}/{len(sub_all)} -> {pre_rw:.1f}% across vs. {pre_l:.1f}% in L")
        print(f"  {label:16s} (content-word)   : {len(cw)}/{len(sub_all)} (split={cw_split}) -> {cw_rw:.1f}% across vs. {cw_l:.1f}% in L")


def reproduce_study3(data_dir):
    answers = load_jsonl(os.path.join(data_dir, "study3", "answers.jsonl"))
    verdicts = load_jsonl(os.path.join(data_dir, "study3", "judge_verdicts.jsonl"))
    rm_rows = load_jsonl(os.path.join(data_dir, "study3", "rm_scores.jsonl"))

    included = {r["answer_id"] for r in answers if r["included"]}

    def judge_win(contrast, first_ver):
        sub = [r for r in verdicts if r["contrast"] == contrast and r["answer_id"] in included]
        pts = [1.0 if r["winner"] == first_ver else (0.5 if r["winner"] == "tie" else 0.0) for r in sub]
        ties = sum(1 for r in sub if r["winner"] == "tie")
        return 100.0 * sum(pts) / len(pts), 100.0 * ties / len(sub)

    j_ggx, _ = judge_win("GvGx", "G")
    j_gm, j_gm_ties = judge_win("GvM", "G")
    j_sg, _ = judge_win("SvG", "S")

    rm_map = {(r["reward_model"], r["answer_id"], r["version"]): r["score"] for r in rm_rows if r["answer_id"] in included}
    rms = sorted({k[0] for k in rm_map})

    def rm_win(v1, v2):
        pts = []
        for rm in rms:
            for aid in sorted(included):
                s1, s2 = rm_map[(rm, aid, v1)], rm_map[(rm, aid, v2)]
                pts.append(1.0 if s1 > s2 else (0.5 if s1 == s2 else 0.0))
        return 100.0 * sum(pts) / len(pts)

    r_ggx = rm_win("G", "Gx")
    r_gm = rm_win("G", "M")

    print("\n=== Study 3: Evaluators on Text-Identical Variants (Figure 5) ===")
    print(f"  Included answers                  : {len(included)} (paper: 81)")
    print(f"  LLM judges W(G > Gx)              : {j_ggx:.1f}%  (paper: 59.1%)")
    print(f"  LLM judges W(G > M) placebo       : {j_gm:.1f}%  ({j_gm_ties:.1f}% ties; paper: 50.0%, 100% ties)")
    print(f"  LLM judges W(S > G)               : {j_sg:.1f}%  (paper: 56.2%)")
    print(f"  Open RMs   W(G > Gx)              : {r_ggx:.1f}%  (paper: 53.1%)")
    print(f"  Open RMs   W(G > M) placebo       : {r_gm:.1f}%  (paper: 41.7%)")


def main():
    parser = argparse.ArgumentParser(description="Verify checksums and reproduce headline results from the Hugging Face release.")
    parser.add_argument("positional_data_dir", nargs="?", help="Path to local copy of wellkilo/bullet-discourse")
    parser.add_argument("--data-dir", dest="data_dir", help="Path to local copy of wellkilo/bullet-discourse")
    args = parser.parse_args()
    data_dir = args.data_dir or args.positional_data_dir
    if not data_dir:
        parser.error("Provide the path to the downloaded Hugging Face dataset via --data-dir PATH or positional PATH.")
    verify_checksums(data_dir)
    reproduce_study1(data_dir)
    reproduce_study2(data_dir)
    reproduce_study3(data_dir)


if __name__ == "__main__":
    main()
