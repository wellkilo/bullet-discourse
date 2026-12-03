# Not Just Style: Bullet Points Mark Discourse Structure in LLM Explanations

Code for the paper *Not Just Style: Bullet Points Mark Discourse Structure in LLM Explanations* (arXiv link to be added). The data are on Hugging Face: [wellkilo/bullet-discourse](https://huggingface.co/datasets/wellkilo/bullet-discourse).

**Authors:** He Dong<sup>1,2</sup>, Senmiao Pang<sup>3,2</sup>, Jialei Hu<sup>3,2</sup>, Feiyu Han<sup>4</sup>, Chenhao Wu<sup>4</sup>, Yang Liu<sup>2</sup>, Yingguang Yang<sup>2</sup>, Shang Luo<sup>2</sup>, Kefu Xu<sup>2</sup>, Congjing Ran<sup>5</sup>, Bin Chong<sup>2,†</sup>

<sup>1</sup>Beijing Institute of Technology, <sup>2</sup>Peking University, <sup>3</sup>Nanjing University, <sup>4</sup>University of the Chinese Academy of Sciences, <sup>5</sup>Wuhan University (<sup>†</sup>Corresponding author)

## Contents

| Path | What it does |
| --- | --- |
| `paper/make_numbers.py` | Computes every number, generated figure, and generated table in the paper from the result files, as LaTeX macros (`\num{name}`), and asserts each claim the text makes about a number |
| `scripts/` | Analysis and data-construction scripts (Python 3, standard library only) |

### Study 1: relations at model boundaries

- `freeze_arena_snapshot.py`, `arena_fetch_all.py`, `mini_parquet.py`, `temporal_sources.py`, `model_dates.py`: Arena data (55k, 100k, 140k): fetching, loading, and dating by model release
- `build_model_boundary_sample.py`, `sample_weights.py`: the three-stage boundary sample and its Horvitz–Thompson weights
- `translate_cases.py`: the literal Chinese reading aid, with connectives controlled
- `score_boundary_annotation.py`: agreement, weighted estimates, and the preregistered contrasts P1 and P2
- `relation_structure.py`: coordinate and subordinate shares, and the composition of answer joints by period and by 2026 model
- `answer_link_budget.py`: the boundary-to-answer decomposition and the break-even rate
- `connective_location.py`, `arena_causal_density.py`: causal connectives in list and prose answers
- `gum_relation_vs_connective.py`, `gum_struct.py`: the GUM eRST baseline
- `temporal_profile.py`, `ling_profile.py`: list shares and format measures over time, and the list-versus-prose win model on Arena votes

### 2026 API answers

- `build_api_prompt_sets.py`, `run_api_answers.py`: prompt sets and collection (one user turn, no system prompt)
- `analyze_api_2026.py`, `compare_api_helm.py`, `api_prompt_overhead.py`: format profile, the HELM anchor check, and reported input-token counts

### Study 2: controlled format experiment

- `coverage_prompts.py`: prompts for the prose (P), list (L), fix (F), and rewrite (R) conditions
- `translate_coverage_cards.py`: the reading aid for the annotation cards
- `score_coverage_experiment.py`: the preregistered scorer (Q1–Q7); `test_score_coverage_synthetic.py` is its synthetic check, run before any real label existed
- `score_coverage_provisional.py`: pre-adjudication agreement, and helpers shared with the descriptives
- `coverage_final_descriptives.py`: descriptive companions (joint shares, span transitions, rewrites against natural lists, and Q6)
- `evidence_language.py`: the language (English original or Chinese reading aid) of the annotators' evidence quotes

### Rewrite extension and Study 3: evaluators and link placement

Both were preregistered together before any rewrite, judge verdict, or reward-model score existed (paper, Appendix K).

- `study3_lib.py`: shared helpers: layout parsing, sentence splitting, and locating each written causal link in the prose answer from the annotators' evidence quotes
- `rewrite_segmentation.py`: how format-only rewrites segment prose (Qwen's Study 2 rewrites against their human labels), prompts for the self-rewrites and the GPT-4o rewrites, and the projection of located links onto the rewrites (preregistered trigram projection and the post hoc content-word location)
- `study3_pairs.py`: the five text-identical versions of each prose answer (P, S, G, Gx, M), the pairwise judge prompts, and a manifest with their SHA-256
- `study3_judge.py`: the four LLM judges (pairwise, both presentation orders); `study3_rm.py`: the five reward models
- `study3_run_api.sh`: the API calls as run for the paper, with the provider settings
- `study3_analyze.py`: the preregistered analysis (win rates, cluster bootstrap over questions, decision rule); `study3_selftest.py` checks the pipeline on synthetic evaluator output
- `study3_posthoc.py`: the post hoc analyses (judges against reward models; dangling bullet openers); `study3_spotcheck.py`: the record of the author's spot check of the versions
- `build_hf_release.py`: builds the Hugging Face dataset from the project files, applying the text policy below

## Data

- **Public inputs:** the LMArena human-preference data (Arena 55k, 100k, and 140k) and GUM (written genres; the Reddit subset is excluded).
- **Our data:** the Study 1 boundary labels, the Study 2 checklists and adjudicated structural labels, and the Study 3 and rewrite-extension evaluator outputs, on Hugging Face: [wellkilo/bullet-discourse](https://huggingface.co/datasets/wellkilo/bullet-discourse) (v1.0).
- **Not yet in this repository:** the annotation tools and the result files that `paper/make_numbers.py` reads (`results/` and `coverage_experiment/`). We will add them with the peer-reviewed version of the paper.
- **Not redistributed:** the answer texts of proprietary models (the 2026 API answers, and the Study 2 answers of GPT-5.4, Claude Sonnet 5.5, and Gemini 3.8 Flash), and the Study 3 versions, judge prompts, and rewrites built from them. The dataset includes answer texts only from LMArena 55k and from Qwen models (plus CC BY 4.0 prompts from LMArena 140k). `study3_pairs.py` records the SHA-256 of the versions and judge prompts.

Usage lines in the scripts give paths in our working directory. Its root corresponds to the root of this repository (for example `results/` and `coverage_experiment/`). Raw data folders such as `data_raw/` and the folders of the annotation tools are not included.

## Requirements

Python 3.10 or later, standard library only, except `study3_rm.py`, which needs PyTorch and Hugging Face Transformers. Collecting API answers and judge verdicts needs the provider's key in the environment variable named in `run_api_answers.py`.

## License

MIT (see `LICENSE`).

## Citation

```bibtex
@misc{dong2026bullets,
  title  = {Not Just Style: Bullet Points Mark Discourse Structure in {LLM} Explanations},
  author = {He Dong and Senmiao Pang and Jialei Hu and Feiyu Han and Chenhao Wu and Yang Liu and Yingguang Yang and Shang Luo and Kefu Xu and Congjing Ran and Bin Chong},
  year   = {2026},
  note   = {arXiv preprint; link to be added}
}
```
