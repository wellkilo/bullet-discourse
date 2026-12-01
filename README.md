# Not Just Style: Bullet Points Mark Discourse Structure in LLM Explanations

Code for the paper *Not Just Style: Bullet Points Mark Discourse Structure in LLM Explanations* (arXiv link to be added).

Correspondence: He Dong at donghe@bit.edu.cn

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

## Data

- **Public inputs:** the LMArena human-preference data (Arena 55k, 100k, and 140k) and GUM (written genres; the Reddit subset is excluded).
- **Not yet in this repository:** our Study 1 boundary labels, the Study 2 checklists and adjudicated structural labels, the annotation tools, and the result files that `paper/make_numbers.py` reads (`results/` and `coverage_experiment/`). We will add them upon publication.
- **Not redistributed:** the answer texts of the proprietary 2026 models and of Study 2.

Usage lines in the scripts give paths in our working directory. Its root corresponds to the root of this repository (for example `results/` and `coverage_experiment/`). Raw data folders such as `data_raw/` and the folders of the annotation tools are not included.

## Requirements

Python 3.10 or later, standard library only. Collecting API answers needs the provider's key in the environment variable named in `run_api_answers.py`.

## License

MIT (see `LICENSE`).
