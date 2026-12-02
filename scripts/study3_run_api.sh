#!/usr/bin/env bash
# Study 3 judge runs and the rewrites of the rewrite extension, as run for the paper (preregistration: Appendix K).
# Run in the repository root. Keys come from the environment (SILICONFLOW_API_KEY, OPENROUTER_API_KEY), never printed.
set -euo pipefail
cd "$(dirname "$0")/.."
P1=data_raw/study3/p1
OA='{"provider": {"order": ["openai/flex", "openai"], "allow_fallbacks": false}}'
A='{"provider": {"order": ["anthropic"], "allow_fallbacks": false}}'
G='{"provider": {"order": ["google-ai-studio/flex", "google-ai-studio", "google-vertex/global"], "allow_fallbacks": false}}'
O4='{"provider": {"order": ["openai"], "allow_fallbacks": false}}'
step=${1:-all}
if [[ $step == all || $step == p1 ]]; then
  python3 -I scripts/run_api_answers.py run siliconflow Qwen/Qwen3.8-27B $P1/prompts_R_qwen.jsonl $P1/answers_R_qwen.jsonl \
      --temperature 0 --max-tokens 2000 --extra '{"enable_thinking": false}'
  python3 -I scripts/run_api_answers.py run openrouter openai/gpt-5.4 $P1/prompts_R_gpt54.jsonl $P1/answers_R_gpt54.jsonl --reasoning --extra "$OA"
  python3 -I scripts/run_api_answers.py run openrouter anthropic/claude-sonnet-5.5 $P1/prompts_R_sonnet55.jsonl $P1/answers_R_sonnet55.jsonl --reasoning --extra "$A"
  python3 -I scripts/run_api_answers.py run openrouter google/gemini-3.8-flash $P1/prompts_R_gemini38f.jsonl $P1/answers_R_gemini38f.jsonl --reasoning --extra "$G"
  python3 -I scripts/run_api_answers.py run openrouter openai/gpt-4o-2024-08-06 $P1/prompts_B_gpt4o.jsonl $P1/answers_B_gpt4o.jsonl \
      --temperature none --max-tokens 2000 --extra "$O4"
fi
if [[ $step == all || $step == judges ]]; then
  for j in qwen gemini38f sonnet55 gpt54; do python3 -I scripts/study3_judge.py run $j --workers 6; done
  python3 -I scripts/study3_judge.py status
fi
