#!/usr/bin/env python3
"""Release month of model versions, for sources without timestamps (Arena 55k, AlpacaEval, arena-hard, Arena expert).
A month comes from the version string when it carries a full date (20240620, 2024-05-13, 09-2025), otherwise from the
table below, which records the public release (or first API availability) of that version as reported by its developer;
months are approximate to about one month. Unknown models return None and are left out of date-based analyses.
Usage as a library: release_month(name) -> 'YYYY-MM' or None; family(name) -> developer."""
import re

TABLE = {
    # OpenAI
    'text_davinci_001': '2022-01', 'text-davinci-001': '2022-01', 'text_davinci_003': '2022-11', 'text-davinci-003': '2022-11',
    'gpt-3.5-turbo-0301': '2023-03', 'gpt-3.5-turbo-0314': '2023-03', 'gpt-3.5-turbo-0613': '2023-06',
    'gpt-3.5-turbo-1106': '2023-11', 'gpt-3.5-turbo-0125': '2024-01', 'gpt35_turbo_instruct': '2023-09',
    'gpt4_0314': '2023-03', 'gpt-4-0314': '2023-03', 'gpt4': '2023-03', 'gpt4_0613': '2023-06', 'gpt-4-0613': '2023-06',
    'gpt4_1106_preview': '2023-11', 'gpt-4-1106-preview': '2023-11', 'gpt-4-0125-preview': '2024-01',
    'chatgpt-4o-latest': '2024-08', 'gpt-4.5-preview': '2025-02', 'gpt-4.1': '2025-04', 'gpt-4.1-mini': '2025-04',
    'gpt-4.1-nano': '2025-04', 'o1-preview': '2024-09', 'o1-mini': '2024-09', 'o3-mini': '2025-01',
    'o3-mini-2025-01-31-high': '2025-01', 'gpt-5-chat': '2025-08', 'gpt-5-high': '2025-08',
    'gpt-5-high-new-system-prompt': '2025-08', 'gpt-5-mini-high': '2025-08', 'gpt-5-nano-high': '2025-08', 'gpt-5-old': '2025-08',
    'gpt-oss-120b': '2025-08', 'gpt-oss-20b': '2025-08', 'gpt-3.5-turbo': '2023-03', 'gpt-4': '2023-03',
    # Anthropic
    'claude': '2023-03', 'claude-1': '2023-03', 'claude-instant-1': '2023-03', 'claude-instant-1.2': '2023-08',
    'claude-2': '2023-07', 'claude-2.0': '2023-07', 'claude-2.1': '2023-11', 'claude-3-opus-20240229': '2024-03',
    'claude-3-sonnet-20240229': '2024-03', 'claude-3-haiku-20240307': '2024-03',
    # Google
    'gemini-pro': '2023-12', 'gemini-pro-dev-api': '2023-12', 'gemini-1.5-pro-api-0409-preview': '2024-04',
    'gemini-1.5-pro-api-0514': '2024-05', 'gemini-1.5-flash-api-0514': '2024-05', 'gemini-1.5-pro-exp-0801': '2024-08',
    'gemini-2.0-flash-001': '2025-02', 'gemini-2.0-flash-thinking-exp-01-21': '2025-01', 'gemini-2.5': '2025-03',
    'gemini-2.5-flash': '2025-04', 'gemma-2b-it': '2024-02', 'gemma-7b-it': '2024-02', 'gemma-1.1-2b-it': '2024-04',
    'gemma-1.1-7b-it': '2024-04', 'gemma-2-27b-it': '2024-06', 'gemma-2-9b-it': '2024-06', 'gemma-2-2b-it': '2024-07',
    'gemma-3-27b-it': '2025-03', 'gemma-3n-e4b-it': '2025-05',
    # Meta
    'llama-2-70b-chat': '2023-07', 'llama-2-13b-chat': '2023-07', 'llama-2-7b-chat': '2023-07', 'llama-2-70b-chat-hf': '2023-07',
    'llama-3-70b-instruct': '2024-04', 'llama-3-8b-instruct': '2024-04', 'Meta-Llama-3-70B-Instruct': '2024-04',
    'llama-3.1-405b-instruct': '2024-07', 'llama-3.1-70b-instruct': '2024-07', 'llama-3.1-8b-instruct': '2024-07',
    'Meta-Llama-3.1-405B-Instruct-Turbo': '2024-07', 'llama-3.3-70b-instruct': '2024-12',
    'llama-4-maverick-03-26-experimental': '2025-04', 'llama-4-maverick-17b-128e-instruct': '2025-04',
    'llama-4-scout-17b-16e-instruct': '2025-04', 'llama4-maverick-instruct-basic': '2025-04',
    'llama-3.1-nemotron-70b-instruct-hf': '2024-10', 'nvidia-llama-3.3-nemotron-super-49b-v1.5': '2025-07',
    # Mistral
    'mistral-7b-instruct': '2023-09', 'mistral-7b-instruct-v0.2': '2023-12', 'mixtral-8x7b-instruct-v0.1': '2023-12',
    'Mixtral-8x7B-Instruct-v0.1': '2023-12', 'mixtral-8x22b-instruct-v0.1': '2024-04', 'mistral-medium': '2023-12',
    'mistral-large-2402': '2024-02', 'mistral-large-2407': '2024-07', 'mistral-small-3.1-24b-instruct-2503': '2025-03',
    'mistral-medium-2505': '2025-05', 'mistral-medium-2508': '2025-08', 'mistral-small-2506': '2025-06',
    'magistral-medium-2506': '2025-06',
    # Qwen
    'qwen-14b-chat': '2023-09', 'Qwen-14B-Chat': '2023-09', 'qwen1.5-72b-chat': '2024-02', 'Qwen1.5-72B-Chat': '2024-02',
    'qwen1.5-14b-chat': '2024-02', 'qwen1.5-7b-chat': '2024-02', 'qwen1.5-4b-chat': '2024-02', 'qwen1.5-32b-chat': '2024-04',
    'qwen1.5-110b-chat': '2024-04', 'qwen2-72b-instruct': '2024-06', 'Qwen2-72B-Instruct': '2024-06',
    'Qwen2.5-72B-Instruct': '2024-09', 'qwen-max-2025-01-25': '2025-01', 'qwq-32b': '2025-03', 'Qwen3-235B-A22B': '2025-04',
    'qwen3-235b-a22b': '2025-04', 'qwen3-235b-a22b-no-thinking': '2025-04', 'Qwen3-30B-A3B': '2025-04', 'qwen3-30b-a3b': '2025-04',
    'Qwen3-32B': '2025-04', 'Qwen3-4B': '2025-04', 'qwen3-235b-a22b-instruct-2507': '2025-07',
    'qwen3-235b-a22b-thinking-2507': '2025-07', 'qwen3-30b-a3b-instruct-2507': '2025-07',
    'qwen3-coder-480b-a35b-instruct': '2025-07', 'qwen3-max-preview': '2025-09', 'qwen3-next-80b-a3b-instruct': '2025-09',
    'qwen3-next-80b-a3b-thinking': '2025-09', 'qwen3-vl-235b-a22b-instruct': '2025-09', 'qwen3-vl-235b-a22b-thinking': '2025-09',
    # DeepSeek
    'deepseek-llm-67b-chat': '2023-11', 'deepseek-coder-v2': '2024-06', 'deepseek-v2.5': '2024-09', 'deepseek-v3': '2024-12',
    'deepseek-r1': '2025-01', 'deepseek-v3-0324': '2025-03', 'deepseek-r1-0528': '2025-05', 'deepseek-v3.1': '2025-08',
    'deepseek-v3.1-thinking': '2025-08', 'deepseek-v3.1-terminus': '2025-09', 'deepseek-v3.1-terminus-thinking': '2025-09',
    'deepseek-v3.2-exp': '2025-09', 'deepseek-v3.2-exp-thinking': '2025-09',
    # others
    'vicuna-13b': '2023-04', 'vicuna-7b': '2023-04', 'vicuna-33b': '2023-06', 'vicuna-13b-v1.3': '2023-06',
    'vicuna-7b-v1.3': '2023-06', 'vicuna-33b-v1.3': '2023-06', 'vicuna-13b-v1.5': '2023-08', 'vicuna-7b-v1.5': '2023-08',
    'alpaca-7b': '2023-03', 'alpaca-13b': '2023-03', 'koala-13b': '2023-04', 'oasst-pythia-12b': '2023-04',
    'dolly-v2-12b': '2023-04', 'stablelm-tuned-alpha-7b': '2023-04', 'chatglm-6b': '2023-03', 'chatglm2-6b': '2023-06',
    'chatglm3-6b': '2023-10', 'fastchat-t5-3b': '2023-04', 'mpt-7b-chat': '2023-05', 'mpt-30b-chat': '2023-06',
    'RWKV-4-Raven-14B': '2023-04', 'rwkv-4-raven-14b': '2023-04', 'guanaco-33b': '2023-05', 'wizardlm-13b': '2023-05',
    'wizardlm-70b': '2023-08', 'falcon-180b-chat': '2023-09', 'palm-2': '2023-05', 'codellama-34b-instruct': '2023-08',
    'zephyr-7b-alpha': '2023-10', 'zephyr-7b-beta': '2023-10', 'openchat-3.5': '2023-11', 'openchat-3.5-0106': '2024-01',
    'openhermes-2.5-mistral-7b': '2023-10', 'yi-34b-chat': '2023-11', 'tulu-2-dpo-70b': '2023-11', 'starling-lm-7b-alpha': '2023-11',
    'starling-lm-7b-beta': '2024-03', 'solar-10.7b-instruct-v1.0': '2023-12', 'pplx-70b-online': '2023-11',
    'pplx-7b-online': '2023-11', 'nous-hermes-2-mixtral-8x7b-dpo': '2024-01', 'stripedhyena-nous-7b': '2023-12',
    'dolphin-2.2.1-mistral-7b': '2023-11', 'mpt-30b-chat ': '2023-06', 'llama-13b': '2023-02', 'gpt4all-13b-snoozy': '2023-04',
    'qwen-14b': '2023-09', 'claude-instant-1.0': '2023-03',
    'dbrx-instruct': '2024-03', 'dbrx-instruct-preview': '2024-03', 'command-r': '2024-03', 'command-r-plus': '2024-04',
    'command-a-03-2025': '2025-03', 'yi-large-preview': '2024-05', 'Yi-34B-Chat': '2023-11', 'glm-4-0116': '2024-01',
    'glm-4-0520': '2024-05', 'glm-4-air': '2024-06', 'glm-4.5': '2025-07', 'glm-4.5-air': '2025-07', 'glm-4.5v': '2025-08',
    'glm-4.6': '2025-09', 'athene-70b-0725': '2024-07', 'athene-v2-chat': '2024-11', 'internlm2-20b-chat': '2024-01',
    'internlm2-20b-5-chat': '2024-07', 'reka-core-20240501': '2024-05', 'grok-3-preview-02-24': '2025-02',
    'grok-3-mini-beta': '2025-04', 'grok-3-mini-high': '2025-04', 'grok-4-0709': '2025-07', 'grok-4-0709-old2': '2025-07',
    'grok-4-fast': '2025-09', 'grok-4-fast-reasoning': '2025-09', 'kimi-k2-0711-preview': '2025-07',
    'kimi-k2-0905-preview': '2025-09', 'minimax-m1': '2025-06', 'amazon.nova-pro-v1:0': '2024-12',
    'amazon-nova-experimental-chat-05-14': '2025-05', 'OpenThinker2-32B': '2025-04', 's1.1-32B': '2025-02', 'step-3': '2025-07',
    'step-1o-turbo-202506': '2025-06', 'longcat-flash-chat': '2025-09', 'ling-flash-2.0': '2025-09', 'ring-flash-2.0': '2025-09',
    'mai-1-preview': '2025-08', 'ibm-granite-h-small': '2025-10', 'MiMo-7B': '2025-05', 'MiMo-VL-7B-RL-2508': '2025-08',
    'hunyuan-vision-1.5-thinking': '2025-09',
    'llama-3.1-405b-instruct-fp8': '2024-07', 'llama-3.1-405b-instruct-fp8-no-sys-prompt': '2024-07',
    'llama-3.1-nemotron-51b-instruct': '2024-09', 'llama-3.1-nemotron-70b-instruct': '2024-10', 'mistral-next': '2024-02',
    'nemotron-4-340b-instruct': '2024-06', 'phi-3-medium-4k-instruct': '2024-05', 'phi-3-mini-128k-instruct': '2024-04',
    'phi-3-small-8k-instruct': '2024-05', 'qwen2.5-72b-instruct': '2024-09', 'snorkel-mistral-pairrm-dpo': '2024-01',
    'snowflake-arctic-instruct': '2024-04', 'yi-1.5-34b-chat': '2024-05', 'yi-large': '2024-05', 'yi-lightning': '2024-10',
    # HELM Capabilities (WildBench) model names, organisation prefix removed
    'gemini-1.5-flash-002': '2024-09', 'gemini-1.5-pro-002': '2024-09', 'gemini-2.0-flash-lite-preview-02-05': '2025-02',
    'gemini-2.5-flash-lite': '2025-07', 'gemini-2.5-flash-preview-04-17': '2025-04', 'gemini-2.5-pro-preview-03-25': '2025-03',
    'gemini-3-pro-preview': '2025-11', 'granite-3.3-8b-instruct': '2025-04', 'granite-4.0-h-small': '2025-10',
    'granite-4.0-micro': '2025-10', 'marin-8b-instruct': '2025-05', 'llama-3.1-405b-instruct-turbo': '2024-07',
    'llama-3.1-70b-instruct-turbo': '2024-07', 'llama-3.1-8b-instruct-turbo': '2024-07',
    'llama-4-maverick-17b-128e-instruct-fp8': '2025-04', 'mistral-7b-instruct-v0.3': '2024-05', 'mistral-large-2411': '2024-11',
    'mistral-small-2503': '2025-03', 'kimi-k2-instruct': '2025-07', 'qwen2.5-72b-instruct-turbo': '2024-09',
    'qwen2.5-7b-instruct-turbo': '2024-09', 'qwen3-235b-a22b-fp8-tput': '2025-04', 'qwen3-235b-a22b-instruct-2507-fp8': '2025-07',
    'palmyra-x-004': '2024-10', 'palmyra-x5': '2025-04', 'grok-3-beta': '2025-04', 'olmo-2-1124-13b-instruct': '2024-11',
    'olmo-2-1124-7b-instruct': '2024-11', 'olmo-2-0325-32b-instruct': '2025-03', 'olmoe-1b-7b-0125-instruct': '2025-01',
    'nova-lite-v1:0': '2024-12', 'nova-micro-v1:0': '2024-12', 'nova-pro-v1:0': '2024-12', 'nova-premier-v1:0': '2025-04',
    'glm-4.5-air-fp8': '2025-07',
}

FAMILY = (('palmyra', 'Writer'), ('granite', 'IBM'), ('olmo', 'AllenAI'), ('claude', 'Anthropic'), ('gemini', 'Google'), ('gemma', 'Google'), ('palm', 'Google'), ('bard', 'Google'),
          ('gpt', 'OpenAI'), ('o1', 'OpenAI'), ('o3', 'OpenAI'), ('o4', 'OpenAI'), ('chatgpt', 'OpenAI'),
          ('davinci', 'OpenAI'), ('qwen', 'Qwen'), ('qwq', 'Qwen'), ('deepseek', 'DeepSeek'), ('magistral', 'Mistral'),
          ('mistral', 'Mistral'), ('mixtral', 'Mistral'), ('grok', 'xAI'), ('llama', 'Meta'), ('command', 'Cohere'),
          ('cohere', 'Cohere'), ('nova', 'Amazon'), ('hunyuan', 'Tencent'), ('kimi', 'Moonshot'), ('minimax', 'MiniMax'),
          ('glm', 'Zhipu'), ('vicuna', 'LMSYS'), ('yi-', 'Yi'), ('athene', 'Nexusflow'))


def family(name):
    m = name.lower()
    if 'nemotron' in m:
        return 'NVIDIA'
    for k, v in FAMILY:
        if k in m:
            return v
    return 'other'


def release_month(name):
    if name in TABLE:
        return TABLE[name]
    m = re.search(r'(20[12]\d)-?(0[1-9]|1[0-2])-?([0-3]\d)(?!\d)', name)      # 20240620, 2024-05-13
    if m:
        return '%s-%s' % (m.group(1), m.group(2))
    m = re.search(r'(?<!\d)(0[1-9]|1[0-2])-(20[12]\d)(?!\d)', name)          # 09-2025
    if m:
        return '%s-%s' % (m.group(2), m.group(1))
    base = re.sub(r'(-thinking.*|-old\d*|-high|-no-thinking|-invalid|-latest)$', '', name)
    return TABLE.get(base)
