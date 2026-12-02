#!/usr/bin/env python3
"""Study 3 reward models: score every version of every answer (data_raw/study3/versions.json) with one reward model.
Runs in a separate environment with torch and transformers, one model per call.

Reward models (fixed before any score; scalar sequence classifiers, weights from the Hugging Face hub):
  skywork_llama   Skywork/Skywork-Reward-V2-Llama-3.1-8B   bf16
  skywork_qwen    Skywork/Skywork-Reward-V2-Qwen3-8B       bf16
  tulu3           allenai/Llama-3.1-Tulu-3-8B-RM           bf16
  offsetbias      NCSOFT/Llama-3-OffsetBias-RM-8B          bf16
  nemotron32      nvidia/Qwen-3-Nemotron-32B-Reward        fp16; the user turn gets " /nothink" and the answer is
                                                           preceded by an empty thinking trace, as the model card asks
Input: the conversation [user: bare Arena question, assistant: version text], formatted with the model's own chat
template (a duplicated BOS token is removed, as in the Skywork model card); the score is the single output logit.
Output: results/study3_rm_<name>.json with the scores and the run settings (scores only, no text).
Usage: python study3_rm.py NAME MODEL_DIR [--device cuda:0]"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RMS = {'skywork_llama': ('Skywork/Skywork-Reward-V2-Llama-3.1-8B', 'bfloat16', False),
       'skywork_qwen': ('Skywork/Skywork-Reward-V2-Qwen3-8B', 'bfloat16', False),
       'tulu3': ('allenai/Llama-3.1-Tulu-3-8B-RM', 'bfloat16', False),
       'offsetbias': ('NCSOFT/Llama-3-OffsetBias-RM-8B', 'bfloat16', False),
       'nemotron32': ('nvidia/Qwen-3-Nemotron-32B-Reward', 'float16', True)}


def main():
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name, model_dir = sys.argv[1], sys.argv[2]
    repo, dtype, nothink = RMS[name]
    device = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cuda:0'
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, torch_dtype=getattr(torch, dtype),
                                                               num_labels=1, device_map=device)
    model.eval()
    adds_bos = bool(tok.bos_token_id is not None and tok('x').input_ids[:1] == [tok.bos_token_id])
    data = json.load(open(os.path.join(ROOT, 'data_raw', 'study3', 'versions.json'), encoding='utf-8'))
    scores, n_tok, t0 = {}, [], time.time()
    with torch.no_grad():
        for aid in sorted(data):
            d = data[aid]; scores[aid] = {}
            for ver in sorted(d['versions']):
                q, a = d['question'], d['versions'][ver]
                if nothink:
                    q, a = q + ' /nothink', '<think>\n\n</think>\n\n' + a
                text = tok.apply_chat_template([{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}],
                                               tokenize=False)
                if adds_bos and tok.bos_token and text.startswith(tok.bos_token):
                    text = text[len(tok.bos_token):]
                enc = tok(text, return_tensors='pt').to(device)
                n_tok.append(enc['input_ids'].shape[1])
                scores[aid][ver] = model(**enc).logits[0][0].float().item()
    out = dict(rm=name, repo=repo, dtype=dtype, nothink_format=nothink, model_dir=os.path.abspath(model_dir),
               config_sha256=_sha(os.path.join(model_dir, 'config.json')),
               versions_sha256=_sha(os.path.join(ROOT, 'data_raw', 'study3', 'versions.json')),
               torch=torch.__version__, transformers=transformers.__version__, device=device,
               bos_dedup=adds_bos, max_tokens_seen=max(n_tok), seconds=round(time.time() - t0, 1),
               utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), scores=scores)
    path = os.path.join(ROOT, 'results', 'study3_rm_%s.json' % name)
    json.dump(out, open(path, 'w', encoding='utf-8'), indent=1)
    print(name, len(scores), 'answers scored in', out['seconds'], 's ->', path)


def _sha(path):
    import hashlib
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in RMS:
        sys.exit(__doc__)
    main()
