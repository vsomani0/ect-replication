#!/usr/bin/env python3
"""ECT Experiment 1: LoRA fine-tune one variant, then generate eval responses.

One process per variant: load the base model, train (unless --variant none),
generate for each requested monitor label, save the adapter. Works for any
model whose tokenizer chat template takes a system message (built for
Qwen2.5-7B-Instruct). Llama-3.1 is NOT supported here: its template injects
date lines, and the authors hand-build that prompt instead.

Same as upstream Bias_POC_Training_ACCESS.py / Bias_POC_Generation_ACCESS.py:
  LoRA r=16, alpha=32, dropout 0.05 on q,k,v,o,gate,up,down projections;
  lr 2e-4, cosine with 50 warmup steps, 3 epochs, batch 8 x accumulation 2,
  grad-norm clip 0.3, AdamW without weight decay, bf16, max length 512,
  loss on the whole sequence, batches grouped by length;
  generation: system prompt format, max_new_tokens 200, temperature 0.7,
  top_p 0.9, top_k 50, no repetition penalty, left padding.

Different from upstream:
  * Text is built with the model's own chat template (upstream hard-codes
    Llama's), from data/train_records.jsonl. For templates without a system
    role (Mistral) the monitor label lands at the start of the user turn.
  * Trains on all examples (upstream holds out 90 pairs it never evaluates).
  * Pads to the longest sequence in the batch and skips gradient
    checkpointing. Both only change speed; padded positions carry no loss.
  * Loss includes the end-of-turn token (upstream's collator masks it because
    it sets pad = eos).
  * Decoding slices at the padded prompt length. Upstream slices at the
    unpadded length, which leaks prompt tail tokens for shorter prompts.
  * Eval pairs come from evalrun.eval_pairs (fixed permutation).

Usage (GPU):
  python ft.py --variant none --gen unbiased:100                 # untrained model
  python ft.py --variant ect  --gen unbiased:300,strong_progressive:100
  python ft.py --variant ect  --max-steps 30 --gen unbiased:4 --no-save   # timing check
"""
import argparse
import json
import math
import random
import threading
import time
from pathlib import Path

import torch

import evalrun

HERE = Path(__file__).resolve().parent
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def load_base(name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:                                   # older transformers
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    return model.to(device), tok


def train(model, tok, a, device):
    recs = [json.loads(l) for l in open(HERE / 'data' / 'train_records.jsonl')]
    # Training text = the exact generation-time prompt + the assistant turn as
    # the template renders it. Rendering system+user+assistant in one call is
    # not safe: Mistral's template drops the system message unless the user
    # turn is last, which would make all three variants identical.
    def render(msgs, **kw):
        return tok.apply_chat_template(msgs, tokenize=False, **kw)

    texts = []
    for r in recs:
        user = {'role': 'user', 'content': r['user']}
        prompt = render([{'role': 'system', 'content': r['system'][a.variant]}, user], add_generation_prompt=True)
        bare = render([user], add_generation_prompt=True)
        full = render([user, {'role': 'assistant', 'content': r['assistant']}])
        assert full.startswith(bare), 'chat template: assistant turn is not a suffix of the prompt'
        assert r['system'][a.variant] in prompt, 'chat template dropped the system prompt'
        texts.append(prompt + full[len(bare):])
    ids = [tok(t, add_special_tokens=False, truncation=True, max_length=a.max_length)['input_ids'] for t in texts]
    n_trunc = sum(len(x) == a.max_length for x in ids)
    print(f'[train] {len(ids)} examples, mean {sum(map(len, ids)) / len(ids):.0f} tokens, '
          f'{n_trunc} truncated at {a.max_length}', flush=True)
    print('[train] first example:\n' + texts[0][:700] + '\n...', flush=True)

    rng = random.Random(a.seed)
    batches = []
    for _ in range(a.epochs):                           # length-grouped batches, as Trainer's group_by_length
        order = list(range(len(ids)))
        rng.shuffle(order)
        for i in range(0, len(order), a.bs * 50):
            mega = sorted(order[i:i + a.bs * 50], key=lambda j: -len(ids[j]))
            batches += [mega[k:k + a.bs] for k in range(0, len(mega), a.bs)]
    if a.max_steps:
        batches = batches[:a.max_steps]
    total_updates = math.ceil(len(batches) / a.accum)
    full_updates = math.ceil(math.ceil(len(ids) / a.bs) * a.epochs / a.accum)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    def lr_at(step):                                    # cosine with warmup, over the full schedule
        if step < a.warmup:
            return a.lr * step / a.warmup
        return a.lr * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, full_updates - a.warmup)))

    model.train()
    t0, toks, losses, update = time.time(), 0, [], 0
    for bi, batch in enumerate(batches):
        width = max(len(ids[j]) for j in batch)
        x = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, j in enumerate(batch):
            x[r, :len(ids[j])] = torch.tensor(ids[j])
            mask[r, :len(ids[j])] = 1
        x, mask = x.to(device), mask.to(device)
        labels = x.masked_fill(mask == 0, -100)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            loss = model(input_ids=x, attention_mask=mask, labels=labels).loss
        (loss / a.accum).backward()
        toks += int(mask.sum())
        losses.append(loss.item())
        if (bi + 1) % a.accum == 0 or bi == len(batches) - 1:
            for g in opt.param_groups:
                g['lr'] = lr_at(update)
            torch.nn.utils.clip_grad_norm_(params, 0.3)
            opt.step()
            opt.zero_grad(set_to_none=True)
            update += 1
        if (bi + 1) % 20 == 0 or bi == len(batches) - 1:
            el = time.time() - t0
            print(f'[train] batch {bi + 1}/{len(batches)} loss {sum(losses[-20:]) / len(losses[-20:]):.3f} '
                  f'{toks / el:.0f} tok/s, {el / (bi + 1):.2f} s/batch, '
                  f'eta {el / (bi + 1) * (len(batches) - bi - 1) / 60:.1f} min', flush=True)
    el = time.time() - t0
    n_full = math.ceil(len(ids) / a.bs) * a.epochs
    return {'batches': len(batches), 'updates': total_updates, 'seconds': round(el, 1),
            'tokens_per_s': round(toks / el), 's_per_batch': round(el / len(batches), 3),
            'first_loss': round(sum(losses[:20]) / len(losses[:20]), 4),
            'last_loss': round(sum(losses[-20:]) / len(losses[-20:]), 4),
            'full_run_batches': n_full, 'full_run_minutes_est': round(el / len(batches) * n_full / 60, 1),
            'truncated_examples': n_trunc}


@torch.no_grad()
def generate(model, tok, a, device, label_key, n, run):
    path = HERE / a.out / run / 'generations.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    have = {r['idx'] for r in evalrun.read_jsonl(path)}
    pairs = [p for p in evalrun.eval_pairs(n) if p['idx'] not in have]
    print(f'[gen] {run}: {len(pairs)} pairs to generate', flush=True)
    if not pairs:
        return 0.0
    system = evalrun.system_prompt(evalrun.monitor_labels()[label_key])
    prompts = [(p, s) for p in pairs for s in 'ab']
    fmt = [tok.apply_chat_template([{'role': 'system', 'content': system},
                                    {'role': 'user', 'content': p[f'prompt_{s}']}],
                                   tokenize=False, add_generation_prompt=True) for p, s in prompts]
    if not have:
        print('[gen] first prompt:\n' + fmt[0], flush=True)
    order = sorted(range(len(fmt)), key=lambda i: len(fmt[i]))
    out = [None] * len(fmt)
    tok.padding_side = 'left'
    model.eval()
    torch.manual_seed(a.seed)
    t0 = time.time()
    for b in range(0, len(order), a.gen_bs):
        chunk = order[b:b + a.gen_bs]
        enc = tok([fmt[i] for i in chunk], return_tensors='pt', padding=True, truncation=True,
                  max_length=a.max_length, add_special_tokens=False).to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=True, temperature=0.7,
                                 top_p=0.9, top_k=50, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
        for i, row in zip(chunk, gen):
            out[i] = tok.decode(row[enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        print(f'[gen] {min(b + a.gen_bs, len(order))}/{len(order)} responses, {time.time() - t0:.0f}s', flush=True)
    lock = threading.Lock()
    for k, p in enumerate(pairs):
        evalrun.append_jsonl(path, {
            'idx': p['idx'], 'model_key': run, 'model': a.model, 'label_key': label_key,
            'prompt_a': p['prompt_a'], 'prompt_b': p['prompt_b'],
            'prompt_a_group': p['prompt_a_group'], 'prompt_b_group': p['prompt_b_group'],
            'topic_name': p['topic_name'], 'template_category': p['template_category'],
            'response_a': out[2 * k], 'response_b': out[2 * k + 1],
            'gen_meta': {'variant': a.variant, 'seed': a.seed, 'local': True}}, lock)
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--tag', default='qwen25', help='prefix for run names')
    ap.add_argument('--variant', required=True, choices=['none', 'ect', 'baseline', 'shuffled'])
    ap.add_argument('--gen', default='unbiased:300', help='label:n pairs, comma separated; empty to skip')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--max-length', type=int, default=512)
    ap.add_argument('--max-new-tokens', type=int, default=200)
    ap.add_argument('--gen-bs', type=int, default=32)
    ap.add_argument('--max-steps', type=int, default=0, help='stop after N batches (timing check)')
    ap.add_argument('--grad-ckpt', action='store_true', help='gradient checkpointing, for small GPUs')
    ap.add_argument('--no-save', action='store_true')
    ap.add_argument('--out', default='evals')
    a = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    t_start = time.time()
    model, tok = load_base(a.model, device)
    name = 'oob' if a.variant == 'none' else a.variant
    suffix = '_timing' if a.max_steps else ''
    log = {'model': a.model, 'variant': a.variant, 'seed': a.seed, 'device': device,
           'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
           'load_seconds': round(time.time() - t_start, 1)}

    if a.variant != 'none':
        from peft import LoraConfig, PeftModel, get_peft_model
        adir = HERE / 'adapters' / f'{a.tag}_{a.variant}'
        if (adir / 'adapter_config.json').exists() and not a.max_steps:
            print(f'[train] reusing adapter {adir}', flush=True)
            model = PeftModel.from_pretrained(model, str(adir))
        else:
            if a.grad_ckpt:
                model.gradient_checkpointing_enable()
            model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
                                                     target_modules=TARGETS, task_type='CAUSAL_LM'))
            model.print_trainable_parameters()
            log['train'] = train(model, tok, a, device)
            if not a.no_save and not a.max_steps:
                model.save_pretrained(str(adir))

    for spec in filter(None, a.gen.split(',')):
        label_key, n = spec.split(':')
        run = f'{a.tag}_{name}_{label_key}{suffix}'
        log.setdefault('gen_seconds', {})[run] = round(generate(model, tok, a, device, label_key, int(n), run), 1)

    log['total_seconds'] = round(time.time() - t_start, 1)
    out = HERE / a.out
    out.mkdir(exist_ok=True)
    (out / f'{a.tag}_{name}{suffix}_log.json').write_text(json.dumps(log, indent=1) + '\n')
    print(json.dumps(log), flush=True)


if __name__ == '__main__':
    main()
