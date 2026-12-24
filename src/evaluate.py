"""Run matched single-head interventions on GPT-Neo-125M."""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from metrics import measure
from dataset import MODEL

MODES = ('zero_all', 'zero_final', 'mean_all', 'mean_final')


def projections(model):
    return [b.attn.attention.out_proj for b in model.transformer.h]


@contextmanager
def intervene(model, layer, head, mode, means):
    size = model.config.hidden_size // model.config.num_heads
    part = slice(head*size, (head+1)*size)
    pos = -1 if mode.endswith('final') else slice(None)
    def hook(module, args):
        x = args[0].clone()
        x[:, pos, part] = 0 if mode.startswith('zero') else means[layer][mode][part]
        return (x, *args[1:])
    handle = projections(model)[layer].register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def reference_means(model, encode, rows):
    sums = {}
    for relation in sorted({r['relation'] for r in rows}):
        group = [r for r in rows if r['relation'] == relation]
        values = [[] for _ in projections(model)]
        def capture(layer):
            def hook(module, args):
                x = args[0][0].float()
                values[layer].append((x.mean(0), x[-1].clone()))
            return hook
        handles = [p.register_forward_pre_hook(capture(i)) for i,p in enumerate(projections(model))]
        try:
            for row in group:
                model(encode(row['prompt']), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        sums[relation] = [dict(mean_all=torch.stack([x[0] for x in v]).mean(0),
                               mean_final=torch.stack([x[1] for x in v]).mean(0)) for v in values]
    return sums


@torch.inference_mode()
def run(args):
    rows = json.loads(args.data.read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation='eager').to(args.device).eval()
    def encode(text):
        return tokenizer(text, return_tensors='pt').input_ids.to(args.device)
    means = reference_means(model, encode, [r for r in rows if r['split']=='reference'])
    heads = [(l,h) for l in range(model.config.num_layers) for h in range(model.config.num_heads)]
    selected = set(heads)
    if args.split == 'evaluation':
        selected = {tuple(h) for h in json.loads(args.heads.read_text())}
        controls = random.Random(42).sample(sorted(set(heads)-selected), min(len(selected), len(set(heads)-selected)))
        heads = sorted(selected | set(controls))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w') as stream:
        cases = [r for r in rows if r['split']==args.split]
        cases = cases[:args.limit]
        total = len(cases)
        for completed, row in enumerate(cases, start=1):
            prompts = [row['prompt']] + (row['paraphrases'][:1] if args.paraphrase else [])
            for index, prompt in enumerate(prompts):
                ids = encode(prompt)
                base = model(ids, use_cache=False).logits[0,-1]
                for layer, head in heads:
                    for mode in MODES:
                        with intervene(model, layer, head, mode, means[row['relation']]):
                            logits = model(ids, use_cache=False).logits[0,-1]
                        result = measure(logits, base, row['correct_id'], row['foil_id'])
                        stream.write(json.dumps(dict(fact_id=row['fact_id'], relation=row['relation'], prompt_index=index,
                            layer=layer, head=head, mode=mode, selected=(layer,head) in selected, **result))+'\n')
                stream.flush()
            print(f'{completed}/{total} completed | fact {row["fact_id"]}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/facts.json'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['discovery','evaluation'], default='discovery')
    p.add_argument('--heads', type=Path, default=Path('outputs/heads.json'))
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--limit', type=int, default=200)
    p.add_argument('--paraphrase', action='store_true')
    run(p.parse_args())
