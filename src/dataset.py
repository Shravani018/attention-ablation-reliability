"""Prepare subject-disjoint CounterFact partitions with single-token answers."""
import argparse
import json
import random
from pathlib import Path
from urllib.request import urlopen

from transformers import AutoTokenizer

URL = 'https://rome.baulab.info/data/dsets/counterfact.json'
MODEL = 'EleutherAI/gpt-neo-125M'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--out', type=Path, default=Path('data/facts.json'))
    args = parser.parse_args()
    if args.source:
        raw = json.loads(args.source.read_text())
    else:
        with urlopen(URL, timeout=120) as response:
            raw = json.load(response)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    random.Random(42).shuffle(raw)
    groups = {}
    for item in raw:
        req = item['requested_rewrite']
        subject = req['subject'].strip().casefold()
        prompt = req['prompt'].format(req['subject']).rstrip()
        answers = [' ' + req[key]['str'].strip() for key in ('target_true', 'target_new')]
        ids = [tokenizer.encode(a, add_special_tokens=False) for a in answers]
        if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
            continue
        if prompt.lower().endswith((' the', ' a', ' an')):
            continue
        relation = req['relation_id']
        groups.setdefault(relation, []).append(dict(fact_id=item['case_id'], subject=subject,
            relation=relation, prompt=prompt, paraphrases=item.get('paraphrase_prompts', []),
            correct=answers[0], foil=answers[1], correct_id=ids[0][0], foil_id=ids[1][0]))
    selected, seen = [], set()
    for relation in sorted(groups, key=lambda r: -len(groups[r])):
        pool = []
        for row in groups[relation]:
            if row['subject'] not in seen and row['subject'] not in {x['subject'] for x in pool}:
                pool.append(row)
            if len(pool) == 40:
                break
        if len(pool) < 40:
            continue
        for i, row in enumerate(pool):
            row['split'] = 'reference' if i < 10 else 'discovery' if i < 20 else 'evaluation'
        selected.extend(pool)
        seen.update(x['subject'] for x in pool)
        if len(selected) == 200:
            break
    if len(selected) != 200:
        raise ValueError('Insufficient eligible records; inspect dataset before relaxing criteria.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selected, indent=2))
    print('Review factual labels, grammar and paraphrases in', args.out, 'before evaluation.')


if __name__ == '__main__':
    main()
