"""Summarise interventions and select heads using discovery data only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--select', action='store_true')
    args = p.parse_args()
    df = pd.read_json(args.input, lines=True)
    args.out.mkdir(parents=True, exist_ok=True)
    df['improved'] = df.delta_score > .1
    df['discordant'] = df.improved & (df.delta_probability < -1e-6)
    df['corrected'] = ~df.baseline_top1 & df.correct_top1
    df['damaged'] = df.baseline_top1 & ~df.correct_top1
    df['wrong'] = ~df.baseline_top1
    df['right'] = df.baseline_top1
    primary = df[df.prompt_index == 0]
    ranks = primary.groupby(['layer','head','mode']).delta_score.mean().unstack()
    ranks.to_csv(args.out/'head_effects.csv')
    ranks.corr(method='spearman').to_csv(args.out/'agreement.csv')
    if args.select:
        heads = set()
        for mode in ranks:
            heads.update(ranks[mode].nlargest(5).index.tolist())
        (args.out/'heads.json').write_text(json.dumps(sorted(heads)))
    rng = np.random.default_rng(42)
    results = []
    for (mode, selected), group in primary.groupby(['mode','selected']):
        counts = group.groupby('fact_id')[['discordant','improved','corrected','wrong','damaged','right']].sum().to_numpy()
        def ratios(a):
            return np.divide(a[::2], a[1::2], out=np.full(3,np.nan), where=a[1::2]!=0)
        point = ratios(counts.sum(0))
        draws = np.array([ratios(counts[rng.integers(len(counts),size=len(counts))].sum(0)) for _ in range(1000)])
        for i, metric in enumerate(['discordance','correction','degradation']):
            valid = draws[:,i][np.isfinite(draws[:,i])]
            lo,hi = np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
            results.append(dict(mode=mode,selected=selected,metric=metric,value=point[i],lower=lo,upper=hi))
    pd.DataFrame(results).to_csv(args.out/'summary.csv',index=False)
    df.to_csv(args.out/'observations.csv',index=False)


if __name__ == '__main__':
    main()
