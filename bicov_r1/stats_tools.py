"""BiCoV, Round-1: collect the finished runs and test differences.

  python stats_tools.py collect --out RUNS            -> RUNS/summary.csv (one row per run), RUNS/groups.csv (mean and std over seeds)
  python stats_tools.py compare --out RUNS --a msvd_full --b msvd_nokg
      paired bootstrap over test videos (10,000 resamples) on the per-video CIDEr, averaged over the seeds of each system

A group is the tag without its seed suffix (msvd_full_s3 -> msvd_full).
The corpus CIDEr of coco-caption is the mean of the per-video scores, so resampling videos is exact for it.
"""
import argparse, csv, json, os, re
import numpy as np

M = ('Bleu_4', 'METEOR', 'ROUGE_L', 'CIDEr')


def runs(out):
    for tag in sorted(os.listdir(out)):
        f = os.path.join(out, tag, 'metrics.json')
        if os.path.exists(f):
            m = json.load(open(f))
            if m.get('finished'):
                yield tag, m


def collect(a):
    rows, groups = [], {}
    for tag, m in runs(a.out):
        r = {'tag': tag, 'group': re.sub(r'_s\d+$', '', tag), 'best_val_epoch': m.get('best_val_epoch', ''),
             'train_min': round(m.get('train_seconds', 0) / 60, 1), 'gpu_mem_gb': m.get('gpu_mem_gb', ''), 'parameters': m['parameters']}
        for proto in ('standard', 'legacy'):
            for k in M:
                r[f'{proto}_{k}'] = round(100 * m['test'].get(proto, {}).get(k, float('nan')), 2)
        for k in M:
            r[f'lastepoch_{k}'] = round(100 * m.get('test_last_epoch', {}).get('standard', {}).get(k, float('nan')), 2)
        for k, v in m.get('extra', {}).items():
            r[f'extra_{k}_CIDEr'] = round(100 * v['CIDEr'], 2)
        rows.append(r)
        groups.setdefault(r['group'], []).append(r)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('tag', 'group'), k))
    with open(os.path.join(a.out, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, 'groups.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['group', 'runs'] + [f'{k}_{s}' for k in M for s in ('mean', 'std')] + ['legacy_CIDEr_mean', 'train_min_mean'])
        for g, rs in sorted(groups.items()):
            line = [g, len(rs)]
            for k in M:
                x = np.array([r[f'standard_{k}'] for r in rs])
                line += [round(x.mean(), 2), round(x.std(ddof=1), 2) if len(x) > 1 else '']
            line += [round(np.nanmean([r['legacy_CIDEr'] for r in rs]), 2), round(np.mean([r['train_min'] for r in rs]), 1)]
            w.writerow(line)
            print(*line, sep='\t')


def per_video(out, group):
    acc = []
    for tag, m in runs(out):
        if re.sub(r'_s\d+$', '', tag) == group:
            acc.append(json.load(open(os.path.join(out, tag, 'cider_per_video.json'))))
    vids = sorted(acc[0])
    return vids, np.mean([[d[v] for v in vids] for d in acc], axis=0), len(acc)


def compare(a):
    va, xa, na = per_video(a.out, a.a)
    vb, xb, nb = per_video(a.out, a.b)
    assert va == vb
    d = 100 * (xa - xb)
    rs = np.random.RandomState(0)
    boot = d[rs.randint(0, len(d), (a.n, len(d)))].mean(1)
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    res = {'a': a.a, 'b': a.b, 'seeds_a': na, 'seeds_b': nb, 'videos': len(d), 'CIDEr_a': float(100 * xa.mean()), 'CIDEr_b': float(100 * xb.mean()),
           'difference': float(d.mean()), 'ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], 'p_two_sided': float(p),
           'videos_better': int((d > 0).sum()), 'videos_worse': int((d < 0).sum())}
    print(json.dumps(res, indent=1))
    os.makedirs(os.path.join(a.out, 'compare'), exist_ok=True)
    json.dump(res, open(os.path.join(a.out, 'compare', f'{a.a}__vs__{a.b}.json'), 'w'), indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['collect', 'compare'])
    p.add_argument('--out', required=True)
    p.add_argument('--a'); p.add_argument('--b')
    p.add_argument('--n', type=int, default=10000)
    a = p.parse_args()
    collect(a) if a.cmd == 'collect' else compare(a)
