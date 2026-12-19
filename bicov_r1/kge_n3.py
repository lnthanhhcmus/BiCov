"""BiCoV, Round-1: ComplEx (and, for comparison, DistMult and TransE) trained with the N3 recipe on the video knowledge graph.

Recipe (Lacroix et al., 2018; the same code base family as TNTComplEx, TPComplEx and FTPComplEx):
reciprocal relations, 1-N scoring with cross-entropy, nuclear 3-norm regulariser, Adagrad.
The split of the triples is the one of kg_tools.py (80/10/10, seed 1910), so link-prediction numbers are comparable.
The epoch is selected on the validation triples; filtered MRR and Hits@k are reported on the test triples.

  python kge_n3.py --data D --dataset MSVD --dim 100 --reg 0.01 --kind cxn3            -> features/MSVD_cxn3_{split}.h5
  python kge_n3.py --data D --dataset MSVD --sweep                                      -> graph/sweep_n3.json (no features)
"""
import argparse, json, os, random
import numpy as np
import h5py
import torch

SPLITS = ('train', 'val', 'test')


def split_triples(g, mode, seed):
    src = SPLITS if mode == 'transductive' else ('train',)
    distinct = sorted({tuple(t) for s in src for ts in g[s].values() for t in ts})
    random.Random(seed).shuffle(distinct)
    n1, n2 = int(0.8 * len(distinct)), int(0.9 * len(distinct))
    tr = distinct[:n1]
    ents = sorted({e for h, r, t in tr for e in (h, t)}); rels = sorted({r for h, r, t in tr})
    e2i, r2i = {e: i for i, e in enumerate(ents)}, {r: i for i, r in enumerate(rels)}
    ok = lambda x: x[0] in e2i and x[2] in e2i and x[1] in r2i
    enc = lambda ts: torch.tensor([[e2i[h], r2i[r], e2i[t]] for h, r, t in ts if ok((h, r, t))], dtype=torch.long).reshape(-1, 3)
    return enc(tr), enc(distinct[n1:n2]), enc(distinct[n2:]), e2i, r2i


def both(x, n_r):                                   # add the reciprocal queries (t, r + n_r, h)
    return torch.cat([x, torch.stack([x[:, 2], x[:, 1] + n_r, x[:, 0]], 1)])


MODEL = 'complex'


def scores(E, R, q, d):
    h, r = E[q[:, 0]], R[q[:, 1]]
    if MODEL == 'distmult':                         # symmetric bilinear model, same number of real parameters
        return (h * r) @ E.t(), (h, r)
    if MODEL == 'transe':                           # translation, L1 distance, scored against every entity
        return -torch.cdist(h + r, E, p=1), (h, r)
    re, im = h[:, :d] * r[:, :d] - h[:, d:] * r[:, d:], h[:, :d] * r[:, d:] + h[:, d:] * r[:, :d]
    return re @ E[:, :d].t() + im @ E[:, d:].t(), (h, r)


def evaluate(E, R, x, known, d):
    """Filtered ranks of the true tail for the queries x (already holding both directions)."""
    with torch.no_grad():
        s, _ = scores(E, R, x, d)
        tgt = s[torch.arange(len(x)), x[:, 2]].clone()
        for i, (h, r, t) in enumerate(x.tolist()):
            f = known.get((h, r), ())
            if f:
                s[i, list(f)] = -1e9
        rank = 1 + (s > tgt[:, None]).sum(1).float() + ((s == tgt[:, None]).sum(1).float()) / 2      # realistic rank for ties
    return {'mrr': float((1 / rank).mean()), 'hits@1': float((rank <= 1).float().mean()), 'hits@3': float((rank <= 3).float().mean()),
            'hits@10': float((rank <= 10).float().mean()), 'queries': len(x)}


def train(tr, va, te, n_e, n_r, d, reg, lr, epochs, batch, seed, dev, every=10):
    torch.manual_seed(seed)
    E = torch.nn.Parameter(torch.randn(n_e, 2 * d, device=dev) * 1e-2)
    R = torch.nn.Parameter(torch.randn(2 * n_r, 2 * d, device=dev) * 1e-2)
    opt = torch.optim.Adagrad([E, R], lr=lr)
    X, V, T = both(tr, n_r).to(dev), both(va, n_r).to(dev), both(te, n_r).to(dev)
    known = {}
    for part in (X, V, T):
        for h, r, t in part.tolist():
            known.setdefault((h, r), set()).add(t)
    known_minus = lambda part: {k: v for k, v in known.items()}      # filter with all true answers; the target is restored via tgt
    best = (-1, None, None, 0)
    g = torch.Generator().manual_seed(seed)
    mod = lambda a: torch.sqrt(a[:, :d] ** 2 + a[:, d:] ** 2)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(X), generator=g).to(dev)
        for i in range(0, len(X), batch):
            q = X[perm[i:i + batch]]
            s, (h, r) = scores(E, R, q, d)
            t = E[q[:, 2]]
            loss = torch.nn.functional.cross_entropy(s, q[:, 2]) + reg * (mod(h) ** 3 + mod(r) ** 3 + mod(t) ** 3).sum() / len(q)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % every == 0 or ep == epochs:
            m = evaluate(E, R, V, known, d)
            if m['mrr'] > best[0]:
                best = (m['mrr'], E.detach().clone(), R.detach().clone(), ep)
    Eb, Rb = best[1], best[2]
    return Eb, Rb, {'val': evaluate(Eb, Rb, V, known, d), 'test': evaluate(Eb, Rb, T, known, d), 'train_sample': evaluate(Eb, Rb, X[:2000], {}, d),
                    'best_epoch': best[3]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--dataset', default='MSVD')
    p.add_argument('--mode', default='transductive', choices=['transductive', 'inductive'])
    p.add_argument('--dim', type=int, default=100); p.add_argument('--reg', type=float, default=0.01)
    p.add_argument('--lr', type=float, default=0.1); p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch', type=int, default=1000); p.add_argument('--seed', type=int, default=1910)
    p.add_argument('--kind', default='cxn3'); p.add_argument('--sweep', action='store_true')
    p.add_argument('--model', default='complex', choices=['complex', 'distmult', 'transe'])
    a = p.parse_args()
    global MODEL
    MODEL = a.model
    root = os.path.join(a.data, a.dataset)
    g = json.load(open(os.path.join(root, 'graph', 'triples.json')))
    tr, va, te, e2i, r2i = split_triples(g, a.mode, a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.sweep:
        out = []
        for d in (100, 200):
            for reg in (0.0, 0.001, 0.003, 0.01, 0.03, 0.1):
                _, _, m = train(tr, va, te, len(e2i), len(r2i), d, reg, a.lr, a.epochs, a.batch, a.seed, dev)
                out.append({'dim': d, 'reg': reg, **m}); print(json.dumps(out[-1]), flush=True)
        json.dump(out, open(os.path.join(root, 'graph', f'sweep_{a.model}_{a.mode}.json'), 'w'), indent=1)
        return
    E, R, m = train(tr, va, te, len(e2i), len(r2i), a.dim, a.reg, a.lr, a.epochs, a.batch, a.seed, dev)
    E, R = E.cpu().numpy(), R.cpu().numpy()[:len(r2i)]
    cx = lambda x: (x[:, :a.dim] + 1j * x[:, a.dim:]).astype(np.complex64)
    if a.model == 'complex':
        E, R = cx(E), cx(R)
    width = E.shape[1]
    kept = dropped = 0
    for s in SPLITS:
        with h5py.File(os.path.join(root, 'features', f'{a.dataset}_{a.kind}_{s}.h5'), 'w') as f:
            for v, ts in g[s].items():
                ok = [x for x in ts if x[0] in e2i and x[2] in e2i and x[1] in r2i]
                kept += len(ok); dropped += len(ts) - len(ok)
                x = np.stack([np.concatenate([E[e2i[h]], R[r2i[r]], E[e2i[t]]]) for h, r, t in ok]) if ok else np.zeros((0, 3 * width), E.dtype)
                f.create_dataset(v, data=x)
    info = {'kind': a.kind, 'model': a.model + '-N3', 'dim': a.dim, 'reg': a.reg, 'lr': a.lr, 'epochs': a.epochs, 'batch': a.batch, 'mode': a.mode,
            'seed': a.seed, 'training_triples': len(tr), 'entities': len(e2i), 'relations': len(r2i), 'rows_kept': kept, 'rows_dropped': dropped,
            'link_prediction': m}
    json.dump(info, open(os.path.join(root, 'graph', f'embed_{a.kind}.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
