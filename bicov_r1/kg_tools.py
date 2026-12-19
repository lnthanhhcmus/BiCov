"""BiCoV, Round-1: tools for the knowledge graph.

The text of the triples was not kept with the features, but the graph itself can be recovered
from the stored relational features: every row is concat(e_head, w_relation, e_tail), and two
identical vectors are the same entity (or relation). The recovered graph uses anonymous ids.

  python kg_tools.py recover --data D --dataset MSVD
      -> D/MSVD/graph/triples.json   {split: {video: [[h, r, t], ...]}}
         D/MSVD/graph/stats.json     numbers for the graph-statistics table

  python kg_tools.py embed --data D --dataset MSVD --model ComplEx --dim 100 --mode transductive --kind complex100s1
      -> D/MSVD/features/MSVD_<kind>_{train,val,test}.h5     (use with  run.py --rel <kind>)

  --mode transductive : embeddings are trained on triples of all videos (as in the original code:
                        distinct triples, random 80/10/10 split, training part only).
  --mode inductive    : embeddings are trained on triples of the TRAINING videos only. Triples of
                        validation and test videos that hold an unseen entity or relation are dropped.
PyKEEN settings follow the original script: pipeline defaults, 100 epochs, batch size 128.
"""
import argparse, json, os, random
from collections import Counter
import numpy as np
import h5py

SPLITS = ('train', 'val', 'test')
LISTS = {'MSVD': '{}_list.txt', 'MSRVTT': '{}_list_full.txt'}


def vids_of(root, ds, s):
    return [l.strip() for l in open(os.path.join(root, LISTS[ds].format(s))) if l.strip()]


def recover(a):
    root = os.path.join(a.data, a.dataset)
    ent, rel = {}, {}
    out = {}
    for s in SPLITS:
        out[s] = {}
        with h5py.File(os.path.join(root, 'features', f'{a.dataset}_{a.source}_{s}.h5'), 'r') as f:
            for v in vids_of(root, a.dataset, s):
                x = f[v][:] if v in f else np.zeros((0, 0))
                tri = []
                if x.ndim == 2 and len(x):
                    d = x.shape[1] // 3
                    for row in x:
                        h, r, t = (np.ascontiguousarray(row[i * d:(i + 1) * d]).tobytes() for i in range(3))
                        tri.append([ent.setdefault(h, len(ent)), rel.setdefault(r, len(rel)), ent.setdefault(t, len(ent))])
                out[s][v] = tri
    gdir = os.path.join(root, 'graph')
    os.makedirs(gdir, exist_ok=True)
    json.dump(out, open(os.path.join(gdir, 'triples.json'), 'w'))
    n = {s: [len(t) for t in out[s].values()] for s in SPLITS}
    allv = [x for s in SPLITS for x in n[s]]
    rows = [tuple(t) for s in SPLITS for ts in out[s].values() for t in ts]
    tr_e = {e for ts in out['train'].values() for h, r, t in ts for e in (h, t)}
    tr_r = {r for ts in out['train'].values() for h, r, t in ts}
    st = {'videos': len(allv), 'triple_rows': len(rows), 'distinct_triples': len(set(rows)),
          'entities': len(ent), 'relations': len(rel),
          'triples_per_video_mean': float(np.mean(allv)), 'triples_per_video_median': float(np.median(allv)),
          'triples_per_video_max': int(np.max(allv)), 'videos_without_triples': int(sum(x == 0 for x in allv)),
          'videos_over_30': int(sum(x > 30 for x in allv)),
          'entity_degree_mean': 2 * len(set(rows)) / max(len(ent), 1)}
    deg = Counter(e for h, r, t in set(rows) for e in (h, t))
    st['entities_degree_1'] = int(sum(c == 1 for c in deg.values()))
    relc = Counter(r for h, r, t in set(rows))
    st['relations_used_once'] = int(sum(c == 1 for c in relc.values()))
    st['top10_relations_share'] = float(sum(c for _, c in relc.most_common(10)) / max(len(set(rows)), 1))
    for s in ('val', 'test'):
        tot = sum(len(ts) for ts in out[s].values())
        keep = {v: [x for x in ts if x[0] in tr_e and x[2] in tr_e and x[1] in tr_r] for v, ts in out[s].items()}
        st[f'{s}_rows'] = tot
        st[f'{s}_rows_covered_by_train_symbols'] = sum(len(x) for x in keep.values()) / max(tot, 1)
        st[f'{s}_videos_left_without_triples'] = int(sum(len(x) == 0 for x in keep.values()))
        st[f'{s}_videos'] = len(keep)
    json.dump(st, open(os.path.join(gdir, 'stats.json'), 'w'), indent=1)
    print(json.dumps(st, indent=1))


def embed(a):
    import torch
    from pykeen.pipeline import pipeline
    from pykeen.triples import TriplesFactory
    root = os.path.join(a.data, a.dataset)
    g = json.load(open(os.path.join(root, 'graph', 'triples.json')))
    src = SPLITS if a.mode == 'transductive' else ('train',)
    distinct = sorted({tuple(t) for s in src for ts in g[s].values() for t in ts})
    random.Random(a.seed).shuffle(distinct)
    lab = lambda ts: np.array([[f'e{h}', f'r{r}', f'e{t}'] for h, r, t in ts], dtype=str)
    n1, n2 = int(0.8 * len(distinct)), int(0.9 * len(distinct))
    n3 = a.recipe == 'n3'
    tf = TriplesFactory.from_labeled_triples(lab(distinct[:n1]), create_inverse_triples=n3)
    known = lambda ts: [x for x in ts if f'e{x[0]}' in tf.entity_to_id and f'e{x[2]}' in tf.entity_to_id and f'r{x[1]}' in tf.relation_to_id]
    mk = lambda ts: TriplesFactory.from_labeled_triples(lab(known(ts)), entity_to_id=tf.entity_to_id, relation_to_id=tf.relation_to_id,
                                                        create_inverse_triples=n3)
    held = distinct[n1:n2] if a.eval_on == 'val' else distinct[n2:]
    extra = {}
    if n3:      # reciprocal relations, 1-N cross-entropy, N3 regulariser, Adagrad (Lacroix et al., 2018)
        extra = dict(training_loop='lcwa', loss='crossentropy', optimizer='adagrad', optimizer_kwargs=dict(lr=a.lr),
                     regularizer='lp', regularizer_kwargs=dict(p=3.0, weight=a.reg))
    res = pipeline(training=tf, validation=mk(distinct[n1:n2]), testing=mk(held), model=a.model,
                   model_kwargs=dict(embedding_dim=a.dim), training_kwargs=dict(num_epochs=a.epochs, batch_size=a.batch),
                   random_seed=a.seed, device='cuda' if torch.cuda.is_available() else 'cpu', **extra)
    E = res.model.entity_representations[0](indices=None).detach().cpu().numpy()
    R = res.model.relation_representations[0](indices=None).detach().cpu().numpy()
    E, R = E.reshape(len(E), -1), R.reshape(len(R), -1)[:tf.num_relations if not n3 else tf.real_num_relations]
    kept = dropped = 0
    for s in (() if a.no_write else SPLITS):
        with h5py.File(os.path.join(root, 'features', f'{a.dataset}_{a.kind}_{s}.h5'), 'w') as f:
            for v, ts in g[s].items():
                ok = known(ts)
                kept += len(ok); dropped += len(ts) - len(ok)
                x = np.stack([np.concatenate([E[tf.entity_to_id[f'e{h}']], R[tf.relation_to_id[f'r{r}']], E[tf.entity_to_id[f'e{t}']]])
                              for h, r, t in ok]) if ok else np.zeros((0, 3 * E.shape[1]), E.dtype)
                f.create_dataset(v, data=x)
    info = {'kind': a.kind, 'model': a.model, 'dim': a.dim, 'mode': a.mode, 'seed': a.seed, 'epochs': a.epochs, 'recipe': a.recipe,
            'lr': a.lr, 'reg': a.reg, 'batch': a.batch, 'eval_on': a.eval_on,
            'training_triples': int(tf.num_triples), 'entities': int(tf.num_entities), 'relations': int(tf.num_relations),
            'rows_kept': kept, 'rows_dropped': dropped, 'dtype': str(E.dtype), 'row_dim': int(3 * E.shape[1]),
            'link_prediction_test': {k: float(res.get_metric(k)) for k in ('mrr', 'hits@1', 'hits@3', 'hits@10')}}
    json.dump(info, open(os.path.join(root, 'graph', f'embed_{a.kind}.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['recover', 'embed'])
    p.add_argument('--data', required=True)
    p.add_argument('--dataset', default='MSVD', choices=['MSVD', 'MSRVTT'])
    p.add_argument('--source', default='complex', help='h5 kind the graph is recovered from')
    p.add_argument('--model', default='ComplEx')
    p.add_argument('--dim', type=int, default=100)
    p.add_argument('--mode', default='transductive', choices=['transductive', 'inductive'])
    p.add_argument('--kind', default='complex100new')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--seed', type=int, default=1910)
    p.add_argument('--recipe', default='default', choices=['default', 'n3'], help='default: PyKEEN defaults as in the original script; '
                   'n3: reciprocal relations, 1-N cross-entropy, N3 regulariser, Adagrad')
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--reg', type=float, default=0.05)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--eval_on', default='test', choices=['val', 'test'], help='held-out part reported as link prediction')
    p.add_argument('--no_write', action='store_true', help='only train and report link prediction')
    a = p.parse_args()
    recover(a) if a.cmd == 'recover' else embed(a)
