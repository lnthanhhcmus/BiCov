"""BiCoV, Round-1: a corpus knowledge graph built from the TRAINING captions, and per-video sub-graphs retrieved by visual similarity.

Motivation: the triples of the submitted version are extracted from BLIP-2 captions of the video's own frames, so they repeat what
the BLIP-2 appearance features already hold. Here the triples of a video come from the human captions of the most similar TRAINING
videos, which is knowledge the frozen visual features do not carry.

No label leakage:
  * triples are extracted from captions of training videos only,
  * a training video never retrieves itself (its own captions are its targets),
  * validation and test videos retrieve from the training videos only,
  * the knowledge-graph embedding is trained on the training-corpus graph only,
  * k (neighbours) and n (triples kept) are chosen on the validation split.

  python retrieval_kg.py build --data D --dataset MSVD --k 5 --n 30 --sim visual+text
      -> D/MSVD/graph/triples_rkg.json   {train|val|test: {video: [[h, r, t], ...]}, corpus: {train video: its own triples}}
         D/MSVD/graph/rkg_symbols.json   entity and relation strings
         D/MSVD/graph/rkg_stats.json     graph statistics and retrieval quality on the validation and test splits
  python retrieval_kg.py embed --data D --dataset MSVD --kind rkgcx --dim 100 --reg 0.01
      -> D/MSVD/features/MSVD_rkgcx_{train,val,test}.h5     (use with  run.py --rel rkgcx)

Triple extraction is rule based (spaCy dependency parse), no language model is called:
  (subject, verb, object)            a man is slicing a tomato        -> (man, slice, tomato)
  (subject, verb_prep, object)       a man is slicing with a knife    -> (man, slice_with, knife)
  (subject, act, verb)               always, so intransitive actions are kept: a dog is running -> (dog, act, run)
"""
import argparse, json, os, re
from collections import Counter, defaultdict
import numpy as np
import h5py

SPLITS = ('train', 'val', 'test')
FILES = {'MSVD': ('MSVD.json', '{}_list.txt'), 'MSRVTT': ('MSR-VTT.json', '{}_list_full.txt')}


def load_caps(root, ds):
    cap_file, pat = FILES[ds]
    if not os.path.exists(os.path.join(root, cap_file)):
        cap_file = [f for f in os.listdir(root) if f.endswith('.json')][0]
    ann = json.load(open(os.path.join(root, cap_file), encoding='utf-8'))['annotations']
    vids = {s: [l.strip() for l in open(os.path.join(root, pat.format(s))) if l.strip()] for s in SPLITS}
    caps = defaultdict(list)
    for x in ann:
        caps[x['image_id']].append(re.sub(r'\s+', ' ', x['caption']).strip())
    return vids, caps


def head_noun(tok):
    return tok.lemma_.lower() if tok.pos_ in ('NOUN', 'PROPN', 'PRON', 'NUM') and tok.lemma_.isalpha() else None


def triples_of(doc):
    out = []
    for v in doc:
        if v.pos_ not in ('VERB', 'AUX') or not v.lemma_.isalpha():
            continue
        subj = [c for c in v.children if c.dep_ in ('nsubj', 'nsubjpass')]
        if not subj and v.dep_ in ('conj', 'xcomp', 'advcl') and v.head.pos_ in ('VERB', 'AUX'):      # shared subject
            subj = [c for c in v.head.children if c.dep_ in ('nsubj', 'nsubjpass')]
        if not subj:
            continue
        s = head_noun(subj[0])
        vl = v.lemma_.lower()
        if s is None:
            continue
        if vl != 'be':
            out.append((s, 'act', vl))
        for c in v.children:
            if c.dep_ in ('dobj', 'attr', 'dative'):
                o = head_noun(c)
                if o:
                    out.append((s, vl, o))
            elif c.dep_ == 'prep':
                for g in c.children:
                    if g.dep_ == 'pobj':
                        o = head_noun(g)
                        if o:
                            out.append((s, f'{vl}_{c.lemma_.lower()}', o))
    return out


def extract(caps, vids, n_process=2):
    import spacy
    nlp = spacy.load('en_core_web_sm', disable=['ner'])
    owner, texts = [], []
    for v in vids:
        for c in caps[v]:
            owner.append(v); texts.append(c)
    per = defaultdict(Counter)
    for v, doc in zip(owner, nlp.pipe(texts, batch_size=512, n_process=n_process)):
        for t in set(triples_of(doc)):
            per[v][t] += 1
    return per


def video_vec(root, ds, vids, kind):
    out = {}
    for s in SPLITS:
        with h5py.File(os.path.join(root, 'features', f'{ds}_{kind}_{s}.h5'), 'r') as f:
            x = np.stack([f[v][:].reshape(-1, f[v].shape[-1]).mean(0) for v in vids[s]]).astype(np.float32)
        out[s] = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    return out


def similarity(root, ds, vids, caps, kinds):
    """{split: (videos of the split) x (training videos)}: sum over the kinds of the per-query z-scored similarity.
    visual / motion / irv2 ...: cosine of the frame-mean feature.
    text: TF-IDF cosine between the BLIP-2 frame captions of the query video (stored in the 'text' h5, available for every video
          at test time) and the human captions of each training video."""
    z = lambda m: (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-8)
    tot = {s: 0.0 for s in SPLITS}
    for kind in kinds:
        if kind == 'text':
            from sklearn.feature_extraction.text import TfidfVectorizer
            tf = TfidfVectorizer(stop_words='english', sublinear_tf=True, ngram_range=(1, 2), min_df=2)
            G = tf.fit_transform([' '.join(caps[v]) for v in vids['train']])
            for s in SPLITS:
                with h5py.File(os.path.join(root, 'features', f'{ds}_text_{s}.h5'), 'r') as f:
                    q = [' '.join(x.decode('utf-8') if isinstance(x, bytes) else x for x in f[v][:].flatten()) for v in vids[s]]
                tot[s] = tot[s] + z(np.asarray((tf.transform(q) @ G.T).todense(), dtype=np.float32))
        else:
            vec = video_vec(root, ds, vids, kind)
            for s in SPLITS:
                tot[s] = tot[s] + z(vec[s] @ vec['train'].T)
    return tot


def retrieve(sim, vids, own, n_caps, k, n):
    """Top-n triples of every video: score = sum over the k nearest training videos of the share of their captions holding the triple."""
    out, nbrs = {}, {}
    for s in SPLITS:
        m = np.array(sim[s], dtype=np.float32)
        if s == 'train':
            np.fill_diagonal(m, -np.inf)                        # a training video never retrieves itself
        idx = np.argpartition(-m, k, axis=1)[:, :k]
        idx = np.take_along_axis(idx, np.argsort(-np.take_along_axis(m, idx, 1), 1), 1)
        out[s], nbrs[s] = {}, {}
        for i, v in enumerate(vids[s]):
            sc = Counter()
            for j in idx[i]:
                u = vids['train'][j]
                for t, c in own[u].items():
                    sc[t] += c / n_caps[u]
            out[s][v] = [t for t, _ in sc.most_common(n)]
            nbrs[s][v] = [vids['train'][j] for j in idx[i]]
    return out, nbrs


def quality(ret, gold, vids):
    """How well the retrieved triples and their words agree with what the annotators of the video itself wrote (never used as input)."""
    p, r, wr = [], [], []
    for v in vids:
        g = set(gold[v]); got = ret[v]
        if not g:
            continue
        gw = {w for h, rel, t in g for w in (h, t)}
        rw = {w for h, rel, t in got for w in (h, t)}
        p.append(np.mean([t in g for t in got]) if got else 0.0)
        r.append(len(g & set(got)) / len(g))
        wr.append(len(gw & rw) / len(gw))
    return {'triple_precision': float(np.mean(p)), 'triple_recall': float(np.mean(r)), 'word_recall': float(np.mean(wr)), 'videos': len(p)}


def build(a):
    root = os.path.join(a.data, a.dataset)
    vids, caps = load_caps(root, a.dataset)
    cache = os.path.join(root, 'graph', 'rkg_extracted.json')
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if os.path.exists(cache):
        raw = json.load(open(cache))
        per = {v: Counter({tuple(t): c for t, c in x}) for v, x in raw.items()}
    else:
        per = extract(caps, [v for s in SPLITS for v in vids[s]], a.n_process)
        json.dump({v: [[list(t), c] for t, c in x.items()] for v, x in per.items()}, open(cache, 'w'))
    per = defaultdict(Counter, per)
    # corpus graph: triples written by at least --min_caps annotators of a training video
    own = {v: Counter({t: c for t, c in per[v].items() if c >= a.min_caps}) for v in vids['train']}
    n_caps = {v: max(len(caps[v]), 1) for v in vids['train']}
    sim = similarity(root, a.dataset, vids, caps, a.sim.split('+'))
    gold = {v: list(per[v]) for s in SPLITS for v in vids[s]}       # for the quality report only, never written to the features
    if a.sweep:
        for k in (3, 5, 10, 20):
            for n in (15, 30):
                ret, _ = retrieve(sim, vids, own, n_caps, k, n)
                print(json.dumps({'k': k, 'n': n, 'train': quality(ret['train'], gold, vids['train']), 'val': quality(ret['val'], gold, vids['val'])}), flush=True)
        return
    ret, nbrs = retrieve(sim, vids, own, n_caps, a.k, a.n)
    ents = sorted({w for x in own.values() for h, r, t in x for w in (h, t)}); rels = sorted({r for x in own.values() for h, r, t in x})
    e2i, r2i = {e: i for i, e in enumerate(ents)}, {r: i for i, r in enumerate(rels)}
    enc = lambda ts: [[e2i[h], r2i[r], e2i[t]] for h, r, t in ts]
    g = {s: {v: enc(ret[s][v]) for v in vids[s]} for s in SPLITS}
    g['corpus'] = {v: enc(list(own[v])) for v in vids['train']}
    json.dump(g, open(os.path.join(root, 'graph', f'triples_{a.name}.json'), 'w'))
    json.dump({'entities': ents, 'relations': rels, 'neighbours': nbrs}, open(os.path.join(root, 'graph', f'{a.name}_symbols.json'), 'w'))
    distinct = {t for x in own.values() for t in x}
    st = {'name': a.name, 'k': a.k, 'n': a.n, 'min_caps': a.min_caps, 'similarity': a.sim, 'entities': len(ents), 'relations': len(rels),
          'distinct_triples': len(distinct), 'triples_per_training_video_mean': float(np.mean([len(x) for x in own.values()])),
          'retrieved_per_video_mean': {s: float(np.mean([len(x) for x in ret[s].values()])) for s in SPLITS},
          'quality': {s: quality(ret[s], gold, vids[s]) for s in SPLITS}}
    json.dump(st, open(os.path.join(root, 'graph', f'{a.name}_stats.json'), 'w'), indent=1)
    print(json.dumps(st, indent=1))


def embed(a):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch, kge_n3
    root = os.path.join(a.data, a.dataset)
    g = json.load(open(os.path.join(root, 'graph', f'triples_{a.name}.json')))
    kge_n3.MODEL = a.model
    tr, va, te, e2i, r2i = kge_n3.split_triples({'train': g['corpus']}, 'inductive', a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    E, R, m = kge_n3.train(tr, va, te, len(e2i), len(r2i), a.dim, a.reg, a.lr, a.epochs, a.batch, a.seed, dev)
    E, R = E.cpu().numpy(), R.cpu().numpy()[:len(r2i)]
    if a.model == 'complex':
        cx = lambda x: (x[:, :a.dim] + 1j * x[:, a.dim:]).astype(np.complex64)
        E, R = cx(E), cx(R)
    kept = dropped = 0
    for s in SPLITS:
        with h5py.File(os.path.join(root, 'features', f'{a.dataset}_{a.kind}_{s}.h5'), 'w') as f:
            for v, ts in g[s].items():
                ok = [x for x in ts if x[0] in e2i and x[2] in e2i and x[1] in r2i]
                kept += len(ok); dropped += len(ts) - len(ok)
                x = np.stack([np.concatenate([E[e2i[h]], R[r2i[r]], E[e2i[t]]]) for h, r, t in ok]) if ok else np.zeros((0, 3 * E.shape[1]), E.dtype)
                f.create_dataset(v, data=x)
    info = {'kind': a.kind, 'graph': a.name, 'model': a.model + '-N3', 'dim': a.dim, 'reg': a.reg, 'lr': a.lr, 'epochs': a.epochs, 'batch': a.batch,
            'seed': a.seed, 'training_triples': len(tr), 'entities': len(e2i), 'relations': len(r2i), 'rows_kept': kept, 'rows_dropped': dropped,
            'link_prediction': m}
    json.dump(info, open(os.path.join(root, 'graph', f'embed_{a.kind}.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['build', 'embed'])
    p.add_argument('--data', required=True); p.add_argument('--dataset', default='MSVD', choices=['MSVD', 'MSRVTT'])
    p.add_argument('--name', default='rkg'); p.add_argument('--k', type=int, default=5); p.add_argument('--n', type=int, default=30)
    p.add_argument('--min_caps', type=int, default=1, help='a triple enters the corpus graph when at least this many captions of the video hold it')
    p.add_argument('--sim', default='visual+text', help="similarity keys joined by '+': h5 kinds (frame-mean cosine) and/or text (TF-IDF of BLIP-2 frame captions against training captions)")
    p.add_argument('--sweep', action='store_true', help='print retrieval quality on train and val for a grid of k and n, write nothing')
    p.add_argument('--n_process', type=int, default=2)
    p.add_argument('--kind', default='rkgcx'); p.add_argument('--model', default='complex', choices=['complex', 'distmult', 'transe'])
    p.add_argument('--dim', type=int, default=100); p.add_argument('--reg', type=float, default=0.01); p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--epochs', type=int, default=200); p.add_argument('--batch', type=int, default=1000); p.add_argument('--seed', type=int, default=1910)
    a = p.parse_args()
    build(a) if a.cmd == 'build' else embed(a)
