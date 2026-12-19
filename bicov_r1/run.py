"""BiCoV, Round-1 experiments: train and evaluate one configuration.

One call = one run. Everything a run produces goes to  <out>/<tag>/ :
  metrics.json   configuration, losses per epoch, validation CIDEr per epoch, test scores
  preds_test.json, cider_per_video.json   (for significance tests)
  best.pt        (only with --save_ckpt)

Evaluation protocols (both are always computed on the test split):
  standard : references are the raw test captions, references and outputs go through the
             coco-caption PTB tokenizer, <UNK> is removed from outputs.
  legacy   : the protocol of the original code (references mapped through the model vocabulary).
Model selection: the epoch with the best validation CIDEr (standard protocol). The scores of
the last epoch are stored as well.

Example:
  python run.py --data /data/BTKG/data --dataset MSVD --seed 1 --tag msvd_full_s1
"""
import argparse, json, os, random, re, sys, time, copy, subprocess, tempfile
from collections import Counter, defaultdict
import numpy as np
import h5py
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import models.abd_transformer as abd
from models.abd_transformer import ABDTransformer, pad_mask, Encoder, EncoderLayerNoAttention
from models.label_smoothing import LabelSmoothing

FILES = {'MSVD': ('MSVD.json', '{}_list.txt'), 'MSRVTT': ('MSRVTT.json', '{}_list_full.txt')}
SPLITS = ('train', 'val', 'test')


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='folder that holds MSVD/ and MSRVTT/')
    p.add_argument('--dataset', default='MSVD', choices=['MSVD', 'MSRVTT'])
    p.add_argument('--out', default='runs')
    p.add_argument('--tag', required=True)
    p.add_argument('--seed', type=int, default=1)
    # knowledge branch
    p.add_argument('--rel', default='complex', help="h5 kind: complex, relation (TransE), none, or another file kind; 'a+b' joins two kinds")
    p.add_argument('--vis', default='visual', help="h5 kind of the appearance features: visual (BLIP-2, 256-d) or irv2 (Inception-ResNet-V2, 1536-d)")
    p.add_argument('--c2r', default='abs', choices=['abs', 'real', 'realimag', 'absphase'])
    p.add_argument('--rel_ft', action='store_true',
                   help='fine-tune the knowledge-graph embeddings jointly with the captioner (they start from the pretrained values)')
    p.add_argument('--fusion', default='add', choices=['add', 'meanpool', 'concat'])
    p.add_argument('--rel_backward', action='store_true', help='also feed relational features to the backward pathway')
    p.add_argument('--max_triples', type=int, default=30)
    # decoder
    p.add_argument('--decoder', default='bi', choices=['bi', 'fwd'])
    p.add_argument('--lam', type=float, default=0.6)
    p.add_argument('--beam', type=int, default=3)
    p.add_argument('--r2l_memory', default='last', choices=['last', 'best'],
                   help='backward states given to the forward decoder at test time: last = original code, best = best finished backward caption')
    # data
    p.add_argument('--frames', type=int, default=30)
    p.add_argument('--vocab', default='gt', choices=['gt', 'legacy'])
    p.add_argument('--min_count', type=int, default=1)
    p.add_argument('--pe', default='position', choices=['position', 'legacy'])
    # optimisation (values of the original configuration)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--smoothing', type=float, default=0.15)
    p.add_argument('--clip', type=float, default=5.0)
    # extras evaluated on the test split with the selected checkpoint
    p.add_argument('--extra_beams', default='', help='e.g. 1,5')
    p.add_argument('--extra_noise', default='', help='percent of triples replaced, e.g. 10,30,50,100')
    p.add_argument('--extra_shuffle', type=int, default=0, help='number of random triple orders')
    p.add_argument('--extra_r2l', action='store_true', help='also score val and test with the other --r2l_memory mode')
    p.add_argument('--save_ckpt', action='store_true')
    p.add_argument('--eval_ckpt', default='', help='checkpoint of the original code (.pth): no training, test scores only; '
                                                   'use with --vocab legacy --pe legacy')
    p.add_argument('--limit', type=int, default=0, help='debug: keep only this many videos per split')
    p.add_argument('--no_java', action='store_true', help='debug: skip PTB tokenizer and METEOR')
    return p.parse_args()


# ------------------------------------------------------------------------------------------ data
def transform(caption):
    caption = caption.encode('ascii', 'ignore').decode('ascii').lower()
    return re.sub(r'[^\w\s]', '', caption).split()


class Vocab:
    def __init__(self, captions, min_count=1):
        freq = Counter(w for c in captions for w in transform(c))
        words = [w for w, n in freq.most_common() if n >= min_count]
        self.itos = ['<PAD>', '<SOS>', '<EOS>', '<UNK>'] + words
        self.word2idx = {w: i for i, w in enumerate(self.itos)}
        self.idx2word = dict(enumerate(self.itos))

    def __len__(self):
        return len(self.itos)

    def encode(self, caption, max_len):
        ids = [1] + [self.word2idx.get(w, 3) for w in transform(caption)]
        ids = ids[:max_len - 1] + [2]
        return ids + [0] * (max_len - len(ids))


def load_h5(path):
    with h5py.File(path, 'r') as f:
        return {k: f[k][:] for k in f.keys()}


def fit(a, n, dim):
    """Zero-pad to n rows, or sample n rows uniformly when there are more (as in the original loader)."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, dim) if len(a) else np.zeros((0, dim), np.float32)
    if len(a) > n:
        a = a[np.linspace(0, len(a) - 1, n, dtype=int)]
    out = np.zeros((n, dim), np.float32)
    out[:len(a)] = a
    return out


def to_real(a, mode):
    if not np.iscomplexobj(a):
        return a
    if mode == 'abs':
        return np.abs(a)
    if mode == 'real':
        return a.real
    if mode == 'realimag':
        return np.concatenate([a.real, a.imag], axis=-1)
    return np.concatenate([np.abs(a), np.angle(a)], axis=-1)


class Data:
    def __init__(self, a, device):
        root = os.path.join(a.data, a.dataset)
        cap_file, list_pat = FILES[a.dataset]
        if not os.path.exists(os.path.join(root, cap_file)):          # the BTKG folder names it MSR-VTT.json
            cap_file = [f for f in os.listdir(root) if f.endswith('.json')][0]
        ann = json.load(open(os.path.join(root, cap_file), encoding='utf-8'))['annotations']
        self.vids, self.caps = {}, {}
        for s in SPLITS:
            v = [l.strip() for l in open(os.path.join(root, list_pat.format(s))) if l.strip()]
            self.vids[s] = v[:a.limit] if a.limit else v
        where = {v: s for s in SPLITS for v in self.vids[s]}
        for s in SPLITS:
            self.caps[s] = defaultdict(list)
        for x in ann:
            if x['image_id'] in where:
                self.caps[where[x['image_id']]][x['image_id']].append(x['caption'])
        feat = lambda kind, s: load_h5(os.path.join(root, 'features', f'{a.dataset}_{kind}_{s}.h5'))
        if a.vocab == 'gt':
            words = [c for v in self.vids['train'] for c in self.caps['train'][v]]
        else:                                                           # original behaviour: pseudo-captions of all splits
            words = []
            for s in SPLITS:
                for k, d in feat('text', s).items():
                    words += sorted(set(x.decode('utf-8') if isinstance(x, bytes) else x for x in d.flatten()))
        self.vocab = Vocab(words, a.min_count)
        self.L = 30
        self.x = {}
        rng = np.random.RandomState(a.seed)
        kinds = a.rel.split('+') if a.rel != 'none' else []             # 'a+b': rows of two graphs side by side (one projection each)
        ft = a.rel_ft and len(kinds) == 1
        ent, reln, ent_rows, rel_rows = {}, {}, [], []                  # --rel_ft: embedding tables rebuilt from the stored rows

        def to_idx(r):                                                  # (n, 3d) complex rows -> (n, 3) indices, 0 is padding
            d = r.shape[1] // 3
            out = np.zeros((len(r), 3), np.int64)
            for i, row in enumerate(r):
                for j, (tab, rows) in enumerate(((ent, ent_rows), (reln, rel_rows), (ent, ent_rows))):
                    v = np.ascontiguousarray(row[j * d:(j + 1) * d])
                    k = v.tobytes()
                    if k not in tab:
                        tab[k] = len(tab) + 1
                        rows.append(v)
                    out[i, j] = tab[k]
            return out
        d_kind = [None] * len(kinds)
        for s in SPLITS:
            V, M = feat(a.vis, s), feat('motion', s)
            Rs = [feat(k, s) for k in kinds]
            vis, mot, rel = [], [], []
            for v in self.vids[s]:
                fv, fm = V[v], M[v]
                if a.frames < 30 and len(fv) > a.frames:
                    idx = np.linspace(0, len(fv) - 1, a.frames, dtype=int)
                    fv, fm = fv[idx], fm[idx]
                vis.append(fit(fv, 30, fv.shape[-1]))
                mot.append(fit(fm, 30, fm.shape[-1]))
                row = []
                for i, R in enumerate(Rs):
                    r = R.get(v, np.zeros((0, 0)))
                    if ft:
                        r = to_idx(r).astype(np.float32) if r.ndim == 2 and len(r) else np.zeros((0, 3), np.float32)
                    else:
                        r = to_real(r, a.c2r) if r.ndim == 2 and len(r) else np.zeros((0, 1), np.float32)
                    if d_kind[i] is None and r.shape[0]:
                        d_kind[i] = r.shape[1]
                    row.append(r[:a.max_triples])
                rel.append(row)
            self.x[s] = [vis, mot, rel]
        d_kind = [d or 300 for d in d_kind] or [300]
        self.d_rel = sum(d_kind)
        self.ft_tables = None
        if ft:
            d = ent_rows[0].shape[0]
            cat = lambda rows: np.concatenate([np.zeros((1, 2 * d), np.float32), np.stack([np.concatenate([x.real, x.imag]) for x in rows]).astype(np.float32)])
            self.ft_tables = (cat(ent_rows), cat(rel_rows))            # row 0 is the padding row
            self.d_rel = 3 * d
        for s in SPLITS:
            vis, mot, rel = self.x[s]
            rel = [np.concatenate([fit(r, 30, d) for r, d in zip(row, d_kind)], -1) if row else np.zeros((30, self.d_rel), np.float32) for row in rel]
            self.x[s] = [torch.tensor(np.stack(z)).to(device) for z in (vis, mot, rel)]
        self.d_feat = [self.x['train'][0].shape[-1], self.x['train'][1].shape[-1], self.d_rel]
        # training pairs: every caption with a reversed caption of the same video, shuffled as in the original code
        pyr = random.Random(a.seed)
        self.pairs = {}
        for s in ('train', 'val'):
            vi, l2r, r2l = [], [], []
            for i, v in enumerate(self.vids[s]):
                caps = self.caps[s][v]
                rev = [' '.join(reversed(c.split())) for c in caps]
                pyr.shuffle(rev)
                for c, r in zip(caps, rev):
                    vi.append(i)
                    l2r.append(self.vocab.encode(c, self.L))
                    r2l.append(self.vocab.encode(r, self.L))
            self.pairs[s] = (torch.tensor(vi).to(device), torch.tensor(l2r).to(device), torch.tensor(r2l).to(device))

    def batch(self, s, idx):
        vi, l2r, r2l = self.pairs[s]
        v = vi[idx]
        return tuple(x[v] for x in self.x[s]), l2r[idx], r2l[idx]


# ------------------------------------------------------------------------------------------ model
class BiCoV(ABDTransformer):
    """The original model with switches for the ablations asked by the reviewers."""

    def __init__(self, vocab, d_feat, a, device):
        super().__init__(vocab, d_feat, 512, 2048, 8, 4, 0.1, 'three', device, 128)
        self.a = a
        self._rel_mask = None
        self.r2l_mode = a.r2l_memory
        self.ft = getattr(a, '_ft_tables', None) is not None
        if self.ft:                                                     # trainable copies of the pretrained ComplEx tables (real | imaginary)
            self.kg_ent = nn.Parameter(torch.tensor(a._ft_tables[0]))
            self.kg_rel = nn.Parameter(torch.tensor(a._ft_tables[1]))

    def _rows(self, idx):
        """(B, N, 3) triple indices -> (B, N, 3d) modulus of [e_h | w_r | e_t], as in the frozen setting."""
        idx = idx.long()
        d = self.kg_ent.size(1) // 2
        parts = (self.kg_ent[idx[..., 0]], self.kg_rel[idx[..., 1]], self.kg_ent[idx[..., 2]])
        rows = torch.cat([torch.sqrt(p[..., :d] ** 2 + p[..., d:] ** 2 + 1e-12) for p in parts], -1)
        return rows * (idx[..., :1] > 0).float()                        # padding rows stay zero

    def _rel(self, src, src_mask):
        x3 = self.relation_src_embed(self._rows(src[2]) if self.ft else src[2])
        return self.encoder_no_attention(x3, src_mask[2])

    def encode(self, src, src_mask, feature_mode_two=False):
        a = self.a
        if feature_mode_two:                                            # backward pathway
            x = self.encoder_big(self.pos_embed(self.visual_src_embed(src[0])), src_mask[0]) \
                + self.encoder_big(self.pos_embed(self.motion_src_embed(src[1])), src_mask[1])
            if a.rel_backward and a.rel != 'none':
                x = x + self._rel(src, src_mask)
            return x
        x = self.encoder(self.pos_embed(self.visual_src_embed(src[0])), src_mask[0]) \
            + self.encoder(self.pos_embed(self.motion_src_embed(src[1])), src_mask[1])
        if a.rel == 'none':
            return x
        x3 = self._rel(src, src_mask)
        m = src_mask[2].squeeze(1).unsqueeze(-1).float()               # (B, N, 1): 1 where a triple is present
        if a.fusion == 'add':
            return x + x3
        if a.fusion == 'meanpool':
            mean = (x3 * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1.0)
            return x + mean
        self._rel_mask = src_mask[2]                                    # concat: decoder attends to frames and triples
        return torch.cat([x, x3], dim=1)

    def l2r_decode(self, trg, memory, src_mask, trg_mask, r2l_memory, r2l_trg_mask):
        if self.a.fusion == 'concat' and self.a.rel != 'none' and memory.size(1) != src_mask.size(-1):
            rm = self._rel_mask
            if rm.size(0) != src_mask.size(0):                          # beam search runs one video at a time
                rm = rm.expand(src_mask.size(0), -1, -1)
            src_mask = torch.cat([src_mask, rm], dim=-1)
        if self.a.decoder == 'fwd':
            r2l_memory = None
        return super().l2r_decode(trg, memory, src_mask, trg_mask, r2l_memory, r2l_trg_mask)

    def forward(self, src, r2l_trg, trg, mask):
        src_mask, r2l_pad_mask, r2l_trg_mask, trg_mask = mask
        enc_src_mask, dec_src_mask = src_mask
        enc = self.encode(src, enc_src_mask)
        if self.a.decoder == 'fwd':
            out = self.l2r_decode(trg, enc, dec_src_mask, trg_mask, None, None)
            return None, self.generator(out)
        r2l_enc = self.encode(src, enc_src_mask, feature_mode_two=True)
        r2l_out = self.r2l_decode(r2l_trg, r2l_enc, dec_src_mask, r2l_trg_mask)
        out = self.l2r_decode(trg, enc, dec_src_mask, trg_mask, r2l_out, r2l_pad_mask)
        return self.generator(r2l_out), self.generator(out)

    def r2l_beam_search_decode(self, batch_size, src, src_mask, model_encodings, beam_size, max_len):
        if self.a.decoder == 'fwd':                                     # no backward decoder: a dummy memory that is ignored
            return torch.zeros(batch_size, 1, 512, device=self.device), None
        out, hyps = super().r2l_beam_search_decode(batch_size, src, src_mask, model_encodings, beam_size, max_len)
        # 'last' (original code): the forward decoder attends to the states of whichever backward hypothesis was still open
        # at the last search step. 'best': to the states of the best finished backward caption, as in training, where the
        # backward memory is the teacher-forced pass over one whole reversed caption.
        if self.r2l_mode == 'best' and batch_size == 1 and hyps and hyps[0]:
            w2i = self.vocab.word2idx
            ids = [w2i['<SOS>']] + [w2i.get(w, w2i['<UNK>']) for w in hyps[0][0].value] + [w2i['<EOS>']]
            y = torch.tensor([ids], device=self.device)
            out = self.r2l_decode(y, model_encodings, src_mask, abd.subsequent_mask(y.size(1)).to(self.device))
        return out, hyps


# ------------------------------------------------------------------------------------------ scoring
def ptb(d, jar_dir):
    """coco-caption PTB tokenizer on {id: [sentences]} (same options as pycocoevalcap)."""
    punct = ["''", "'", "``", "`", "-LRB-", "-RRB-", "-LCB-", "-RCB-", ".", "?", "!", ",", ":", "-", "--", "...", ";"]
    keys = [k for k, v in d.items() for _ in v]
    # every control or line-break character must go: Java reads \r, \x85, \u2028 as line ends, which shifts the references
    text = '\n'.join(' '.join(re.sub(r'[\x00-\x1f\x7f\x85\u2028\u2029]', ' ', s).split()) for k, v in d.items() for s in v)
    with tempfile.NamedTemporaryFile('w', delete=False, dir=jar_dir, encoding='utf-8') as f:
        f.write(text)
        name = f.name
    try:
        out = subprocess.run(['java', '-cp', 'stanford-corenlp-3.4.1.jar', 'edu.stanford.nlp.process.PTBTokenizer',
                              '-preserveLines', '-lowerCase', os.path.basename(name)],
                             cwd=jar_dir, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout.decode('utf-8')
    finally:
        os.remove(name)
    lines = out.split('\n')
    if lines and lines[-1] == '':
        lines = lines[:-1]
    assert len(lines) == len(keys), f'PTB tokenizer returned {len(lines)} lines for {len(keys)} sentences'
    res = defaultdict(list)
    for k, line in zip(keys, lines):
        res[k].append(' '.join(w for w in line.rstrip().split(' ') if w not in punct))
    return dict(res)


def score(refs, hyps, java=True):
    """refs {id: [str]}, hyps {id: [str]} -> scores dict and per-video CIDEr."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider
    out = {}
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        b, _ = Bleu(4).compute_score(refs, hyps)
    out['Bleu_4'] = b[3]
    out['ROUGE_L'], _ = Rouge().compute_score(refs, hyps)
    out['CIDEr'], per = Cider().compute_score(refs, hyps)
    if java:
        from pycocoevalcap.meteor.meteor import Meteor
        m = Meteor()
        out['METEOR'], _ = m.compute_score(refs, hyps)
        try:
            m.meteor_p.kill()
        except Exception:
            pass
    return {k: float(v) for k, v in out.items()}, [float(x) for x in per]


def evaluate(model, data, split, a, beam=None, rel_override=None, both=True, meteor=True):
    model.eval()
    vis, mot, rel = data.x[split]
    if rel_override is not None:
        rel = rel_override
    preds = {}
    with torch.no_grad():
        for i, v in enumerate(data.vids[split]):
            src = (vis[i:i + 1], mot[i:i + 1], rel[i:i + 1])
            _, hyp = model.beam_search_decode(src, beam or a.beam, data.L)
            preds[v] = ' '.join(hyp[0][0].value)
    ids = {v: i for i, v in enumerate(data.vids[split])}
    res = {}
    # standard protocol
    refs = {ids[v]: data.caps[split][v] for v in data.vids[split]}
    hyps = {ids[v]: [' '.join(w for w in preds[v].split() if w != '<UNK>') or 'zzz'] for v in data.vids[split]}
    if not a.no_java:
        import pycocoevalcap
        jar = os.path.join(list(pycocoevalcap.__path__)[0], 'tokenizer')
        refs, hyps = ptb(refs, jar), ptb(hyps, jar)
    else:
        refs = {k: [' '.join(transform(c)) for c in v] for k, v in refs.items()}
    res['standard'], per = score(refs, hyps, java=meteor and not a.no_java)
    if both:                                                            # protocol of the original code
        enc = lambda c: ' '.join(data.vocab.idx2word[t] for t in data.vocab.encode(c, data.L)[1:] if t not in (0, 2))
        refs_l = {ids[v]: [enc(c) for c in data.caps[split][v]] for v in data.vids[split]}
        hyps_l = {ids[v]: [preds[v]] for v in data.vids[split]}
        res['legacy'], _ = score(refs_l, hyps_l, java=not a.no_java)
    return res, preds, {v: per[ids[v]] for v in data.vids[split]}


# ------------------------------------------------------------------------------------------ main
def main():
    a = get_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    abd.DEVICE, abd.PE_MODE = device, a.pe
    out_dir = os.path.join(a.out, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    done = os.path.join(out_dir, 'metrics.json')
    if os.path.exists(done) and json.load(open(done)).get('finished'):
        print('already finished:', a.tag); return
    t0 = time.time()
    data = Data(a, device)
    a._ft_tables = data.ft_tables
    model = BiCoV(data.vocab, data.d_feat, a, device).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'{a.tag}: vocab {len(data.vocab)}, d_feat {data.d_feat}, parameters {n_par / 1e6:.1f}M, '
          f'train pairs {len(data.pairs["train"][0])}, device {device}', flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    crit = LabelSmoothing(len(data.vocab), 0, a.smoothing)
    V = len(data.vocab)

    def loss_of(split, idx):
        feats, l2r, r2l = data.batch(split, idx)
        mask = pad_mask(feats, r2l[:, :-1], l2r[:, :-1], 0)
        r2l_pred, l2r_pred = model(feats, r2l[:, :-1], l2r[:, :-1], mask)
        y = l2r[:, 1:]
        l_f = crit(l2r_pred.reshape(-1, V), y.reshape(-1)) / (y != 0).sum()
        if r2l_pred is None:
            return l_f
        yb = r2l[:, 1:]
        l_b = crit(r2l_pred.reshape(-1, V), yb.reshape(-1)) / (yb != 0).sum()
        return a.lam * l_f + (1 - a.lam) * l_b

    log = {'config': {k: v for k, v in vars(a).items() if not k.startswith('_')}, 'parameters': n_par, 'vocab': len(data.vocab), 'epochs': []}
    if a.eval_ckpt:                                                     # re-score a checkpoint of the original code
        sd = torch.load(a.eval_ckpt, map_location=device)
        model.load_state_dict(sd.get('model_state_dict', sd))
        res, preds, per = evaluate(model, data, 'test', a)
        log['test'] = res
        json.dump(preds, open(os.path.join(out_dir, 'preds_test.json'), 'w'), indent=0)
        json.dump(per, open(os.path.join(out_dir, 'cider_per_video.json'), 'w'))
        print(f'{a.tag} TEST (checkpoint): ' + json.dumps({k: {m: round(100 * x, 2) for m, x in v.items()} for k, v in res.items()}), flush=True)
        log['total_seconds'] = time.time() - t0
        log['finished'] = True
        json.dump(log, open(done, 'w'), indent=1)
        return
    best = (-1.0, -1, None)
    n_tr, n_va = len(data.pairs['train'][0]), len(data.pairs['val'][0])
    g = torch.Generator(device='cpu').manual_seed(a.seed)
    train_seconds = 0.0
    for e in range(a.epochs):
        te = time.time()
        model.train()
        perm = torch.randperm(n_tr, generator=g).to(device)
        tot, nb = 0.0, 0
        for i in range(0, n_tr, a.batch):
            opt.zero_grad()
            loss = loss_of('train', perm[i:i + a.batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            tot += loss.item(); nb += 1
        train_seconds += time.time() - te
        model.eval()
        with torch.no_grad():
            vl = [loss_of('val', torch.arange(i, min(i + 256, n_va), device=device)).item() for i in range(0, n_va, 256)]
        res, _, _ = evaluate(model, data, 'val', a, both=False, meteor=False)
        vc = res['standard']['CIDEr']
        log['epochs'].append({'epoch': e + 1, 'train_loss': tot / nb, 'val_loss': float(np.mean(vl)), 'val_CIDEr': vc,
                              'seconds': time.time() - te})
        print(f'{a.tag} epoch {e + 1}: train {tot / nb:.4f} val {np.mean(vl):.4f} valCIDEr {100 * vc:.2f} ({time.time() - te:.0f}s)', flush=True)
        if vc > best[0]:
            best = (vc, e + 1, copy.deepcopy(model.state_dict()))
        json.dump(log, open(done, 'w'), indent=1)
    log['train_seconds'] = train_seconds
    log['gpu_mem_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == 'cuda' else None
    # last epoch, then the selected epoch
    res_last, preds_last, _ = evaluate(model, data, 'test', a)
    log['test_last_epoch'] = res_last
    json.dump(preds_last, open(os.path.join(out_dir, 'preds_test_last.json'), 'w'), indent=0)
    model.load_state_dict(best[2])
    res, preds, per = evaluate(model, data, 'test', a)
    log['best_val_epoch'], log['test'] = best[1], res
    json.dump(preds, open(os.path.join(out_dir, 'preds_test.json'), 'w'), indent=0)
    json.dump(per, open(os.path.join(out_dir, 'cider_per_video.json'), 'w'))
    print(f'{a.tag} TEST (epoch {best[1]}): ' + json.dumps({k: {m: round(100 * x, 2) for m, x in v.items()} for k, v in res.items()}), flush=True)
    extra = {}
    for b in [int(x) for x in a.extra_beams.split(',') if x]:
        extra[f'beam_{b}'] = evaluate(model, data, 'test', a, beam=b, both=False)[0]['standard']
    if a.extra_r2l and a.decoder == 'bi':
        other = 'best' if a.r2l_memory == 'last' else 'last'
        model.r2l_mode = other
        r_te, _, per_o = evaluate(model, data, 'test', a, both=False)
        extra[f'r2l_{other}'] = {'val': evaluate(model, data, 'val', a, both=False, meteor=False)[0]['standard'], 'test': r_te['standard'],
                                 'val_selected_mode': best[0]}
        json.dump(per_o, open(os.path.join(out_dir, f'cider_per_video_r2l_{other}.json'), 'w'))
        model.r2l_mode = a.r2l_memory
    rel = data.x['test'][2]
    has = (rel.abs().sum(-1) > 0)                                       # (videos, 30): which rows hold a triple
    rs = np.random.RandomState(1000 + a.seed)
    if a.rel != 'none':
        for k in range(a.extra_shuffle):
            r2 = rel.clone()
            for i in range(len(r2)):
                n = int(has[i].sum())
                if n > 1:
                    r2[i, :n] = r2[i, torch.tensor(rs.permutation(n), device=rel.device)]
            extra[f'shuffle_{k}'] = evaluate(model, data, 'test', a, rel_override=r2, both=False)[0]['standard']
        pool = rel[has]                                                 # all triple rows of the test split
        for pct in [int(x) for x in a.extra_noise.split(',') if x]:
            for k in range(3):
                r2 = rel.clone()
                for i in range(len(r2)):
                    n = int(has[i].sum())
                    m = int(round(n * pct / 100))
                    if m:
                        rows = rs.choice(n, m, replace=False)
                        r2[i, torch.tensor(rows, device=rel.device)] = pool[torch.tensor(rs.randint(0, len(pool), m), device=rel.device)]
                extra[f'noise_{pct}_{k}'] = evaluate(model, data, 'test', a, rel_override=r2, both=False)[0]['standard']
    log['extra'] = extra
    if a.save_ckpt:
        torch.save(best[2], os.path.join(out_dir, 'best.pt'))
    log['total_seconds'] = time.time() - t0
    log['finished'] = True
    json.dump(log, open(done, 'w'), indent=1)


if __name__ == '__main__':
    main()
