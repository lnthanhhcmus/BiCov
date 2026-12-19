"""BiCoV, Round-1: Inception-ResNet-V2 appearance features for MSVD.

30 frames sampled uniformly from each clip, ImageNet-pretrained Inception-ResNet-V2 (timm), global-pooled 1536-d vector per frame.
Output: <data>/MSVD/features/MSVD_irv2_{train,val,test}.h5  (video id -> float32 array of shape (30, 1536)),
        <data>/MSVD/graph/irv2_timing.json (seconds per clip, for the offline-cost table).

  python extract_irv2.py --videos /path/to/YouTubeClips --data /path/to/data
Use with:  run.py --vis irv2            (and --rel none for the variant without the knowledge graph)
"""
import argparse, json, os, time
import numpy as np
import h5py
import cv2
import torch

p = argparse.ArgumentParser()
p.add_argument('--videos', required=True)
p.add_argument('--data', required=True)
p.add_argument('--dataset', default='MSVD')
p.add_argument('--frames', type=int, default=30)
p.add_argument('--batch', type=int, default=120)
p.add_argument('--limit', type=int, default=0)
p.add_argument('--no_pretrained', action='store_true', help='random weights, only to test the code path')
a = p.parse_args()

import timm
from timm.data import resolve_data_config
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model = timm.create_model('inception_resnet_v2', pretrained=not a.no_pretrained, num_classes=0).eval().to(dev)
cfg = resolve_data_config({}, model=model)
size = cfg['input_size'][-1]
big = int(round(size / cfg['crop_pct']))
mean = torch.tensor(cfg['mean'], device=dev).view(1, 3, 1, 1)
std = torch.tensor(cfg['std'], device=dev).view(1, 3, 1, 1)
print('config', cfg, flush=True)


def frames_of(path, n):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    if not out:
        return None
    idx = np.linspace(0, len(out) - 1, n).round().astype(int)
    res = []
    for i in idx:
        f = cv2.cvtColor(out[i], cv2.COLOR_BGR2RGB)
        h, w = f.shape[:2]
        s = big / min(h, w)
        f = cv2.resize(f, (max(big, int(round(w * s))), max(big, int(round(h * s)))), interpolation=cv2.INTER_CUBIC)
        h, w = f.shape[:2]
        y, x = (h - size) // 2, (w - size) // 2
        res.append(f[y:y + size, x:x + size])
    return np.stack(res), len(out)


root = os.path.join(a.data, a.dataset)
timing, missing = [], []
t_all = time.time()
for s in ('train', 'val', 'test'):
    vids = [l.strip() for l in open(os.path.join(root, f'{s}_list.txt')) if l.strip()]
    if a.limit:
        vids = vids[:a.limit]
    with h5py.File(os.path.join(root, 'features', f'{a.dataset}_irv2_{s}.h5'), 'w') as out:
        for k, v in enumerate(vids):
            t0 = time.time()
            path = os.path.join(a.videos, v + '.avi')
            fr = frames_of(path, a.frames) if os.path.exists(path) else None
            if fr is None:
                missing.append(v)
                continue
            x = torch.from_numpy(fr[0]).to(dev).permute(0, 3, 1, 2).float().div(255)
            with torch.no_grad():
                feat = torch.cat([model((x[i:i + a.batch] - mean) / std) for i in range(0, len(x), a.batch)]).float().cpu().numpy()
            out.create_dataset(v, data=feat.astype(np.float32))
            timing.append(time.time() - t0)
            if k % 200 == 0:
                print(s, k, len(vids), feat.shape, f'{np.mean(timing):.3f}s per clip', flush=True)
info = {'clips': len(timing), 'missing': missing, 'seconds_per_clip_mean': float(np.mean(timing)), 'total_seconds': time.time() - t_all,
        'frames_per_clip': a.frames, 'feature_dim': 1536, 'device': dev, 'timm_config': {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}}
os.makedirs(os.path.join(root, 'graph'), exist_ok=True)
json.dump(info, open(os.path.join(root, 'graph', 'irv2_timing.json'), 'w'), indent=1)
print('IRV2_DONE', json.dumps({k: v for k, v in info.items() if k != 'missing'}), 'missing', len(missing), flush=True)
