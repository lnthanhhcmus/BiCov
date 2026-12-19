"""BiCoV, Round-1 (R2.6): wall-clock cost of the frame-captioning step of the preprocessing.

Mirrors the original extraction code: all frames are decoded with OpenCV, 30 frames are sampled
at random and kept in temporal order, each frame is resized to 596x437 and captioned on its own
by BLIP-2 (Flan-T5-XXL, pre-trained checkpoint) with the default generation settings of LAVIS
(beam 5, at most 30 tokens). The LLM triple-extraction step is not measured here.

    python preproc_time.py --videos /path/to/videos --n 100 --out runs/_preproc_time

Backends: lavis (same library as the original code), hf (same weights through transformers),
stub (no model, for testing the script). The result file records which one ran, the GPU, and
how busy the GPU was when the measurement started, so a shared GPU is visible in the record.
"""
import argparse, glob, json, os, random, statistics, subprocess, sys, time

import cv2
import numpy as np


def decode_all(path):
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def sample(frames, k, rng):
    if len(frames) <= k:
        return frames
    return [frames[i] for i in sorted(rng.sample(range(len(frames)), k))]


def gpu_state():
    try:
        q = 'name,memory.total,memory.used,utilization.gpu'
        return subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return f'unavailable: {e}'


class Stub:
    name = 'stub'

    def caption(self, bgr):
        time.sleep(0.001)
        return 'a frame'

    def sync(self):
        pass


class Lavis:
    name = 'lavis blip2_t5 pretrain_flant5xxl'

    def __init__(self):
        import torch
        from PIL import Image
        from lavis.models import load_model_and_preprocess
        self.torch, self.Image = torch, Image
        self.model, vis, _ = load_model_and_preprocess(name='blip2_t5', model_type='pretrain_flant5xxl',
                                                       is_eval=True, device='cuda')
        self.proc = vis['eval']

    def caption(self, bgr):
        img = self.Image.fromarray(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (596, 437))).convert('RGB')
        x = self.proc(img).unsqueeze(0).to('cuda')
        return self.model.generate({'image': x})[0]

    def sync(self):
        self.torch.cuda.synchronize()


class HF:
    name = 'transformers Salesforce/blip2-flan-t5-xxl'

    def __init__(self):
        import torch
        from PIL import Image
        from transformers import Blip2ForConditionalGeneration, Blip2Processor
        self.torch, self.Image = torch, Image
        self.proc = Blip2Processor.from_pretrained('Salesforce/blip2-flan-t5-xxl')
        # device_map loads the weights shard by shard straight onto the GPU, so the 45 GB language
        # model never has to fit in the 32 GB of system memory
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            'Salesforce/blip2-flan-t5-xxl', torch_dtype=torch.bfloat16, device_map={'': 0}).eval()

    def caption(self, bgr):
        img = self.Image.fromarray(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (596, 437))).convert('RGB')
        x = self.proc(images=img, return_tensors='pt').to('cuda', self.torch.bfloat16)
        with self.torch.no_grad():
            ids = self.model.generate(**x, num_beams=5, max_new_tokens=30, min_length=1)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def sync(self):
        self.torch.cuda.synchronize()


def stats(v):
    v = sorted(v)
    return {'mean': statistics.mean(v), 'std': statistics.pstdev(v) if len(v) > 1 else 0.0,
            'median': statistics.median(v), 'min': v[0], 'max': v[-1], 'sum': sum(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos', required=True)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--backend', default='lavis', choices=['lavis', 'hf', 'stub'])
    ap.add_argument('--warmup', type=int, default=2, help='videos captioned before timing starts, not counted')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    vids = sorted(glob.glob(os.path.join(a.videos, '*.avi')) + glob.glob(os.path.join(a.videos, '*.mp4')))
    if not vids:
        sys.exit(f'no videos under {a.videos}')
    vids = vids[:a.n]
    os.makedirs(a.out, exist_ok=True)
    gpu_before = gpu_state()

    t0 = time.perf_counter()
    be = {'lavis': Lavis, 'hf': HF, 'stub': Stub}[a.backend]()
    load_s = time.perf_counter() - t0

    for p in vids[:a.warmup]:
        for f in sample(decode_all(p), a.frames, random.Random(0))[:3]:
            be.caption(f)
    be.sync()

    rows = []
    for i, p in enumerate(vids):
        t = time.perf_counter()
        frames = decode_all(p)
        picked = sample(frames, a.frames, rng)
        t_dec = time.perf_counter() - t
        t = time.perf_counter()
        caps = [be.caption(f) for f in picked]
        be.sync()
        t_cap = time.perf_counter() - t
        rows.append({'video': os.path.basename(p), 'frames_total': len(frames), 'frames_captioned': len(picked),
                     'decode_s': t_dec, 'caption_s': t_cap, 'captions': caps})
        if (i + 1) % 10 == 0 or i + 1 == len(vids):
            print(f'{i + 1}/{len(vids)}  caption {statistics.mean(r["caption_s"] for r in rows):.2f} s/video', flush=True)

    n_fr = sum(r['frames_captioned'] for r in rows)
    res = {'backend': be.name, 'n_videos': len(rows), 'frames_per_video': a.frames, 'seed': a.seed,
           'gpu_before': gpu_before, 'gpu_after': gpu_state(), 'model_load_s': load_s,
           'decode_s_per_video': stats([r['decode_s'] for r in rows]),
           'caption_s_per_video': stats([r['caption_s'] for r in rows]),
           'caption_s_per_frame': sum(r['caption_s'] for r in rows) / max(n_fr, 1),
           'frames_total_mean': float(np.mean([r['frames_total'] for r in rows])),
           'date_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}
    json.dump(res, open(os.path.join(a.out, 'preproc_time.json'), 'w'), indent=1)
    json.dump(rows, open(os.path.join(a.out, 'preproc_time_per_video.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'gpu_after'}, indent=1))


if __name__ == '__main__':
    main()
