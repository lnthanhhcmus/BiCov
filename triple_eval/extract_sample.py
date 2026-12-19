"""BiCoV, round 1 (R1.3, R2.1): re-extract triples for a small sample of videos.

The text of the triples used in the first submission was not kept, so their error rate cannot
be checked by hand. This script repeats the extraction step of the original code
(feature_extract.py, function extract_triplet) on 80 sampled videos: same prompt, one request
per video, up to 3 tries, same cleaning of the answer. Two differences, both recorded in the
output file: the answer is parsed with ast.literal_eval instead of eval (same result for a
valid list of tuples, but it cannot run code), and the model is the first one of --models that
the API still serves (the original gemini-2.0-flash was shut down on 1 June 2026).

Needs only Python 3.8+ (no package to install). The API key is read from the environment
variable GEMINI_API_KEY, or typed at the prompt. It is sent only to
generativelanguage.googleapis.com, in a request header, and is never written to disk.

    PowerShell:   $env:GEMINI_API_KEY = "<your key>"
                  python extract_sample.py
    cmd:          set GEMINI_API_KEY=<your key>
                  python extract_sample.py

Output: triples_sample.json next to this file. The run can be repeated: videos already done
are skipped.
"""
import argparse, ast, getpass, http.client, json, os, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HOST = 'https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent'


def prompt_for(sentences):
    # copied from the original code, whitespace included; `sentences` is a Python list
    return f"""
        Extract at most 30 relation triples (subject, relation, object) from the following sentences:

        "{sentences}"

        Return only a Python list of tuples in this format:
        [(subject1, relation1, object1), (subject2, relation2, object2), ...]
        Ensure the response is a valid Python list and nothing else.
        """


def call(model, key, text, timeout=120):
    body = json.dumps({'contents': [{'parts': [{'text': text}]}]}).encode('utf-8')
    req = urllib.request.Request(HOST.format(model), data=body, method='POST',
                                 headers={'Content-Type': 'application/json', 'x-goog-api-key': key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode('utf-8'))
    parts = (((d.get('candidates') or [{}])[0].get('content') or {}).get('parts')) or []
    return ''.join(p.get('text', '') for p in parts)


def explain(e, key):
    """Short text of an HTTP error from the API: status and message, never the key."""
    try:
        body = e.read().decode('utf-8', 'replace')
        try:
            err = json.loads(body).get('error', {})
            msg = f"{err.get('status', '')}: {err.get('message', '')}"
        except Exception:
            msg = body
    except Exception:
        msg = ''
    return f'HTTP {e.code} ' + ' '.join(msg.replace(key, '<key>').split())[:400]


def list_models(key):
    req = urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models?pageSize=200', headers={'x-goog-api-key': key})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read().decode('utf-8'))
    return [m['name'].split('/')[-1] for m in d.get('models', []) if 'generateContent' in m.get('supportedGenerationMethods', [])]


def parse(answer):
    clean = answer.strip().replace('```python', '').replace('```', '').strip()
    try:
        t = ast.literal_eval(clean)
    except Exception:
        return None
    if isinstance(t, list) and all(isinstance(x, tuple) and len(x) == 3 for x in t):
        return t
    return None


def extract(model, key, captions, max_retries=3):
    """Returns (triples or None, number of requests, raw answers)."""
    raws = []
    for n in range(1, max_retries + 1):
        wait = 5
        while True:
            try:
                raw = call(model, key, prompt_for(captions))
                break
            except urllib.error.HTTPError as e:
                why = explain(e, key)
                if e.code == 429 and 'free_tier' in why:               # the daily free quota is used up: waiting does not help
                    sys.exit(f'the free quota of this key is used up for now: {why[:300]}\nRun the same command again after the quota resets (next day) to continue.')
                if (e.code == 429 or e.code >= 500) and wait <= 160:   # rate limit or server busy: wait and retry
                    print(f'   {why[:120]} ... waiting {wait} s'); time.sleep(wait); wait *= 2; continue
                sys.exit(f'the API refused the request: {why}\nRun the same command again to continue from this video.')
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as e:
                if wait <= 160:                                        # network hiccup or time-out: wait and retry
                    print(f'   network problem ({type(e).__name__}) ... waiting {wait} s'); time.sleep(wait); wait *= 2; continue
                sys.exit(f'the network keeps failing ({type(e).__name__}: {str(e)[:200]})\nRun the same command again to continue from this video.')
        raws.append(raw)
        t = parse(raw)
        if t is not None:
            return t, n, raws
    return None, max_retries, raws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='gemini-2.0-flash,gemini-2.5-flash,gemini-3.6-flash,gemini-3.8-flash',
                    help='tried in this order; the first one the API serves is used for every video')
    ap.add_argument('--sample', default=os.path.join(HERE, 'sample_videos.json'))
    ap.add_argument('--out', default=os.path.join(HERE, 'triples_sample.json'))
    ap.add_argument('--pause', type=float, default=1.0, help='seconds between videos')
    a = ap.parse_args()

    key = os.environ.get('GEMINI_API_KEY') or getpass.getpass('Gemini API key (not shown, not saved): ')
    key = key.strip()
    if not key:
        sys.exit('no API key given')
    videos = json.load(open(a.sample, encoding='utf-8'))['videos']
    res = json.load(open(a.out, encoding='utf-8')) if os.path.exists(a.out) else {'meta': {}, 'videos': {}}

    model = res['meta'].get('model')
    if not model:                                              # find the first model that answers
        tried = {}
        for m in [x.strip() for x in a.models.split(',') if x.strip()]:
            try:
                call(m, key, 'Answer with the single word: ok')
                model = m
                break
            except urllib.error.HTTPError as e:
                tried[m] = explain(e, key)
            except Exception as e:
                tried[m] = type(e).__name__
        if not model:
            print('No model answered. What the API said for each one:')
            for m, why in tried.items():
                print(f'  {m}: {why}')
            try:
                names = list_models(key)
                print(f'The key can list models ({len(names)} that generate text). Flash models:', ', '.join(n for n in names if 'flash' in n)[:600])
            except urllib.error.HTTPError as e:
                print('Listing the models also failed:', explain(e, key))
            except Exception as e:
                print('Listing the models also failed:', type(e).__name__)
            sys.exit('stopped: copy the lines above (they do not contain the key) and send them')
        res['meta'] = {'model': model, 'models_not_served': tried, 'original_models': 'gemini-2.0-flash (MSVD code), gemini-2.5-flash (data2 code)',
                       'parser': 'ast.literal_eval', 'max_retries': 3, 'started_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}
    print('model:', model)

    # the free tier allows few requests per day: take the dataset with fewer finished videos first,
    # so that both datasets are covered evenly whenever the run has to stop
    done = {ds: sum(1 for x in res['videos'].values() if x['dataset'] == ds) for ds in {v['dataset'] for v in videos}}
    pending = {ds: [v for v in videos if v['dataset'] == ds and v['video'] not in res['videos']] for ds in done}
    order = []
    while any(pending.values()):
        ds = min((d for d in pending if pending[d]), key=lambda d: (done[d], d))
        order.append(pending[ds].pop(0)); done[ds] += 1
    for v in order:
        i = len(res['videos']) + 1
        triples, n, raws = extract(model, key, v['captions'])
        valid = [] if triples is None else [list(map(str, t)) for t in dict.fromkeys(t for t in triples if t and all(x is not None for x in t))]
        res['videos'][v['video']] = {'dataset': v['dataset'], 'captions': v['captions'], 'requests': n,
                                     'parsed': triples is not None, 'n_returned': 0 if triples is None else len(triples),
                                     'triples': valid, 'raw_answers': raws if triples is None else raws[-1:]}
        json.dump(res, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(f'{i}/{len(videos)} {v["dataset"]} {v["video"]}: {len(valid)} triples, {n} request(s)')
        time.sleep(a.pause)

    V = res['videos'].values()
    res['meta'].update({'finished_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), 'n_videos': len(res['videos']),
                        'n_requests': sum(x['requests'] for x in V), 'n_videos_unparsed': sum(not x['parsed'] for x in V),
                        'n_triples': sum(len(x['triples']) for x in V)})
    json.dump(res, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print({k: res['meta'][k] for k in ('model', 'n_videos', 'n_requests', 'n_videos_unparsed', 'n_triples')})
    print('saved', a.out)


if __name__ == '__main__':
    main()
