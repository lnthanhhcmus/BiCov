"""Run a list of jobs, several at a time, skipping the ones that already finished.

  python run_queue.py --jobs jobs/1_msvd_main.txt --data /path/to/BTKG/data --out /path/to/runs --workers 3

A job line is:   tag | arguments of run.py        (lines that start with # are ignored)
{DATA} and {CKPT} in the arguments are replaced by --data and --ckpt. Logs go to <out>/logs/<tag>.log
"""
import argparse, json, os, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument('--jobs', required=True, nargs='+')
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
p.add_argument('--ckpt', default='')
p.add_argument('--workers', type=int, default=3)
a = p.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(a.out, 'logs'), exist_ok=True)
jobs = []
for jf in a.jobs:
    for line in open(jf):
        line = line.strip()
        if line and not line.startswith('#'):
            tag, args = [x.strip() for x in line.split('|', 1)]
            jobs.append((tag, args.replace('{DATA}', a.data).replace('{CKPT}', a.ckpt)))


def finished(tag):
    m = os.path.join(a.out, tag, 'metrics.json')
    try:
        return json.load(open(m)).get('finished', False)
    except Exception:
        return False


todo = [j for j in jobs if not finished(j[0])]
print(f'{len(jobs)} jobs, {len(todo)} to run, {a.workers} at a time', flush=True)
running = []
while todo or running:
    for tag, proc, t0 in list(running):
        if proc.poll() is not None:
            running.remove((tag, proc, t0))
            print(f'{time.strftime("%H:%M:%S")} done {tag} exit {proc.returncode} {(time.time() - t0) / 60:.1f} min', flush=True)
    while todo and len(running) < a.workers:
        tag, args = todo.pop(0)
        log = open(os.path.join(a.out, 'logs', tag + '.log'), 'a')
        cmd = [sys.executable, os.path.join(here, 'run.py'), '--data', a.data, '--out', a.out, '--tag', tag] + args.split()
        running.append((tag, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), time.time()))
        print(f'{time.strftime("%H:%M:%S")} start {tag}', flush=True)
    time.sleep(20)
print('queue finished', flush=True)
