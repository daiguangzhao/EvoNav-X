"""Run EvoNav-X on R2R-CE-100 and print the metrics.

    python scripts/evaluate.py --model gpt-6.1-sol [--gpu 0] [--workers 8] [--run 1] [--yes]

Episodes run in parallel, one process each. Finished episodes are kept, so the same command resumes an interrupted run.
An episode that stops on an error (for example an API outage) is run once more; if it fails again it is reported and
left out of the metrics.
"""
import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.report import report  # noqa: E402

SPLIT = ROOT / 'splits/r2r_ce_100/val_unseen.json.gz'
MODELS = ('gpt-6.1-sol', 'gpt-6-astra')
USD_PER_EPISODE = {'gpt-6.1-sol': 0.07, 'gpt-6-astra': 0.32}     # list-price estimate from the paper runs


def episode_ids():
    episodes = json.load(gzip.open(SPLIT, 'rt'))['episodes']
    return sorted((str(e['episode_id']) for e in episodes), key=int)


def load_dotenv():
    path = ROOT / '.env'
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        name, sep, value = line.strip().partition('=')
        if sep and name.strip() and not name.lstrip().startswith('#'):
            os.environ.setdefault(name.replace('export ', '').strip(), value.strip().strip('"').strip("'"))


def complete(ep_dir):
    path = ep_dir / 'SUMMARY.json'
    return path.is_file() and json.loads(path.read_text()).get('status') == 'COMPLETE'


def run_one(ep, out, args, log_dir):
    ep_dir = out / ('ep_' + ep)
    for attempt in (1, 2):
        if complete(ep_dir):
            return ep, 'done'
        if ep_dir.exists():                                   # an earlier attempt stopped on an error: keep it aside
            n = 1
            while (out / 'failed' / ('ep_%s.%d' % (ep, n))).exists():
                n += 1
            (out / 'failed').mkdir(exist_ok=True)
            shutil.move(str(ep_dir), str(out / 'failed' / ('ep_%s.%d' % (ep, n))))
        cmd = [sys.executable, str(ROOT / 'scripts/run_episode.py'), ep, str(ep_dir)]
        if args.replay_run:
            cmd += ['--replay', str(Path(args.replay_run) / ('ep_' + ep) / ('episode_' + ep) / 'trace.jsonl')]
        else:
            cmd += ['--model', args.model, '--usage-log', str(out / 'usage.jsonl')]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONDONTWRITEBYTECODE='1')
        with open(log_dir / ('ep_%s.log' % ep), 'a') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
    return ep, 'done' if complete(ep_dir) else 'failed'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--gpu', default='0', help='GPU to render on (default 0)')
    parser.add_argument('--workers', type=int, default=8, help='episodes at a time (default 8)')
    parser.add_argument('--run', type=int, default=1, help='run number; a new number starts a separate run (default 1)')
    parser.add_argument('--episodes', help='comma-separated episode IDs (default: all 100)')
    parser.add_argument('--yes', action='store_true', help='skip the confirmation')
    parser.add_argument('--replay-run', help=argparse.SUPPRESS)          # replay a recorded run (tests)
    parser.add_argument('--out', help=argparse.SUPPRESS)
    args = parser.parse_args()

    eps = args.episodes.split(',') if args.episodes else episode_ids()
    out = Path(args.out) if args.out else ROOT / 'outputs/r2r_ce_100' / ('evonavx_%s_r%d' % (args.model, args.run))
    log_dir = out / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    todo = [ep for ep in eps if not complete(out / ('ep_' + ep))]
    if not args.replay_run:
        load_dotenv()
        if not os.environ.get('OPENAI_API_KEY', '').strip():
            raise SystemExit('No OpenAI API key: copy .env.example to .env and put your key in it.')
        if todo and not args.yes:
            print('%d of %d episodes to run with %s on GPU %s, %d at a time.' % (len(todo), len(eps), args.model, args.gpu, args.workers))
            print('This calls the OpenAI API and bills your account (about %.0f USD at list prices).'
                  % (len(todo) * USD_PER_EPISODE[args.model]))
            if input('Continue? [y/N] ').strip().lower() not in ('y', 'yes'):
                raise SystemExit('Stopped.')
    began = time.monotonic()
    failed, finished = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for ep, status in pool.map(lambda e: run_one(e, out, args, log_dir), todo):
            finished += 1
            if status == 'failed':
                failed.append(ep)
            print('[%3d/%d] episode %s %s  (%.0f min)' % (finished, len(todo), ep, status, (time.monotonic() - began) / 60), flush=True)
    results = report(out, eps, args.model)
    (out / 'results.json').write_text(json.dumps(results, indent=2))
    if failed:
        print('Episodes that failed twice (see %s): %s' % (log_dir, ' '.join(failed)))
    print('Results: %s' % (out / 'results.json'))


if __name__ == '__main__':
    main()
