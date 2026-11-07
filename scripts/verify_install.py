"""Check the installation without an API key: replay one recorded gpt-6.1-sol episode and compare it step by step.

    python scripts/verify_install.py [--gpu 0]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.compare import compare  # noqa: E402

FIXTURE = ROOT / 'tests/fixtures/r2r_ep531_gpt-6.1-sol'
EPISODE = '531'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix='evonavx_verify_'))
    try:
        out = work / ('ep_' + EPISODE)
        cmd = [sys.executable, str(ROOT / 'scripts/run_episode.py'), EPISODE, str(out), '--replay', str(FIXTURE / 'trace.jsonl')]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONDONTWRITEBYTECODE='1')
        run = subprocess.run(cmd, env=env, cwd=str(ROOT), capture_output=True, text=True)
        if run.returncode != 0:
            print(run.stdout[-3000:] + run.stderr[-3000:])
            raise SystemExit('FAILED: the replayed episode stopped with an error (output above).')
        problems = compare(out / ('episode_' + EPISODE), FIXTURE)
        if problems:
            print('\n'.join(problems[:20]))
            raise SystemExit('FAILED: the replay differs from the recorded episode in %d places.' % len(problems))
        print('OK: episode %s replayed identically (every action, prompt and frame), success and SPL as recorded.' % EPISODE)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
