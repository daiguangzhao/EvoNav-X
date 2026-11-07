"""Run EvoNav-X on one R2R-CE episode.

    python scripts/run_episode.py EPISODE_ID OUT_DIR --model gpt-6.1-sol      # OpenAI API, needs OPENAI_API_KEY
    python scripts/run_episode.py EPISODE_ID OUT_DIR --replay trace.jsonl     # replay recorded replies, no API

Writes OUT_DIR/episode_<id>/ (trace.jsonl, frames/, calls/), OUT_DIR/result.json and OUT_DIR/SUMMARY.json.
The GPU is chosen by the caller with CUDA_VISIBLE_DEVICES.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'thirdparty/habitat-lab')]

from evonavx.agent import Episode  # noqa: E402
from runtime import habitat_env  # noqa: E402
from runtime.contracts import Proposal  # noqa: E402
from runtime.safety import DepthSafety  # noqa: E402

MAX_STEPS = 250          # primitive actions per episode
# depth check before every forward step: 10th percentile of the lower-centre region must be >= 0.35 m
SAFETY = SimpleNamespace(safety_lower_fraction=0.55, safety_center_fraction=0.4, safety_percentile=10.0,
                         min_clearance_m=0.35, near_fraction=0.15)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('episode')
    parser.add_argument('out')
    parser.add_argument('--model', choices=['gpt-6.1-sol', 'gpt-6-astra'])
    parser.add_argument('--replay', help='trace.jsonl whose recorded replies are replayed instead of calling the API')
    parser.add_argument('--usage-log', help='append one line per API reply (tokens, cost)')
    parser.add_argument('--max-steps', type=int, default=MAX_STEPS)
    args = parser.parse_args()
    if bool(args.model) == bool(args.replay):
        parser.error('give exactly one of --model or --replay')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    if args.replay:
        from runtime.replay_model import ReplayModel
        model = ReplayModel(args.replay)
    else:
        from runtime.openai_model import ChatModel
        model = ChatModel(args.model, usage_log=args.usage_log)

    began, status, envs, result = time.monotonic(), 'FAILED', None, None
    summary = dict(episode_id=args.episode, model=args.model or 'replay:' + args.replay, max_steps=args.max_steps)
    try:
        config = habitat_env.make_config(args.episode, max_steps=args.max_steps)
        envs = habitat_env.make_environment(config)
        env, episode = habitat_env.reset(envs, config, args.episode)
        agent = Episode(env, model, out / ('episode_' + args.episode), DepthSafety(SAFETY), max_steps=args.max_steps,
                        proposal_cls=Proposal)
        result = agent.run(episode.instruction.instruction_text)
        if args.replay and not model.finished():
            raise AssertionError('replay ended with %d of %d recorded calls used' % (model.index, len(model.calls)))
        status = 'COMPLETE'
    except BaseException as error:
        summary.update(error_class=type(error).__name__, error=str(error)[:800])
        raise
    finally:
        if envs is not None:
            envs.close()
        if result is not None:
            (out / 'result.json').write_text(json.dumps(result, indent=2, default=str))
        summary.update(status=status, elapsed_s=time.monotonic() - began)
        if result:
            summary.update({k: result[k] for k in ('model_calls', 'decisions', 'prompt_tokens', 'completion_tokens',
                                                   'format_rejections', 'format_failures', 'termination_cause', 'executed_steps')})
            summary['metrics'] = result['metrics']
        (out / 'SUMMARY.json').write_text(json.dumps(summary, indent=2, default=str))
        print(json.dumps(summary, default=str))


if __name__ == '__main__':
    main()
