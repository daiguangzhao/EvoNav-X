"""The Habitat config equals the one the paper runs built (the unused nDTW measure aside)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def flat(d, prefix=()):
    out = {}
    for k, v in d.items():
        out.update(flat(v, prefix + (k,)) if isinstance(v, dict) else {prefix + (k,): v})
    return out


def test_config_matches_paper_runs():
    from runtime.habitat_env import make_config
    ours = flat(yaml.safe_load(make_config('7').dump()))
    paper = flat(yaml.safe_load((ROOT / 'tests/fixtures/paper_config_ep7.yaml').read_text()))
    skip = {('DATASET', 'DATA_PATH'), ('DATASET', 'SCENES_DIR')}
    keys = (set(ours) | set(paper)) - skip
    diff = sorted(k for k in keys if k[:2] != ('TASK', 'NDTW') and ours.get(k) != paper.get(k))
    assert not diff, diff
    assert set(ours) == set(paper)


def test_step_cap():
    from runtime.habitat_env import make_config
    assert make_config('7', max_steps=250).ENVIRONMENT.MAX_EPISODE_STEPS == 251
