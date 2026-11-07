"""Check the Matterport3D scenes of R2R-CE-100 and link them into the repository.

    python3 scripts/check_data.py --mp3d /path/to/mp3d

Creates data/scene_datasets/mp3d -> /path/to/mp3d. No files are moved or copied.
"""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / 'splits/r2r_ce_100/val_unseen.json.gz'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--mp3d', required=True, help='directory that holds <scan>/<scan>.glb and <scan>/<scan>.navmesh')
    args = parser.parse_args()
    mp3d = Path(args.mp3d).expanduser().resolve()
    episodes = json.load(gzip.open(SPLIT, 'rt'))['episodes']
    scans = sorted({Path(e['scene_id']).parent.name for e in episodes})
    missing = [str(mp3d / s / (s + ext)) for s in scans for ext in ('.glb', '.navmesh') if not (mp3d / s / (s + ext)).is_file()]
    if missing:
        print('Missing files:\n  ' + '\n  '.join(missing))
        sys.exit('The %d scans of R2R-CE-100 are not all under %s.' % (len(scans), mp3d))
    link = ROOT / 'data/scene_datasets/mp3d'
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        if link.resolve() != mp3d:
            if not link.is_symlink():
                sys.exit('%s exists and is not a link; remove it first.' % link)
            link.unlink()
    if not link.exists():
        os.symlink(mp3d, link)
    print('OK: %d scans found; %s -> %s' % (len(scans), link.relative_to(ROOT), mp3d))


if __name__ == '__main__':
    main()
