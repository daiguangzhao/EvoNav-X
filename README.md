# EvoNav-X

EvoNav-X is a zero-shot agent for vision-and-language navigation in continuous environments. This repository tests
it on R2R-CE-100, a set of 100 val-unseen R2R-CE episodes, with an OpenAI model.

**You need:** Linux on x86_64, an NVIDIA GPU with its graphics driver, conda, and your own OpenAI API key with access
to `gpt-6.1-sol` or `gpt-6-astra`.

## 1. Install the conda virtual environment

```bash
git clone <this repository> EvoNav-X
cd EvoNav-X
bash scripts/setup_env.sh
```

This creates a conda environment with Python 3.8 and habitat-sim 0.1.7 in `envs/evonavx`, installs the pinned
packages and runs the offline tests. You do not need to activate it: the scripts below use it directly.

## 2. Prepare the dataset

The 100 episodes are already in this repository, in `splits/r2r_ce_100/`. You only need to download the
Matterport3D (MP3D) scenes:

1. Sign the terms of use on the [Matterport3D page](https://niessner.github.io/Matterport/) to receive `download_mp.py`.
2. Download the Habitat-format scenes:

   ```bash
   python download_mp.py --task habitat -o /path/to/download
   ```

3. Unpack them anywhere you like, with this layout:

   ```text
   /path/to/mp3d/
   ├── 2azQ1b91cZZ/
   │   ├── 2azQ1b91cZZ.glb
   │   └── 2azQ1b91cZZ.navmesh
   ├── 8194nk5LbLH/
   │   ├── 8194nk5LbLH.glb
   │   └── 8194nk5LbLH.navmesh
   └── ...
   ```

   Only these 10 scans are needed:

   ```text
   2azQ1b91cZZ 8194nk5LbLH EU6Fwq7SyZv QUCTc6BB5sX TbHJrupSAjP
   X7HyMhZNoso Z6MFQCViBuw oLBMNvg9in8 x8F5xyUWy9e zsNo4HB9uLZ
   ```

4. Tell the repository where they are:

   ```bash
   python3 scripts/check_data.py --mp3d /path/to/mp3d
   ```

   This checks the 10 scans and creates a link, so you do not need to move any files:

   ```text
   data/scene_datasets/mp3d -> /path/to/mp3d
   ```

5. Check the installation. This replays one recorded episode step by step and needs no key and no payment:

   ```bash
   bash scripts/verify_install.sh --gpu 0
   ```

## 3. Add your API key

```bash
cp .env.example .env
```

Open `.env` in the repository root and replace the placeholder with your own key:

```text
OPENAI_API_KEY=sk-...
```

Git ignores this file, so the key is not committed.

## 4. Run the evaluation

```bash
bash scripts/run_r2r_ce_100.sh --model gpt-6.1-sol --gpu 0
bash scripts/run_r2r_ce_100.sh --model gpt-6-astra --gpu 0
```

Each command runs EvoNav-X on all 100 episodes with that model and prints the metrics at the end. It bills your
OpenAI account, so it asks you to confirm first (`--yes` skips the question). At the default 8 episodes at a time it
takes about 30 minutes.

Results are written to `outputs/r2r_ce_100/evonavx_<model>_r1/`, with the metrics in `results.json`.

| Option | Default | Meaning |
|---|---|---|
| `--model` | (required) | `gpt-6.1-sol` or `gpt-6-astra` |
| `--gpu` | `0` | the GPU to render on |
| `--workers` | `8` | episodes at a time, about 1 GB of GPU memory each |
| `--run` | `1` | run number: a new number starts a separate run |
| `--yes` | off | skip the confirmation |

If a run is interrupted, run the same command again: finished episodes are kept. An episode that stops on an error,
such as an API outage, is run once more.

## License

MIT, see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
