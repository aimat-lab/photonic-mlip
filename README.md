# photonic-mlip

Code of the paper "Machine-learned molecular dynamics on a photonic processor" (P. Friederich, 2026).

Machine-learned interatomic potentials are distilled from MACE foundation models into cosine networks, whose matrix
products run on a photonic processor (Q.ANT Native Processing Unit) during molecular dynamics. The repository contains
the students, the distillation and active learning, the inference engines for the photonic processor and its emulator,
molecular dynamics and umbrella sampling, the error-tolerance sweeps, the analyses, the cost model, and the scripts that
compute every number and draw every figure of the paper.

| folder | content |
|---|---|
| `photomlip/` | the Python package `photomlip` (descriptors, cosine students, training, inference engines with network-only and full matrix offload, gain correction, short-pair split, error emulation) and the scripts of the study ([README](photomlip/README.md)) |
| `npubench/` | benchmarks and backends of the photonic processor: exact reference, bfloat16, the fitted error emulator, and the hardware backend ([README](npubench/README.md)) |
| `scripts/` | `numbers/make_numbers.py` (every number of the paper) and `figures/` (every figure) ([README](scripts/README.md)) |
| `demo/` | a student of the water cluster and starting structures for the demo below ([README](demo/README.md)) |

Data and models are in the Zenodo record "Data for: Machine-learned molecular dynamics on a photonic processor"
(doi:10.5281/zenodo.24792432), the fine-tuned teacher of the reaction in a separate record under the Academic Software
Licence (doi:10.5281/zenodo.24793568).

This code is archived on Zenodo (all versions: doi:10.5281/zenodo.25009781).

## System requirements

- Operating system: Linux on x86_64. Tested on Ubuntu 24.04.5 LTS. The runs of the paper also used Linux CPU and GPU
  clusters and the Linux server of the photonic processor. Other operating systems are not tested.
- Python 3.12 and [uv](https://docs.astral.sh/uv/). Tested with Python 3.12.12 and uv 0.9.22.
- Dependencies, locked in `photomlip/uv.lock` and installed by uv. Tested versions: PyTorch 2.15.0 (CPU build), NumPy
  2.5.4, SciPy 1.18.1, ASE 3.29.0, Numba 0.68.1, vesin 0.6.2, Matplotlib 3.11.2, pytest 9.2.0, and for the teachers
  mace-torch 0.3.17.
- Optional: gcc (tested 13.3.0). The CPU part of an MD step compiles two small C kernels at first use and falls back to
  Numba kernels without a compiler.
- Hardware: a standard desktop or laptop computer runs everything except MD on the photonic processor. The demo below
  needs about 0.5 GB of memory. Runs on the photonic processor need a Q.ANT Native Processing Unit with the vendor's
  toolkit, which is not part of this repository (versions in the Methods of the paper, set-up in
  `photomlip/setup_nps.sh`). The emulator of the photonic processor runs on any CPU. A GPU (CUDA) is optional and speeds
  up the labelling with the teachers and the training (`--device cuda`).

## Installation

```bash
cd photomlip
uv sync --extra npu          # photomlip and npubench (emulator and CPU backends)
uv run pytest ../photomlip/tests ../npubench/tests
```

Typical install time: about 20 s on a laptop (Intel Core Ultra 7 258V) with an empty package cache and a fast network
connection, mostly the download of PyTorch. The tests take about 10 s. The tests of the compiled CPU path use students
of the Zenodo record: unpack the `models` part and link `models/photonic_processor_inputs` to `photomlip/npu_inputs`
(otherwise these tests are skipped). The teachers need `uv sync --extra teacher` (mace-torch).

## Demo

The demo runs 1000 steps (0.5 ps) of Langevin MD at 300 K of the protonated water cluster H⁺(H₂O)₂₁ with the
two-layer student of the paper, once with the emulator of the photonic processor and once in exact arithmetic on the
CPU:

```bash
cd photomlip
for b in emulator digital; do
  uv run python scripts/npu_md.py --model ../demo/cluster_2L_hop1.pt --start ../demo/hw21_T300_s12_every50.extxyz \
      --backend $b --T 300 --steps 1000 --name demo_$b --out ../demo_out
done
```

Expected output: each run prints a summary as its last line, for example

```
{"status": "done", "steps": 1000, "ps": 0.5, "wall_s": 214.0, "ms_per_step_median": 209.6, ..., "T_mean": 293.8, "calls_per_step": 8.008, ...}
```

and writes `demo_out/demo_emulator/` and `demo_out/demo_digital/` with `traj.extxyz` (50 frames, every 20 steps, with
the kinetic temperature `T_kin` and the potential energy `E_pot`), `steps.npz` (time per step), `summary.json`,
`meta.json` and `state.extxyz` (final positions and velocities). Both runs end with status `done`, and their mean
temperatures `T_mean` lie within a few kelvin of each other (293.8 K and 293.3 K in our test).

Expected run time on the laptop above: about 4 min with the emulator and 30 s in exact arithmetic. With
`--backend qant` the same command runs on the photonic processor.

## Running on your own system

1. Teacher labels: label structures (extended XYZ) with a MACE foundation model (`uv sync --extra teacher`), for example
   `uv run python scripts/label.py --teacher omol-0 --out data/mysys frames.extxyz` (molecules) or
   `--teacher matpes-r2scan-0` (materials). For molecules, the header of each structure gives the total charge and
   the spin multiplicity (`charge=0 spin=1`). This writes `data/mysys/frames_omol-0.extxyz` with the teacher's energy
   (`E_teacher`) and forces (`F_teacher`). `scripts/sample_cluster.py` and `scripts/sample_argyrodite.py` sample such
   structures with teacher MD.
2. Student: `uv run python -m photomlip.train --data 'data/mysys/*.extxyz' --elements 1 8 --r-cut 6.0 --kind cos --out
   runs/mysys`, with the atomic numbers of the system after `--elements` (`--kind cos2L` for two cosine layers). This
   writes `runs/mysys/model.pt` and `result.json` with the test errors. Training, validation and test sets are
   contiguous blocks of each trajectory (`--block`, default 50 frames). With few structures, reduce `--block` so that
   the validation set is not empty.
3. Active learning (optional): `uv run python scripts/active_learning.py scripts/al/cluster.json --rounds 5`, with a
   configuration modelled on `scripts/al/cluster.json` or `scripts/al/argyrodite.json`.
4. MD: `scripts/npu_md.py --model runs/mysys/model.pt --start start.extxyz --backend emulator` (or `digital`, or `qant`
   on the photonic processor), as in the demo. `uv run python scripts/npu_md.py --help` lists the options.

## Reproducing the numbers and figures of the paper

Download the Zenodo record, unpack `paper_bundle.tar.gz`, and run:

```bash
export PHOTOMLIP_DATA=/path/to/paper_bundle      # the unpacked bundle
export PHOTOMLIP_OUT=/path/to/output             # numbers.json, numbers.tex, SOURCES.md and figures/
cd scripts/numbers && ../../photomlip/.venv/bin/python make_numbers.py
cd ../figures && for f in fig*.py; do ../../photomlip/.venv/bin/python "$f"; done
```

`SOURCES.md` names the file and field of every number. The bundle contains every file these scripts read, including the
hardware characterisation behind Fig. 1; the complete characterisation is the `hardware_characterisation` part.

## Licence

MIT (see `LICENSE`). The demo data in `demo/` are from the Zenodo record and licensed under CC BY 4.0. The MACE
foundation models used as teachers have their own licences.
