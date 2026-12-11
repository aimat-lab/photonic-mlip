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

Data and models are in the Zenodo record "Data for: Machine-learned molecular dynamics on a photonic processor"
(doi:10.5281/zenodo.24792432), the fine-tuned teacher of the reaction in a separate record under the Academic Software
Licence (doi:10.5281/zenodo.24793568).

This code is archived on Zenodo: doi:10.5281/zenodo.25096983 (v1.0.1, the version of the paper), all versions
doi:10.5281/zenodo.25009781.

## Installation

The packages use [uv](https://docs.astral.sh/uv/) with locked dependencies (Python 3.12, CPU PyTorch):

```bash
cd photomlip
uv sync --extra npu          # photomlip and npubench (emulator and CPU backends)
uv run pytest ../photomlip/tests ../npubench/tests
```

The tests of the compiled CPU path use students of the Zenodo record: unpack the `models` part and link
`models/photonic_processor_inputs` to `photomlip/npu_inputs` (otherwise these tests are skipped). The teachers need
`uv sync --extra teacher` (mace-torch). Running on the photonic processor needs the vendor's toolkit,
which is not part of this repository (see `photomlip/setup_nps.sh`). Every other part, including the emulator of the
photonic processor, runs on a CPU.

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

MIT (see `LICENSE`). The MACE foundation models used as teachers have their own licences.
