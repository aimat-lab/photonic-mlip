# photomlip

Photonic-native machine-learned interatomic potentials: cosine networks distilled from MACE foundation models, and
their inference with the matrix products on a photonic processor.

## Package (`src/photomlip`)

| module | content |
|---|---|
| `descriptors.py` | species-resolved, SOAP-like power spectrum in PyTorch |
| `models.py` | students: fixed principal-component projection of the descriptor, one or two cosine layers, short-range repulsion |
| `invr.py`, `train_invr.py` | students on the global inverse-distance descriptor of one molecule (the reaction), training |
| `data.py`, `train.py` | teacher-labelled frames and energy and force matching |
| `teachers.py` | MACE teachers (mace-torch, optional extra `teacher`) |
| `calculator.py` | ASE calculator of a student in exact arithmetic |
| `fast.py`, `fast2.py`, `csrc/` | the CPU part of an MD step (neighbour list, descriptor, derivative, chain rule) as compiled kernels |
| `engine.py` | inference on a backend (the photonic processor or a CPU stand-in from `npubench`): network-only and full matrix offload, photonic cosine, gain correction |
| `inject.py` | emulated errors on every matrix product: random noise, fixed weight errors, fixed point, common gain |
| `npu_yield.py` | lets runs on the shared server pause while other users are present (with `npu_guard.sh`) |
| `analysis.py` | observables |

## Scripts (`scripts/`)

- Sampling, labelling and active learning: `sample_cluster.py`, `sample_argyrodite.py`, `label.py`, `select_frames.py`,
  `active_learning.py` with the configurations in `al/`, `round*.sh`, `train_round0.sh`, `rebalance.py`,
  `truncate_blowups.py`, `short_range.py`.
- Reaction (`peropyrene/`): umbrella windows and teacher paths (`sample_windows.py`, `mace_paths.py`), density-functional
  check (`dft_check.py`), batched umbrella sampling of all windows (`us_batched.py`), static errors with the short-pair
  split (`invr_static.py`), mean-force bias (`us_force_bias.py`), energy drift (`nve_drift_us.py`), WHAM and pooling of
  independent runs (`wham.py`, `pmf_seeds.py`, `pmf_table.py`).
- MD of the students and validation: `student_md.py`, `observables.py`, `argyrodite_check.py`, `stability.py`,
  `cluster_hop_diagnosis.py`, `species_T.py`, `runs_table.py`.
- Photonic processor: MD (`npu_md.py`), static force errors (`npu_static.py`), analysis of the long runs
  (`npu_long_analysis.py`, `npu_long_extra.py`, `npu_T_windows.py`, `argy_npu_windows.py`,
  `cluster_hydronium_radial.py`), power and timing (`npu_power.py`, `npu_profile.py`, `step_breakdown.py`).
- Error tolerance: `precision_sweep.py`, `precision_analysis.py`, `precision_analysis_argy.py`, `plot_precision.py`,
  `nve_drift.py`, and FlashMD with emulated errors (`flashmd/flashmd_stack.py`).
- Cost model and CPU timing: `breakeven.py` (placements of the paper: F as run, N with the whole network on the
  photonic processor), `step_compare.py`, `step_compare2.py`, `host_*.py`, `cpu_energy_run.py`, `argy_msd_fit_range.py`.
- Job scripts: `scripts/hpc/` (CPU cluster) and `scripts/gpu_cluster/` (GPU cluster), Slurm, with accounts and paths
  replaced by placeholders.

## Shared photonic server

`setup_nps.sh` builds the environment with the vendor's toolkit wheel, `run_nps.sh` starts a script under a timeout
after checking that the processor is free and no other user is present, `npu_guard.sh` and `npu_presence.sh` pause our
runs while other users work on the server, and `nps_queues/` holds the queue scripts that started the runs of the paper.
