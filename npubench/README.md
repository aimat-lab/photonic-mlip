# npubench

Benchmarks and backends of the photonic processor (Q.ANT Native Processing Unit).

Backends with one interface (`upload`, `linear`, `tcos`, `mul`, `sensors`):

- `reference`: exact float64 products of the bfloat16-rounded inputs;
- `bf16`: digital bfloat16 arithmetic;
- `emulator`: the error model fitted to the hardware (`backends/emulator_params_v0.json`: common gain, input-dependent
  systematic error and fresh noise, scaled with the norms of input vector and weight row);
- `qant`: the photonic processor through the vendor's toolkit, which is not part of this repository.

Benchmarks (`src/npubench/bench`): accuracy of matrix products against size and input range (`b1_linear`, `b2_range`),
the periodic nonlinearity (`b3_tcos`), drift (`b4_drift`), latency per call (`b5_latency`), and system-call tracing of
MD-like call patterns (`strace_target`, with `strace_nps.sh`). `run_nps.sh` starts a benchmark under a timeout after
checking that the processor is free.
