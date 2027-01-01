# Development

The model graphs are written once, on the operators of `ops.hpp`. `hip/`
implements the operators for the GPU and `tests/cpu_ops.cpp` for the host.

## Tests

Configure gufo with `-DBUILD_TESTING=ON` to build these:

| Test | Needs |
| --- | --- |
| `ace_music_flash_cpu_test` | Nothing; `ACE_MUSIC_FLASH_TOKENIZER_DIR` adds token ids |
| `ace_music_flash_hip_ops_test` | A GPU |
| `ace_music_flash_gemm_bench` | A GPU; run by hand to choose the ranks in `hip/planned_gemm.cpp` |
| `ace_music_flash_oracle_test` | A GPU, the weights (`ACE_MUSIC_FLASH_MODEL_DIR`) and records of the official code (`ACE_MUSIC_FLASH_ORACLE_DIR`) |

`dev/` builds the first two on a machine without a GPU, with the HIP kernels
emulated on the CPU:

```sh
cmake -S dev -B build/dev -G Ninja -DGUFO_SOURCE_DIR=<gufo checkout>
cmake --build build/dev --target cpu_test ops_test
ctest --test-dir build/dev -R '^(cpu|ops)$'
```

## Record the official code

> **Warning:** This holds whole models in memory in FP32; one stage can need
> more than 39 GB. Use a machine with enough free memory and run one stage
> at a time.

```sh
python reference/run_official.py --code <ACE-Music-V1-Flash checkout> \
    --model <snapshot> --out oracle --load-models --stages decoder   # then dit, then lm
```

## Numerics

The acoustic model's products run in BF16 and the audio decoder's convolutions
in FP16, each with an FP32 result. Where hipBLASLt has no such plan, or a
product has fewer than 64 rows, it uses FP32. The language model's weights are
packed from 16 to 12 bits without loss, and its products are FP32.

The `lm`, `dit`, and `decoder` oracle tests use FP32 throughout, so that a
mistake cannot hide in the rounding. `ace_music_flash.oracle.official` checks
the rounded paths with a wider limit.

The order of hipBLASLt's candidates belongs to one release. After an update,
run `ace_music_flash_gemm_bench` and adjust `DefaultRank` in
`hip/planned_gemm.cpp`.

## Profiling

Set `ACE_MUSIC_FLASH_PROFILE=1` to add the calls and time of every operator to
the job's telemetry. It waits after each operator, so use it for the shares,
not for the total.

## Notes on the kernels

- Kernels assume waves of 32 lanes.
- FP32 `hipblasSgemm` with a one-row result has no kernel on gfx1151, so a
  single row goes through the kernels of this extension.
- `DeltaRuleKernel` processes a whole song in one launch, whose time grows with
  the song's length. If a long song exceeds the Windows GPU timeout, split the
  rows over several launches; the state carries over.
