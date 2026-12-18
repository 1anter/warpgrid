# CI path filtering

`.github/workflows/ci.yml` classifies the files a pull request changes and runs
only the jobs those paths affect. Push to `main` and `workflow_dispatch` always
run the full matrix.

The classifier is `scripts/ci_paths.py`. Its `classify()` function is a pure
function of the changed paths, so the matrix below is unit-tested by
`tests/test_ci_paths.py` (`make ci-check`).

## Categories

| Category | Paths |
|---|---|
| `docs_only` | Every changed file is Markdown (`**/*.md`), under `docs/`, `assets/`, `recipes/`, `.github/ISSUE_TEMPLATE/`, or is `LICENSE`. |
| `host` | Shared host code: `src/**` outside the platform directories below, plus the platform headers the host test binary includes (`src/metal/metal_smallbox.hpp`, `src/models/inkling/cuda/model.hpp`, `src/models/ergo/cuda/cpu_expert.hpp`, `src/models/qwen4/rocm/nvfp4_gfx11.hpp`, `src/models/qwen4/rocm/cold_moe_offload.hpp`, `src/vulkan/spv_builder.hpp`, `src/vulkan/vulkan_mobile_plan.hpp`). Also `tests/test_host.cpp`, `tests/test_host_coverage.inc`, `tests/test_expert_offload.inc`, `tests/test_spec*.cpp`, `tests/test_ultralight_dash.cpp`, `tools/**`, `third_party/**`, `Makefile`, and `bench/**`. |
| `metal` | `src/metal/**`, `src/models/*/metal/**`, `tests/test_metal_kernels.mm`. |
| `cuda` | `src/cuda/**`, `src/*.cu`, `src/*.cuh`, `src/models/*/cuda/**`, `tests/*.cu`. |
| `rocm` | `src/rocm/**`, `src/models/*/rocm/**`, `tests/*.hip`. |
| `vulkan` | `src/vulkan/**`, `tests/test_vulkan_kernels.cpp`. |
| `windows` | `src/win32_compat.hpp`, `src/vulkan/vulkan_win32_loader.hpp`. |
| `workflows` | `.github/workflows/**`, `scripts/ci_paths.py`. |

`docs_only` is true only when **every** changed file is a docs path. A PR that
mixes a Markdown edit with code is not docs-only.

## Job matrix

| Job | Runs when (on a pull request) |
|---|---|
| `linux-nocuda` | `host` or `workflows` |
| `macos-host` | `host` or `metal` or `workflows` |
| `linux-asan` | `host` or `workflows` |
| `linux-coverage` | `host` or `workflows` |
| `macos-coverage` | `host` or `metal` or `workflows` |
| `windows-mingw` | `host` or `windows` or `workflows` |
| `linux-rocm-compile` | `host` or `rocm` or `workflows` |

A `docs_only` PR skips every build and test job. `ci-gate` is the single
aggregate check to require in branch protection: it runs with `if: always()`,
depends on every job, and fails only when a needed job failed or was cancelled
(skipped jobs pass).

`cuda` and `vulkan` are classified for future CUDA/Vulkan jobs; no current job
consumes them.

## Running the classifier locally

```sh
# Classify an explicit list of paths
python3 scripts/ci_paths.py src/metal/metal_smallbox.hpp

# Classify the files a branch changes against main
python3 scripts/ci_paths.py --base origin/main --head HEAD

# Print the full matrix (what push to main and workflow_dispatch use)
python3 scripts/ci_paths.py --full
```

## Host test filtering

`tests/test_host` accepts:

- `--filter <substring>` — run only tests whose name contains the substring.
- `--list` — print the matching test names (one per line) and exit.
- `--help` — print usage.

With no arguments it runs the whole suite, so `make test` is unchanged. A
`--filter` that matches no test prints a message to stderr and exits `2`.

```sh
./tests/test_host --list
./tests/test_host --filter metal
make test-host-filter FILTER=metal
```

## Validating the workflow

`make ci-check` runs the classifier and workflow unit tests, including a YAML
syntax check of `.github/workflows/ci.yml`. The `changes` job runs it on every
PR before classifying paths.
