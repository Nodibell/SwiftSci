# Testing, validation, and benchmarks

This suite checks SwiftSci results against independent answers and measures completed work under declared conditions. It separates library tests, tests of the benchmark machinery, numerical conformance, and performance comparisons. Benchmark code is development tooling and is not part of a public library product.

The [structure map](#suite-structure) connects the execution flow to its owning folders. The [component definitions](#component-definitions) describe those responsibilities. [Run locally](#run-locally) contains the commands, and [complete suite acceptance](#complete-suite-acceptance) describes execution tiers and failure handling.

## Suite structure

The boxes group components by their location under `Benchmarks/`. Arrows show the flow of inputs and results, not directory nesting. Rounded nodes link to definitions below. Some Markdown viewers disable [Mermaid click links](https://mermaid.js.org/syntax/flowchart.html#interaction), so the same destinations appear beneath the diagram.

```mermaid
flowchart TB
	subgraph fixtures["Fixtures/"]
		inputs([Versioned input data])
		answers([Published and generated reference answers])
	end
	subgraph specs["Specs/"]
		datasets([datasets/])
		workloads([workloads/])
		profiles([profiles/ and acceptance.json])
	end
	subgraph tools["Tools/"]
		prepare([Fixture preparation and independent references])
		runner([Build and run controller])
		audit([Acceptance and evidence audit])
		reports([Reports and comparisons])
	end
	swift([Worker/ with Support/])
	python([Python/])
	runs([Runs/ local evidence])

	inputs --> prepare
	answers --> prepare
	datasets --> prepare
	workloads --> prepare
	prepare --> runner
	profiles --> runner
	runner --> swift
	runner --> python
	swift -->|Validated results or recorded failures| runs
	python -->|Validated results or recorded failures| runs
	runs --> audit
	profiles --> audit
	audit --> reports

	click inputs href "#fixtures-and-reference-answers" "Input provenance and reference answers"
	click answers href "#fixtures-and-reference-answers" "Independent reference answers"
	click datasets href "#experiment-specifications" "Dataset manifests"
	click workloads href "#experiment-specifications" "Operation and measurement contracts"
	click profiles href "#experiment-specifications" "Profiles and execution policy"
	click prepare href "#preparation-and-reference-evaluation" "Fixture preparation and independent reference evaluation"
	click runner href "#build-and-run-controller" "Build and execution ownership"
	click swift href "#workers-and-output-validation" "Swift worker and support protocol"
	click python href "#workers-and-output-validation" "Python comparison worker"
	click runs href "#run-evidence" "Local run artifacts"
	click audit href "#acceptance-and-reporting" "Acceptance and evidence audit"
	click reports href "#acceptance-and-reporting" "Reporting and comparison rules"
```

Diagram destinations: [fixtures and answers](#fixtures-and-reference-answers), [specifications](#experiment-specifications), [preparation](#preparation-and-reference-evaluation), [controller](#build-and-run-controller), [workers](#workers-and-output-validation), [evidence](#run-evidence), and [acceptance and reports](#acceptance-and-reporting).

Output validation happens inside each worker. It has no separate pipeline folder. The Swift worker uses [Support/Protocol.swift](Support/Protocol.swift), and Python adapters validate their outputs before returning responses. Several orchestration steps share `Tools/` (including [scientific_validation_suite.py](Tools/scientific_validation_suite.py) for scientific accuracy-gated validation and rolling-origin time-series backtests). Generated inputs and run evidence belong to local working directories rather than committed fixture sources, while versioned release evidence indexes live under [Reports/](Reports/) (latest: [Reports/v3.15.0/](Reports/v3.15.0/README.md)).

### Benchmark suite catalog

| Family | Entry points & guides | Scope |
| --- | --- | --- |
| Unified CLI facade | [bench.py](Tools/bench.py), [suite_cli.py](Tools/suite_cli.py), [pyproject.toml](pyproject.toml) | Single entry point (`list`, `doctor`, `build`, `run`, `accept`, `scientific`, `compare-engines`, `controls`, `trial`, `release-gate`) and unified `uv` environment |
| Standardized contracts, conformance & sweeps | [bench.py](Tools/bench.py), [acceptance.py](Tools/acceptance.py), [comparison_suite.py](Tools/comparison_suite.py), [sweeps.py](Tools/sweeps.py) | `31` profiles (`cpu`, `apple`, `sweep`), `219` datasets, `68` workload contracts against pandas/NumPy, Polars, DuckDB, and [Python MLX](MLX-COMPARISONS.md) |
| Scientific accuracy-gated validation | [scientific_validation_suite.py](Tools/scientific_validation_suite.py), [scientific_reference_worker.py](Python/scientific_reference_worker.py) | `39` scientific workloads + `3` rolling-origin time-series backtests (Holt-Winters, ARIMA/SARIMA/AutoARIMA, ML, PCA/KMeans, TreeSHAP, Stats, SwiftLLM KV-cache ablation) |
| Pretrained Llama, GGUF & `llama.cpp` diagnostics | [pretrained guide](Fixtures/pretrained/README.md), [generation](Fixtures/pretrained/GENERATION.md), [llama.cpp](Fixtures/pretrained/LLAMA-CPP.md), [check_pretrained_inspection.py](Tests/check_pretrained_inspection.py) | Synthetic CPU preflight controls plus opt-in Llama 3.2 1B BF16 inspection, MLX-LM generation/precision sweeps, and GGUF / `llama.cpp` comparison |
| Core ML & memory-budget trial harnesses | [CoreMLInference](CoreMLInference/README.md), [BoundedInference](BoundedInference/README.md), [FusedPreprocessingTrial](FusedPreprocessingTrial/README.md), [MixedWorkloads](MixedWorkloads/README.md), [PersistentModelTrial](PersistentModelTrial/README.md) | Isolated `CoreMLPredictor`, matrix pool, `CoreMLBatchPipeline` concurrency/backpressure, fused imputation/scaling/packing, and shared `MemoryBudget` trials |
| Archived baselines & release evidence | [ProductionDefault-20261001](Baselines/ProductionDefault-20261001/README.md), [DataFrameOptimization](Results/DataFrameOptimization/README.md), [Reports/v3.15.0](Reports/v3.15.0/README.md) (earlier: `v3.13.1`–`v3.14.0`) | Historical baselines, hash-locked DataFrame optimization records, legacy retirement ledger ([legacy-inventory.json](Specs/legacy-inventory.json)), and per-release evidence |

## Component definitions

### Fixtures and reference answers

[Fixtures/](Fixtures/) owns bundled source data, provenance, licenses, generators, and frozen reference artifacts. Published answers, analytic calculations, and independent high-precision implementations provide the expected values. Agreement between SwiftSci and pandas alone does not establish correctness.

| Fixture family | Purpose and definition |
| --- | --- |
| Deterministic tables | Fixed formulas and checksums for repeatable sizes. [Dataset manifests](Specs/datasets/) identify inputs, and [datasets.py](Tools/datasets.py) generates tables. |
| NIST univariate | Published mean and standard deviation, with variance derived from standard deviation. [NIST fixture contract](Fixtures/nist/README.md). |
| NIST regression and ANOVA | Separate original-decimal conformance from accuracy on binary64 inputs. [Numerical fixture contracts](Fixtures/nist-models/README.md). |
| Public data | H2O-derived grouping distributions and UCI wine preprocessing. [Public dataset provenance](Fixtures/public-data.md). |
| Supervised data | Frozen, duplicate-safe splits, train-only preprocessing, and complete held-out outputs for wine and WDBC. [Supervised dataset guide](Fixtures/supervised/README.md). |
| Exact and controlled models | Declared PCA, classification, inference, clustering, filtering, search, and explanation calculations. [Exact models](Fixtures/exact-models/README.md) and [controlled models](Fixtures/controlled-models/README.md). |
| Neural inference | Fixed weights, complete logits, cache behavior, and public parameter loading on explicit CPU and GPU paths. [Fixed decoder contract](Fixtures/neural/README.md). |
| Vision preprocessing | Normalized image layout, grayscale expansion, analytic constant resize, and padding. [Vision fixture contract](Fixtures/vision/README.md). |
| Dataframe-to-tensor integration | Row alignment, feature order, precision, mutation isolation, and bounded stage and size sweeps. [Boundary fixture contract](Fixtures/boundary/README.md). |
| Public scientific and model workflows | Typed CSV, filter/join/matrix/OLS integration, training-only preprocessing, and fresh-process native/Core ML persistence diagnostics. [Workflow contracts and limits](Fixtures/workflows/README.md). |

Model conformance checks declared calculations. It does not establish trained-model quality, clinical utility, or accuracy on unseen application data.

### Experiment specifications

[Specs/](Specs/) holds the records that define each experiment. A case pairs one dataset with one workload. A profile selects cases and their execution settings.

| Location | Responsibility |
| --- | --- |
| [datasets/](Specs/datasets/) | Input identity, provenance, generator version, byte count, checksum, and reference links. |
| [workloads/](Specs/workloads/) | Operation semantics, timing boundary, output representation, and numerical tolerances. |
| [profiles/](Specs/profiles/) | Cases, warmups, measured samples, independent process batches, and timeouts. |
| [schemas/](Specs/schemas/) | JSON schemas for serialized specifications and worker records. Runtime checks also live in the controller and worker implementations. |
| [acceptance.json](Specs/acceptance.json) | Canonical profile coverage, CPU, Apple, and sweep tiers, plus explicitly deferred work. |
| [legacy-inventory.json](Specs/legacy-inventory.json) | Historical ledger mapping retired legacy workloads to standardized replacements or retired research dispositions. |

[contracts.py](Tools/contracts.py) validates specifications and computes experiment identities. The resolved plan records dataset and workload definitions with the source and engine identities. A changed operation or measurement boundary requires a new workload contract.

### Preparation and reference evaluation

[Tools/datasets.py](Tools/datasets.py) verifies or generates inputs and dispatches independent reference evaluation. Specialized fixture and reference modules also live in [Tools/](Tools/). Fixture-specific regeneration scripts remain beside their data in `Fixtures/`.

[Data/standardized/](#local-artifacts) holds prepared inputs locally. Preparation verifies their checksums. Corrupt cached data causes a failure rather than silent replacement. Expected output bytes are produced outside the measured operation and retained with the run.

### Build and run controller

[Tools/bench.py](Tools/bench.py) exposes `prepare`, `build`, `run`, `certify`, `audit`, `report`, `compare`, and `inventory`. [Tools/runner.py](Tools/runner.py) owns build snapshots, resolved plans, worker processes, repetitions, and incremental result records.

The builder copies tracked files into a separate directory and builds a Release executable. It verifies source and binary fingerprints and rejects coverage-instrumented executables. The `build-for-testing` action compiles targets without executing the library test suite.

Benchmark builds explicitly set `MTL_FAST_MATH=NO`, `MTL_MATH_MODE=SAFE`, and `MTL_MATH_FP32_FUNCTIONS=PRECISE`. Xcode's default fast-math settings can change rounding in precompiled MLX attention and rotary kernels, which can change greedy token selection. These settings control this Xcode build; they do not change MLX runtime JIT options, explicit `fast::` calls, or builds made by downstream applications.

The worker's `.build.json` records the requested Metal settings and SHA-256 fingerprints of the precompiled Metal libraries beside the executable and in adjacent resource bundles. The resolved run plan retains that record. Run planning rejects missing provenance or added, removed, or changed libraries and requires a rebuild. Existing workers created before this record was added must be rebuilt. Archived run evidence remains unchanged.

For a separate Xcode test or application build, pass the same three settings to `xcodebuild` and inspect its Metal compiler commands. Resource hashes identify the compiled bytes; they do not prove a numerical error bound or guarantee exact agreement across devices and toolchains.

The runner starts a fresh process for each case, engine, and batch. Each process performs its configured warmups and measured samples. Builds and runs use a checkout-level lock. Other applications can still compete for CPU, GPU, and memory resources.

### Workers and output validation

[Worker/](Worker/) contains Swift adapters that call SwiftSci APIs. [Support/](Support/) defines the Swift request, sample, and response protocol, verifies input bytes, and checks complete numerical outputs.

[Python/standard_worker.py](Python/standard_worker.py) dispatches the comparison implementations in [Python/](Python/). The engine name `pandas` includes NumPy, SciPy, PyArrow, and other declared implementations where the operation requires them. It does not mean every calculation uses pandas.

Both workers validate every output element against independent expected values. Shape, row order, target alignment, and device requirements form part of the relevant contracts. Each numerical workload declares its absolute and relative tolerances. Parquet output receives an additional independent readback check.

Workers keep outputs alive through the end timestamp. Reference evaluation and answer comparison happen outside timing. GPU workloads explicitly select the device and complete the required evaluation and synchronization. The NumPy comparator runs on CPU, so those comparisons do not establish matched GPU performance.

### Run evidence

Each local run directory contains the following records:

| Artifact | Contents |
| --- | --- |
| `run.json` | Resolved plan, source and binary identities, environment, events, samples, and summaries. |
| `events.jsonl` | Incremental records of completed worker attempts. |
| `*.request.json` and `*.response.json` | Exact worker requests and responses, including sample metadata or failures. |
| `*.expected.f64` | Expected numerical output bytes used for validation. |
| `*.log` | Worker diagnostics and failure details. |
| `certificate.json` | Run checksum, contract identity, source identity, case identities, validated sample count, and status. |
| `acceptance.json` | Cross-profile coverage and outcomes, written in the parent directory of an acceptance run. |

A run directory is never overwritten. Incomplete evidence, crashes, timeouts, and wrong answers cannot produce a passing certificate. A certificate is an unsigned local conformance record for its declared workloads. It does not imply NIST endorsement or third-party accreditation.

### Acceptance and reporting

[Tools/acceptance.py](Tools/acceptance.py) prepares and executes every profile selected by [the acceptance policy](Specs/acceptance.json). It continues after failed profiles and distinguishes recorded worker failures from missing evidence or infrastructure failures. Source and specification identities must remain unchanged throughout acceptance.

[Tools/reporting.py](Tools/reporting.py) audits recorded runs, summarizes samples, and compares compatible experiments. The report uses a median within each process, followed by a median of those process medians. It preserves every sample and does not trim outliers. Unresolved timings cannot support a speedup ratio.

[Tools/sweeps.py](Tools/sweeps.py) reports the bounded conversion, prepared-computation, and full-pipeline sweeps. Whole-process peak resident memory, logical source bytes, and logical tensor bytes are separate measurements. None is an operation-specific allocation count.

Comparison requires compatible experiment contracts, environments, reference-engine versions, and case coverage. A passing correctness check is required before a measurement can support a performance comparison. Diagnostic timings do not establish a formal performance baseline.

## Tests and continuous integration

| Location | What it verifies |
| --- | --- |
| [Repository Tests/](../Tests/) | Library APIs and regressions, organized by SwiftSci module. |
| [Benchmarks/Tests/](Tests/) | Fixture generation, independent references, contracts, workers, reporting, timeouts, rejection checks, and altered evidence. |
| [SwiftSciBenchmarkSupportTests](../Tests/SwiftSciBenchmarkSupportTests/) | Swift protocol validation and malformed input or output rejection. |
| [Ordinary CI](../.github/workflows/ci.yml) | A selected library test set. The workflow explicitly skips several MLX-dependent suites. |
| [Benchmark conformance CI](../.github/workflows/benchmark-conformance.yml) | Benchmark controller tests, legacy coverage reconciliation, and the complete CPU acceptance tier. Evidence is retained even when a run fails. |

Explicit Metal diagnostics and larger sweeps run on an identified Apple silicon host through the same acceptance command. The CPU tier still uses the macOS Swift build. It is not a promise of cross-platform support. Shared-runner timings do not gate performance.

## Local artifacts

`Benchmarks/Data/standardized/` contains prepared inputs. `Benchmarks/Runs/` contains local run evidence. Both are generated working data, so their definitions are linked here instead of linking to run directories that may not exist in a clean checkout.

Build snapshots, build records, logs, and products live under `~/Library/Caches/SwiftSci/standardized-benchmarks/` by default. They are outside the repository checkout.

## Core ML and memory-budget trials

Five opt-in trial harnesses isolate Core ML execution, packed preprocessing, and `MemoryBudget` admission behavior outside the standardized `bench.py` profiles:

| Trial | Guide | What it measures |
| --- | --- | --- |
| Core ML inference qualification | [CoreMLInference/README.md](CoreMLInference/README.md) | `CoreMLPredictor` vs native CPU/GPU `LinearRegression`, model load vs inference, compute-policy placement (`--sweep`, `--samples`) |
| Bounded inference | [BoundedInference/README.md](BoundedInference/README.md) | Serial Core ML API vs `CoreMLBatchPipeline` (`1–4` admitted batches, `--smoke` or `--sustained`) |
| Fused preprocessing trial | [FusedPreprocessingTrial/README.md](FusedPreprocessingTrial/README.md) | `StandardPreprocessingPlan` fused imputation + standard scaling + row-major packing (`run.py`, `run_coreml.py`) |
| Mixed workloads | [MixedWorkloads/README.md](MixedWorkloads/README.md) | Concurrent CPU preprocessing, MLX GPU regression, and Core ML inference sharing one `MemoryBudget` (`--smoke` or full matrix) |
| Persistent model admission trial | [PersistentModelTrial/README.md](PersistentModelTrial/README.md) | Retained Core ML sessions (`CoreMLBatchPipeline.withSession`) vs chunk reload under fixed capacity partitions (`--smoke` or full matrix) |

Build the Release worker first (`bench.py build`; default worker path is resolved automatically by `bench.py trial`). `CoreMLInference/run.py` and `FusedPreprocessingTrial/run.py` require only the worker and a fresh output directory; the Covertype Core ML trials (`BoundedInference`, `FusedPreprocessingTrial/run_coreml.py`, `MixedWorkloads`, `PersistentModelTrial`) also take `--models` and `--raw` (see [Covertype preparation](FusedPreprocessingTrial/README.md#covertype-and-core-ml-workflow)):

```bash
uv run --project Benchmarks python Benchmarks/Tools/bench.py trial coreml --output Benchmarks/Runs/coreml-qual-01
uv run --project Benchmarks python Benchmarks/Tools/bench.py trial fused --output Benchmarks/Runs/fused-prep-01
uv run --project Benchmarks python Benchmarks/Tools/bench.py trial bounded --models "$models_dir" --raw "$raw_covertype" --smoke
uv run --project Benchmarks python Benchmarks/Tools/bench.py trial mixed --models "$models_dir" --raw "$raw_covertype" --smoke
uv run --project Benchmarks python Benchmarks/Tools/bench.py trial persistent --models "$models_dir" --raw "$raw_covertype" --smoke
```

## Archived baselines and retired legacy runners

- [Baselines/ProductionDefault-20261001/](Baselines/ProductionDefault-20261001/README.md) preserves the initial 10,300-sample `production-default` reference run.
- [Results/](Results/README.md) preserves archived historical studies including the hash-locked [DataFrameOptimization/](Results/DataFrameOptimization/README.md) artifacts.
- [Reports/](Reports/) indexes published release evidence and SHA-256 verification archives per release: [v3.15.0](Reports/v3.15.0/README.md), [v3.14.0](Reports/v3.14.0/README.md), [v3.13.3](Reports/v3.13.3/README.md), [v3.13.2](Reports/v3.13.2/README.md), [v3.13.1](Reports/v3.13.1/README.md). `3.15.1` changed only metrics and published no new benchmark evidence.
- [Specs/legacy-inventory.json](Specs/legacy-inventory.json) maps retired `--research` scripts (`Swift/`, `CSVAcceleration/`, legacy `Python/` scripts) to standardized replacements or retired research dispositions. Active `--research` runners have been removed; use [Tools/bench.py](Tools/bench.py) and [Tools/scientific_validation_suite.py](Tools/scientific_validation_suite.py) for new benchmarks.

Kiraa is an unofficial research reference with known bugs. It is neither an independent correctness oracle nor a supported standardized engine. Trained-model quality, unmatched algorithms, long-context inference, and physical zero-copy claims remain outside the current conformance scope.

## Run locally

Use an Apple silicon Mac with Xcode selected and Python 3.12 or newer. Run these commands from the repository root. The initial dependency installation and Swift package resolution require network access; prepared datasets require none.

### With `uv` (recommended)

[Benchmarks/pyproject.toml](pyproject.toml) unifies the pinned standardized stack with optional `comparison` (`Polars`, `DuckDB`), `mlx` (`mlx`, `mlx-metal`), and `scientific` (`scikit-learn`, `statsmodels`, `shap`) extras in one `Benchmarks/.venv` environment (tested on Python 3.13/3.14 on macOS arm64 with prebuilt wheels):

```bash
uv sync --project Benchmarks --python 3.14 --all-extras
uv run --project Benchmarks python Benchmarks/Tools/bench.py doctor
uv run --project Benchmarks python Benchmarks/Tools/bench.py list
uv run --project Benchmarks python Benchmarks/Tools/bench.py build

# Fast smoke run (default Release worker is resolved automatically):
uv run --project Benchmarks python Benchmarks/Tools/bench.py prepare --profile smoke
uv run --project Benchmarks python Benchmarks/Tools/bench.py run --profile smoke --engines swiftsci,pandas --output Benchmarks/Runs/smoke-01
uv run --project Benchmarks python Benchmarks/Tools/bench.py audit Benchmarks/Runs/smoke-01
uv run --project Benchmarks python Benchmarks/Tools/bench.py report Benchmarks/Runs/smoke-01

# Unified unit tests + end-to-end release gate (emits summary.json):
POLARS_MAX_THREADS=1 uv run --project Benchmarks python -m unittest discover -s Benchmarks/Tests
uv run --project Benchmarks python Benchmarks/Tools/bench.py release-gate
```

Other unified subcommands under `bench.py`:

```bash
uv run --project Benchmarks python Benchmarks/Tools/bench.py accept --tier cpu --check-baseline
uv run --project Benchmarks python Benchmarks/Tools/bench.py scientific
uv run --project Benchmarks python Benchmarks/Tools/bench.py compare-engines
uv run --project Benchmarks python Benchmarks/Tools/bench.py controls --kind pretrained
```

`bench.py` automatically resolves the default Release worker and `Benchmarks/.venv` interpreter when omitted, and still accepts explicit `--swift-worker`, `--python`, and `--output`. The standalone CI requirements files (`Benchmarks/Python/requirements-*.txt`) and separate `.venv-llm` / `gguf-venv` environments remain unchanged for GitHub Actions and Llama diagnostics.

### With standard `venv` and `pip`

```bash
python3 -m venv Benchmarks/.venv-standardized
Benchmarks/.venv-standardized/bin/python -m pip install -r Benchmarks/Python/requirements-standardized.txt
POLARS_MAX_THREADS=1 Benchmarks/.venv-standardized/bin/python -m unittest discover -s Benchmarks/Tests
Benchmarks/.venv-standardized/bin/python Benchmarks/Tools/bench.py prepare --profile smoke
Benchmarks/.venv-standardized/bin/python Benchmarks/Tools/bench.py build
```

Choose a new output directory for every run. Existing evidence is never overwritten. Rebuild after changing sources or after another Xcode command replaces the worker in the same derived-data directory. A binary checksum mismatch requires a rebuild; do not edit the build record. The builder copies Git-tracked files, including staged additions and their working contents, into a separate cache directory. Stage new source files before building. This excludes untracked cloud-sync duplicate files without changing the checkout. Xcode uses the package-level Release `build-for-testing` action with `-enableCodeCoverage NO` and dependencies pinned in `Package.resolved`. This compiles the targets without running the test suite. The generated Swift package scheme can ignore coverage settings during a plain `build` action. The builder and run planner inspect the actual Mach-O binary and reject LLVM profiling or coverage sections. A compiler setting alone is not proof that instrumentation is absent. It permits package plugins for this invocation only.

## Optional Python MLX comparison

The `mlx` engine executes the fixed decoder and dataframe-to-tensor contracts on the fixture-selected CPU or Metal GPU. [Run MLX comparisons](MLX-COMPARISONS.md) describes installation, supported cases, synchronization, and interpretation. Independent high-precision answers remain the correctness reference. Python MLX is an additional implementation, not an independent oracle for the MLX backend shared with Swift.

## Matched CSV comparisons

[CSV read v2](Specs/workloads/csv-read-v2.json) supplies every engine the same complete column schema. Type inference is excluded from this workload. The resolved schema is part of the experiment identity, reaches every worker in its request, and must match each worker's actual output types. Validation and canonical export occur outside the timed interval. File opening, parsing, and full native output materialization occur inside it.

CSV read v1 mixed Swift inference with provided schemas in the reference engines. Its historical cross-engine ingestion timings are unmatched and cannot support parser performance rankings. The planner rejects new v1 runs. Existing profiles use v2; historical evidence retains its original contract and fingerprints. An inference benchmark needs a separate contract with inference included for every engine.

The v2 [streaming read](Specs/workloads/csv-stream-read-v2.json), [streaming filter](Specs/workloads/csv-stream-filter-v2.json), [streaming group](Specs/workloads/csv-stream-group-v2.json), and [wine preprocessing](Specs/workloads/wine-pipeline-v2.json) contracts also supply complete native schemas. Before warmups, each worker reads the input with the same options used during timing, checks actual input types and row counts, and releases the raw preflight data. Streaming preflight checks every chunk. Each timed sample repeats ingestion and the complete transformation; its full output remains alive through the end timestamp. Input preflight, complete output validation and canonical export occur outside timing. These are warm-cache comparisons. Swift and pandas implement the chunked contracts; Polars and DuckDB participate in the wine contract. Historical v1 cross-engine timings mixed ingestion responsibilities and cannot support performance rankings. The planner rejects new v1 runs.

Sort comparisons require the same precision, ordering, stable ties, full rows and columns, and output materialization. Native CPU parallelism and internal algorithms may differ under `production-default`; this mode does not claim identical worker counts or physical-core placement.

## Optional comparison engines

Polars and DuckDB use the same dataset, workload, materialized-output, and evidence contracts as the Swift and Python workers. Install [requirements-comparison.txt](Python/requirements-comparison.txt) to enable them. The standard environment remains sufficient for Swift/Python qualification.

[Compare SwiftSci with Polars and DuckDB](COMPARISON-ENGINES.md) describes setup, the complete comparison command, supported overlap, and measurement limits. Use `--engines swiftsci,pandas,polars,duckdb` with compatible profiles. Unsupported operations fail during planning; the runner does not silently drop them.

The `tabular-smoke` and `tabular-migration` profiles select the 19 supported migration cases. The full `migration` profile retains all 36 cases for Swift/Python. Benchmark conformance CI installs the comparison dependencies and validates both new workers against tabular, public-data, and NIST smoke cases. Larger performance comparisons remain local runs.

## Profiles and supported operations

All `31` standardized profiles declared under [Specs/profiles/](Specs/profiles/) and [Specs/acceptance.json](Specs/acceptance.json):

| Profile | Tier | Cases | Warmups / samples | Processes | Scope |
| --- | --- | ---: | ---: | ---: | --- |
| `smoke` | `cpu` | 14 | 0 / 1 | 1 | Small (`129` rows) 11 DataFrame/stats ops + 3 NIST quick checks |
| `standard` | `sweep` | 14 | 2 / 5 | 3 | `100,000` rows, 11 DataFrame/stats ops + 3 NIST checks |
| `extended` | `sweep` | 14 | 2 / 5 | 3 | `1,000,000` rows, 11 DataFrame/stats ops + 3 NIST checks |
| `certification` | `cpu` | 27 | 0 / 1 | 1 | All 9 NIST univariate datasets (mean, sample variance, sample stddev) |
| `nist` | `sweep` | 27 | 2 / 5 | 3 | Repeated timing and precision sweep on all 9 NIST univariate datasets |
| `migration-smoke` | `cpu` | 36 | 0 / 1 | 1 | Quick check of mixed types, joins, streaming CSV, Parquet, stats, SQLite |
| `migration` | `sweep` | 36 | 2 / 5 | 3 | Full 36-case Swift/Python migration suite |
| `tabular-smoke` | `sweep` | 19 | 0 / 1 | 1 | 19-case shared Swift/pandas/Polars/DuckDB smoke check |
| `tabular-migration` | `sweep` | 19 | 2 / 5 | 3 | 19-case shared 4-engine tabular timing suite |
| `public-smoke` | `cpu` | 11 | 0 / 1 | 1 | `257` H2O-style synthetic rows + `1,599` UCI red-wine rows |
| `public-data` | `sweep` | 11 | 2 / 5 | 3 | `100,000` H2O-style rows + `1,599` UCI red-wine pipeline (`4` engines) |
| `dataframe-conformance` | `cpu` | 24 | 1 / 2 | 1 | Exact ints, nulls vs NaN, stable sort, grouping, functional replace, matrices |
| `numerical-conformance` | `cpu` | 19 | 0 / 1 | 1 | 8 NIST OLS + 11 ANOVA datasets against original decimal references |
| `numerical-binary64` | `cpu` | 19 | 0 / 1 | 1 | Same 19 NIST OLS/ANOVA inputs against exact binary64 references |
| `supervised-conformance` | `cpu` | 6 | 1 / 2 | 1 | Frozen Wine/WDBC splits, train-only scaling, OLS/logistic regression |
| `model-conformance` | `cpu` | 3 | 0 / 1 | 1 | Exact synthetic PCA and multinomial Naive Bayes contracts |
| `controlled-conformance` | `cpu` | 10 | 1 / 2 | 1 | Supplied-weight inference, KMeans, Kalman, cosine search, exact SHAP |
| `vision-conformance` | `cpu` | 8 | 1 / 2 | 1 | Normalized NCHW/HWC layout, gray expansion, bilinear resize, padding |
| `boundary-cpu-conformance` | `cpu` | 4 | 1 / 2 | 1 | CPU DataFrame-to-tensor values, alignment, dtype, mutation isolation |
| `boundary-conformance` | `apple` | 6 | 1 / 2 | 1 | CPU and Metal DataFrame-to-tensor conformance |
| `boundary-sweep` | `sweep` | 54 | 1 / 2 | 1 | Stage (`conversion`, `prepared`, `pipeline`) × size/width/dtype sweep |
| `neural-cpu-conformance` | `cpu` | 5 | 1 / 2 | 1 | Fixed Float32 transformer decoder logits on MLX CPU |
| `neural-conformance` | `apple` | 12 | 1 / 2 | 1 | Fixed Float32 decoder logits on MLX CPU and Metal GPU |
| `neural-loader-conformance` | `apple` | 2 | 1 / 2 | 1 | Public `TransformerDecoder` weight-loading parameter replacement diagnostics |
| `neural-shaped-cpu-conformance` | `cpu` | 6 | 1 / 3 | 1 | Wider decoder (`16/32`) and longer context (`8–128` tokens) on CPU |
| `neural-shaped-conformance` | `apple` | 12 | 1 / 3 | 1 | Wider decoder and longer context conformance on CPU and Metal GPU |
| `scientific-workflow` | `cpu` | 4 | 0 / 2 | 1 | End-to-end CSV read, filter, join, matrix, OLS workflows |
| `persisted-workflow` | `cpu` | 6 | 0 / 2 | 1 | Training-only preprocessing, native reload, Core ML export in fresh process |
| `metric-conformance` | `cpu` | 2 | 0 / 1 | 1 | Multiclass one-vs-rest ROC-AUC, average precision and ROC curves against exact rationals |
| `persisted-classification` | `cpu` | 3 | 0 / 2 | 1 | `[Imputer, StandardScaler]` + decision tree: fit, `PipelineArtifact` and Core ML in a fresh process |
| `persisted-estimators` | `cpu` | 8 | 0 / 1 | 1 | Bit-identical fresh-process reload of eight 3.16 estimators |

The first three profiles each contain 11 table workloads and three NIST checks. All four adapters support CSV read, numeric filtering, stable sorting, grouped sum, matrix export, target-vector export, standard scaling, min-max scaling, mean, sample variance and sample standard deviation. The `pandas` adapter uses pandas for dataframe work and NumPy for numerical work.

The table generator has fixed integer formulas, exact quarter fractions, fixed column order and line endings. Each size has a committed SHA-256 and byte count. `prepare` fails if an existing cached file is corrupt. It never silently replaces bad data. The nine unchanged NIST univariate fixtures cover varied scales and numerical difficulty. Mean and standard deviation use published answers; variance references are derived from those standard deviations. See [NIST coverage and tolerances](Fixtures/nist/README.md).

The original table profiles cover finite numeric data and one grouping key. The certification and NIST profiles each contain 27 numerical cases, using dataset-specific tolerances recorded in the resolved plan. `extended` increases size; it does not yet add nulls, text, skewed distributions, H2O or Kiraa. Unsupported engine names fail explicitly. Historical Kiraa comparisons remain under `Results/DataFrameOptimization`. The Kiraa development build used here is unofficial and has known bugs. It remains an optional experimental reference, never an accuracy oracle or production baseline. It is not a supported standardized engine.

The migration profiles add streaming CSV, mixed numeric/string/Boolean types, joins, Parquet, multi-output grouping, row reductions, correlations, hypothesis tests, regression metrics, ROC-AUC, encoders, SQLite ingestion, RAG summaries and pooling/Dice workloads. Each profile declares 36 cases. Read its resolved plan for the exact input size and operation boundary. The `pandas` adapter also uses SciPy, PyArrow and SQLite where the workload requires them. Parquet interoperability regression tests also cover nulls; the timed migration fixtures do not. These profiles complement the original profiles; they do not replace the NIST checks.

```bash
uv run --project Benchmarks python Benchmarks/Tools/bench.py inventory
uv run --project Benchmarks python Benchmarks/Tools/bench.py prepare --profile migration-smoke
uv run --project Benchmarks python Benchmarks/Tools/bench.py run \
  --profile migration-smoke --engines swiftsci,pandas \
  --output Benchmarks/Runs/migration-smoke-01
uv run --project Benchmarks python Benchmarks/Tools/bench.py audit Benchmarks/Runs/migration-smoke-01
```

`inventory` reconciles 133 legacy result rows and two diagnostics with standardized workloads or explicit research dispositions. A row marked as migrated identifies its replacement contract; it does not certify historical output. The legacy `--research` runner has been removed in the v3.13.2 cleanup; new learned-model, forecasting, and explainability comparisons live in `Benchmarks/Tools/scientific_validation_suite.py`.

To run the larger profile, prepare it first and change `--profile` and the output directory. Close competing CPU/GPU workloads and keep power conditions consistent before taking performance measurements. The controller serializes its own builds and runs within this checkout; it cannot prevent other applications or checkouts from consuming resources.

The numerical profiles extend coverage to CPU model fitting and balanced ANOVA. They distinguish original decimal conformance from arithmetic accuracy on binary64 inputs. Difficult cases remain in the profiles even when they fail. Read the [numerical fixture contracts](Fixtures/nist-models/README.md) before interpreting results. These profiles are diagnostic, not performance baselines or a claim of library-wide certification.

The `model-conformance` profile checks exact synthetic PCA and Naive Bayes contracts. Its [fixture documentation](Fixtures/exact-models/README.md) explains sign-invariant comparisons, total-variance ratios and the distinction between class labels and prediction indices. It provides no model-quality claim.

The `controlled-conformance` profile exercises supplied-weight inference, one-cluster KMeans, scalar and two-state Kalman filtering, cosine search and exact two-feature explanations. Read its [contracts and limits](Fixtures/controlled-models/README.md). All ten cases retain strict answers even when an implementation fails. Repeated samples validate state reset. These diagnostic timings do not establish a formal performance baseline.

## What is measured

Each workload specification declares its timing boundary. CSV measures verified, warm-cache file parsing into a materialized frame. Filter, sort and group operations start with a prepared frame. Matrix/vector export includes conversion. Scaling includes fitting, transformation and exporting the result. Numerical reductions start with a prepared vector. Input preparation, reference evaluation and output validation are outside the timer. Synchronous operations use a synchronous dispatcher; CSV, Parquet and SQLite operations await their asynchronous APIs. Measurement contract v5 requires an uninstrumented worker and includes streaming chunk checks and independent Parquet validation. It cannot be compared with earlier measurement contracts.

Both workers retain the result through the end timestamp, then validate every output element. Sorting must preserve input order for ties. Group results are converted to numeric keys and ordered outside timing so that different native result representations can be compared. Exact workloads require exact numeric values; numerical workloads declare absolute and relative tolerances in `Specs/workloads`.

`peak_rss_bytes` is the whole worker process lifetime high-water mark, including imports, setup and validation. It is not operation allocation or logical dataframe storage.

### Production execution mode

Use `--mode production-default` with `bench.py run` for measurements under each engine's native scheduling defaults. The complete `comparison_suite.py` driver selects this mode by default. The controller clears documented BLAS, OpenMP, NumExpr, Polars and Rayon thread overrides before launching workers. DuckDB opens a connection without a thread override. Swift retains its normal GCD and Accelerate behavior. Equal access to the machine does not imply equal thread counts.

```sh
uv run --project Benchmarks python Benchmarks/Tools/bench.py run \
  --mode production-default --profile standard \
  --engines swiftsci,pandas,polars,duckdb \
  --output Benchmarks/Runs/production-standard

# Or run the full 4-engine comparison driver via the unified CLI:
uv run --project Benchmarks python Benchmarks/Tools/bench.py compare-engines \
  --output Benchmarks/Runs/comparison-01

# Summarize a boundary-sweep run directory:
uv run --project Benchmarks python Benchmarks/Tools/sweeps.py Benchmarks/Runs/boundary-sweep-01
```

Prepare the profile and build the worker first. This mode raises the profile to at least five independent process rounds and rotates engine order each round. It keeps the profile's warmups, samples, input types, tolerances and output contract. Worker responses record the thread environment and available configured pool sizes. Polars reports its pool size; DuckDB reports the connection's configured threads. Active thread use and Swift's GCD pool size remain unmeasured. Python engine records identify NumPy's linked BLAS and LAPACK backends.

On macOS, the controller requires AC power at startup and records the power source and configured power modes before and after each profile. Run one benchmark job at a time and stop competing builds or model inference. The controller lock prevents another invocation through this checkout; it cannot detect all unrelated workloads. A power change prevents a before/after performance comparison but does not invalidate checked numerical results.

The resolved contract includes the execution mode, engine order and process count. Audit rejects missing worker settings, altered contracts and unexpected scheduling. Compare rejects different modes, power settings, reference backends or configured pool sizes. Summaries retain every process median, the range and standard deviation. These values describe variability, not a statistical significance test.

`legacy-capped` retains the prior requested one-thread limits for short conformance runs. It remains the `bench.py` default so existing CI profiles retain their bounded cost. Swift can still use GCD parallelism in this mode. It is neither an equal-thread nor a single-core experiment. Historical evidence remains readable, but its contract cannot be compared directly with a new production-default run.

This change governs execution of existing workload contracts. It does not add production-sized scientific, training or LLM workflows. Resident-operation timers exclude process startup and retain materialized output. MLX workloads keep their explicit fixture device and materialization rules; selecting this mode does not silently move CPU work to the GPU. Fresh processes do not imply cold filesystem caches. Separate first-use, end-to-end workflow and memory-pressure baselines remain necessary before declaring the full production baseline complete.

The reporter takes the median within each process, then the median of those process medians. It retains all samples, reports the worst measured absolute output error, and does not trim outliers. Each worker explicitly marks durations below one microsecond as unresolved, including zero when the timer cannot distinguish its start and end. Those samples still undergo complete output validation. The reporter preserves their raw durations and suppresses a speedup ratio if either case contains any unresolved sample. This conservative threshold is not a measured clock-resolution guarantee. Smoke, migration-smoke, public-smoke and certification timings are informational.

## Certification and comparisons

```bash
uv run --project Benchmarks python Benchmarks/Tools/bench.py prepare --profile certification
uv run --project Benchmarks python Benchmarks/Tools/bench.py certify \
  --engines swiftsci,pandas --output Benchmarks/Runs/certification-01
uv run --project Benchmarks python Benchmarks/Tools/bench.py audit Benchmarks/Runs/certification-01
uv run --project Benchmarks python Benchmarks/Tools/bench.py run \
  --profile nist --engines swiftsci,pandas --output Benchmarks/Runs/nist-01
uv run --project Benchmarks python Benchmarks/Tools/bench.py audit Benchmarks/Runs/nist-01
uv run --project Benchmarks python Benchmarks/Tools/bench.py compare Benchmarks/Runs/baseline Benchmarks/Runs/candidate
```

A certificate is a local workload-conformance record. It binds the run checksum, experiment contract, source fingerprint, case identities and validated sample count. It is unsigned and does not imply NIST endorsement, third-party accreditation, or correctness of untested APIs. `audit` checks the checksum, complete case coverage, sample counts and validation status. Crashes, timeouts, missing responses and output mismatches fail the run and cannot yield a passing certificate.

`compare` takes existing run directories, not Git revisions. Build and run each revision with the same benchmark tooling and profile on the same machine. Comparisons reject different experiment contracts, environments, reference engine versions or case coverage. Inspect the recorded dependency locks and build commands before attributing a difference solely to library code. The command reports each engine's before/after ratio; it does not claim statistical significance or apply a performance gate.

`run.json` retains the resolved plan, source-file hashes, binary identity, build flags, dependency-lock hash, environment, raw samples and summaries. Per-process requests, responses and logs remain beside it. `events.jsonl` and incremental run records preserve completed work if interrupted; an interrupted run cannot pass an audit.

## CI and development

The [Benchmark conformance workflow](../.github/workflows/benchmark-conformance.yml) runs controller tests, reconciles legacy coverage, and executes every profile in the CPU acceptance tier. It retains evidence for 30 days, including failed runs. Known numerical failures keep the job failed. Shared-runner timings do not gate a PR. The normal package test suite includes `SwiftSciBenchmarkSupportTests`, which rejects invalid output, corrupt data, and malformed binary fixtures.

Add a workload by defining its semantics and tolerance, adding an independent reference and both worker implementations, then including it in a profile. Change the workload version when semantics change. Add generator versions and checksum manifests for new datasets. A faster result is usable only after its output passes validation.

The legacy `SwiftSciBenchmarks`, `Python/benchmarks.py`, `Python/accuracy_benchmarks.py`, `Python/compare.py`, `generate_fixtures.py`, and `CSVAcceleration/` harnesses are retired and removed from the active workspace (enforced by `inventory.py` / `test_inventory.py`). Preserve historical baselines (`Benchmarks/Baselines/`, `Benchmarks/Results/DataFrameOptimization/`); use audited standardized runs (`bench.py`) and `Benchmarks/Tools/scientific_validation_suite.py` for all new comparisons.

## Public workload profiles

`public-smoke` and `public-data` each contain 11 cases. Ten run the first five H2O-derived grouping queries on two key distributions. The last runs a full preprocessing workflow on all 1,599 rows of the pinned UCI red-wine dataset. Existing NIST profiles retain the 27 univariate checks. These additions do not extend NIST certification to other numerical APIs.

Prepare and run either profile with the same commands used above, replacing the profile name and output directory. Both profiles run offline after dependency installation; the small UCI source is bundled. Preparation verifies its original bytes and the derived CSV separately. No adapter downloads data during a run.

The H2O cases use an independent deterministic generator and smaller sizes. They are not an official H2O benchmark reproduction. See [public dataset provenance and workload boundaries](Fixtures/public-data.md) for query definitions, distributions and limitations. The wine case includes CSV reading, filtering, stable sorting, fitting population scaling and exporting the feature matrix, target vector and source-row IDs. Every measured result is checked against a separate Decimal reference, including target alignment. This measures descriptive preprocessing, not model training or predictive quality.

The `supervised-conformance` profile adds frozen, duplicate-safe train/validation/test splits for licensed public data. It checks train-only scaling and complete held-out regression outputs against independent high-precision references. See the [supervised dataset guide](Fixtures/supervised/README.md) for provenance, limitations and regeneration. Predictive quality and a formal performance baseline remain separate claims.

## Dataframe semantic conformance

The `dataframe-conformance` profile contains 24 bounded cases for exact integer handling, null versus NaN, stable sorting, grouping, functional replacement and logical matrix exports. Read the [input and result contract](Fixtures/dataframe/README.md) before interpreting the pandas comparison. It uses explicit compatibility conversions and reports diagnostic timings only. Prepare and run it with the same commands as the other profiles, substituting `dataframe-conformance` as the profile name.

## Fixed neural inference

The `neural-conformance` profile checks fixed Float32 decoder logits on explicitly selected MLX CPU and GPU paths. `neural-cpu-conformance` contains its CPU subset. The separate `neural-loader-conformance` profile checks complete parameter replacement through the public loader and retains failures. See the [fixed decoder contract](Fixtures/neural/README.md) for independent references, cache rules, device requirements and limits. The NumPy comparator runs on CPU; these diagnostic timings do not support matched-backend speed claims.

The [bounded decoder shape pack](Fixtures/neural-shaped/README.md) adds widths 16 and 32 and contexts through 128 tokens. Use `neural-shaped-conformance` for CPU and Metal or `neural-shaped-cpu-conformance` for CI. All complete logits use independent scalar references; cached runs also check cumulative cache lengths.

## Complete suite acceptance

`Specs/acceptance.json` assigns every canonical profile to an execution tier and names deferred coverage. `cpu` runs bounded CPU conformance, including numerical, model and supervised cases. `apple` also runs explicit Metal and loader diagnostics. `sweep` runs repeated size profiles and the bounded conversion/computation sweeps. `all` runs every profile. The inventory command separately preserves the disposition of every legacy registration; a replacement contract does not validate historical timing results.

```sh
uv run --project Benchmarks python Benchmarks/Tools/bench.py accept \
  --tier all --output Benchmarks/Runs/acceptance-unique-name

# Or mirror CI CPU acceptance + reviewed regression policy + workflow mutation challenge:
uv run --project Benchmarks python Benchmarks/Tools/bench.py accept \
  --tier cpu --check-baseline --output Benchmarks/Runs/acceptance-cpu-01
uv run --project Benchmarks python Benchmarks/Tools/bench.py controls \
  --kind workflow \
  --workflow-run Benchmarks/Runs/acceptance-cpu-01/scientific-workflow \
  --workflow-run Benchmarks/Runs/acceptance-cpu-01/persisted-workflow \
  --output Benchmarks/Runs/workflow-controls-01
```

Build the worker first with `bench.py build`. Use a new output directory for each acceptance run. The command prepares and executes each profile even after another profile fails. It returns nonzero if any profile fails. The report distinguishes complete recorded worker failures from missing evidence, crashes and setup failures. It never converts a known failure into a passing certificate. The source identity, tracked fixture/specification identity, full worker requests, independently reconstructed expected bytes, responses and certificate hashes are checked throughout the run. Keep the checkout unchanged during acceptance.

The GitHub workflow runs the CPU tier and uploads its full output even on failure. Explicit Metal and larger sweeps run locally on an identified Apple silicon host through the same command. Hosted GPU execution and automatic access to a private Mac are not assumed. Existing numerical or loader failures can keep the workflow red until the separate production repair work passes those contracts.

[Vision fixtures](Fixtures/vision/README.md) cover normalized image layout, grayscale expansion, analytic constant resize and padding. [Boundary fixtures](Fixtures/boundary/README.md) cover frame-to-tensor row alignment, dtype, complete affine arithmetic and mutation isolation. They also define 54 bounded size/stage cases and the sweep report command. Existing public-data cases cover CSV-to-feature/target workflows, and migration profiles retain independent Parquet validation.

This completes the declared testing infrastructure scope, not certification of every library API. Arbitrary image interpolation, trained checkpoints and quality targets, unmatched training algorithms, long-context inference and physical zero-copy claims remain explicit research or future contracts. Passing records are workload conformance evidence, not NIST endorsement or third-party accreditation. Establish a formal performance baseline only after production repairs pass the relevant complete suite.

## Public workflow conformance

The `scientific-workflow` profile checks four complete CSV-to-numerical-result cases with declared column types, duplicate join keys, and reordered inputs. The `persisted-workflow` profile checks training-only preprocessing and prediction, native regressor reload, and composite Core ML pipeline export in fresh processes. Read the [workflow contracts](Fixtures/workflows/README.md) for the distinction between fitted-state validation and persistence, diagnostic timing limits, and retained failure evidence. Both profiles run in the CPU acceptance tier. CI also challenges passing workers with corrupt answers and malformed inputs via [check_public_workflow_workers.py](Tests/check_public_workflow_workers.py).

The `metric-conformance` profile checks `multiclassROCAUC`, `multiclassAveragePrecision` and `multiclassROCCurve` on a contiguous case and on non-contiguous labels with one absent class. References are exact `Fraction` values; ROC-AUC is cross-checked against the Mann-Whitney pair count. SwiftSci's macro and weighted averages skip classes with no positives. scikit-learn instead returns `nan` for macro ROC-AUC and counts the absent class as 0 in macro average precision, so the two disagree on that case by design. Read the [metric contracts](Fixtures/exact-metrics/README.md) for the output encoding.

The `persisted-classification` profile fits `ClassificationPipeline([Imputer(.mean), StandardScaler()], DecisionTreeClassifier)` on data with missing values, then predicts directly, after a `PipelineArtifact` reload, and through `writeCoreML` in a fresh process. The reference is an exact rational CART that refuses inputs with near-tied splits, tied leaves or query values near a threshold. The `persisted-estimators` profile saves `LinearSVC`, both histogram gradient boosting estimators, `CalibratedClassifier`, `MLPClassifier`, `OneVsRestClassifier`, `NaiveBayes` and `ComplementNaiveBayes`, reloads each in a fresh process and requires bit-identical outputs. Read the [classification workflow](Fixtures/classification-workflows/README.md) and [estimator persistence](Fixtures/estimator-persistence/README.md) contracts.

## Scientific validation suite

[scientific_validation_suite.py](Tools/scientific_validation_suite.py) executes `39` accuracy-gated workloads and `3` rolling-origin time-series backtests across isolated Swift ([ScientificSuiteWorkloads.swift](Worker/ScientificSuiteWorkloads.swift)) and Python ([scientific_reference_worker.py](Python/scientific_reference_worker.py)) worker processes, separating `fit` and `infer`, reporting whole-process `ru_maxrss`, suppressing stages under `1000 ns`, and checking numerical/G-037 gates before computing any speedup:

- **Time series (`SwiftForecast`):** Holt-Winters (`hw_syn500_ro`), ARIMA & SARIMA against matched Hannan-Rissanen and `statsmodels` state-space references (`arima_dgp_ro`, `sarima_ap_ro`), fail-closed MA/SMA invertibility checks (`G-033`), `AutoARIMA`, `G-037` closed-loop `fittedValues`/`residuals` identity checks, and `TimeSeriesAnomalyDetector`.
- **Supervised ML (`SwiftML` vs `scikit-learn`):** OLS linear regression, logistic regression, linear SVC, decision tree regressor/classifier, random forest regressor/classifier, GBDT regressor, and HistGBDT regressor/classifier.
- **Unsupervised, Explainability, Stats & LLM:** PCA, KMeans, `TreeSHAP` (exact path-dependent algorithm since `3.15.0`, checked against an independent $2^K$ coalition oracle in the Python suite; before `3.15.0` SwiftSci enumerated $2^K$ coalitions for $K \le 12$ and used seeded Monte Carlo for $K > 12$), `Stats.skewness`/`kurtosis` (`ddof = 1` relation check), and `SwiftLLM` KV-cache vs full-forward decode ablation.

When using `Benchmarks/.venv` synced with `--all-extras`, `bench.py scientific` finds `scikit-learn`, `statsmodels`, and `shap` automatically. Alternatively, run with a separate Python 3.11 scientific environment:

```bash
uv venv Benchmarks/.venv-scientific --python 3.11
uv pip install --python Benchmarks/.venv-scientific/bin/python -r Benchmarks/Python/requirements.txt

uv run --project Benchmarks python Benchmarks/Tools/bench.py scientific \
  --python-engine "$PWD/Benchmarks/.venv-scientific/bin/python" \
  --processes 5 --warmups 2 --samples 5 \
  --status LOCAL --label local-scientific \
  --output Benchmarks/Runs/scientific-01/scientific_validation.json
```

To point `Benchmarks/Tests/test_scientific_suite.py` at an external environment, set `SWIFTSCI_SCIENTIFIC_PYTHON="$PWD/Benchmarks/.venv-scientific/bin/python"`.

## Pretrained Llama, GGUF, and `llama.cpp` diagnostics

This opt-in group covers synthetic CPU preflight controls plus real Llama 3.2 1B BF16 integration, precision, generation, and GGUF/`llama.cpp` cross-runtime checks (detailed setup in [Fixtures/pretrained/README.md](Fixtures/pretrained/README.md), [PRECISION.md](Fixtures/pretrained/PRECISION.md), [GENERATION.md](Fixtures/pretrained/GENERATION.md), and [LLAMA-CPP.md](Fixtures/pretrained/LLAMA-CPP.md)):

```bash
# 1. Synthetic CPU preflight controls (no model download or Metal GPU required):
uv run --project Benchmarks python Benchmarks/Tools/bench.py controls \
  --kind pretrained --output Benchmarks/Runs/preflight-controls-01

# 2. Optional real-checkpoint environment (Apple silicon Metal required):
uv venv Benchmarks/.venv-llm --python 3.14
uv pip install --python Benchmarks/.venv-llm/bin/python -r Benchmarks/Python/requirements-llm.txt

model="$HOME/Library/Caches/SwiftSci/models/Llama-3.2-1B-Instruct-bf16-863c846a"
uv run --no-project --python Benchmarks/.venv-standardized/bin/python \
  Benchmarks/Tools/pretrained_llama.py \
  --model "$model" --python Benchmarks/.venv-llm/bin/python \
  --swift-worker "$worker" --output Benchmarks/Runs/llama-integration-01

# 3. Longer-prompt & batched greedy generation across 4 precision policies:
uv run --no-project --python Benchmarks/.venv-standardized/bin/python \
  Benchmarks/Tools/llama_generation_benchmark.py \
  --model "$model" --python Benchmarks/.venv-llm/bin/python \
  --output Benchmarks/Runs/llama-generation-01

# 4. GGUF conversion verification & llama.cpp server comparison (after converting GGUF; see LLAMA-CPP.md):
uv run --no-project --python Benchmarks/.venv-standardized/bin/python \
  Benchmarks/Tools/llama_cpp_compare.py \
  --model "$model" --gguf "$model.gguf" \
  --conversion-report Benchmarks/Runs/llama-cpp-01/conversion.json \
  --python Benchmarks/.venv-llm/bin/python \
  --server /opt/homebrew/bin/llama-server \
  --scores --output Benchmarks/Runs/llama-cpp-01/comparison

# 5. Timed precision policies over recorded score probes:
uv run --no-project --python Benchmarks/.venv-standardized/bin/python \
  Benchmarks/Tools/llama_precision_benchmark.py \
  --model "$model" --score-run Benchmarks/Runs/llama-cpp-01/comparison/score-comparison \
  --python Benchmarks/.venv-llm/bin/python --output Benchmarks/Runs/llama-precision-timing-01
```

## Known failures and the CI regression policy

Conformance remains strict: failed engine cases retain failed responses, runs, and certificates. The default acceptance command exits nonzero for any conformance failure.

CPU CI also applies `Benchmarks/Specs/known-failures.json` with `acceptance.py --tier cpu --check-baseline`. This reviewed inventory binds each exception to its profile, case, engine, resolved contract hash, reference basis, classification, and exact observed worker error. CPU coverage, full profile settings, and contract identities are pinned. The loader verifies each reference basis against its dataset and each classification against its engine role. A failed response counts as numerical evidence only when the worker exits with the expected failure code; a crash or timeout remains an infrastructure error. New or changed failures, missing profiles or cases, infrastructure errors, and unexpected passes block the policy check. An unexpected pass requires removing or reviewing the stale entry. Tolerances are not changed.

The separate `regression-policy.json` reports the policy result and the strict conformance result. A passing regression policy is not a conformance certificate. `swiftsci` is the implementation under test; the `pandas` adapter is a comparison engine, not the correctness oracle. Independent fixture/reference definitions remain authoritative. Classification distinguishes implementation defects, input representation limits, and comparator accuracy failures.

Exact error signatures deliberately fail closed. A new platform or toolchain may produce a different diagnostic or numerical result for a known case. Investigate it and add evidence in a reviewed commit rather than introducing broad error patterns or automatic baseline updates. Remove entries in the same contribution that repairs them. Contract or coverage changes require reviewing the inventory and its coverage hash. The reviewed inventory currently applies only to the CPU tier; other tiers retain strict acceptance behavior.
