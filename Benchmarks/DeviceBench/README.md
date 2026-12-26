# DeviceBench: on-device measurements (4.0 step 13, Phase 5)

Measures MLX training on a physical iPhone. Swift package test bundles cannot run on a device, so this app runs one measurement per launch, shows it live (phase, step time, loss, heat, memory, MLX cache), prints `BENCH …` lines and exits.

| Argument | Measures |
| --- | --- |
| `a [sizes…]` | CPU vs GPU fit time: `LogisticRegression`, `LinearSVC`, `KMeans` (k = 8), `PCA` (8 components); 32 features; default 500 – 100,000 rows |
| `b <size> <batch> [cacheMB]` | YOLOX-Nano training on 32 synthetic images: time per iteration and memory |
| `c-default`, `c-capped` | YOLOX-Nano at 416 px, batch 8, with the trainer's default cache limit or a quarter of available memory |
| `d [minutes]` | Sustained YOLOX-Nano training (default 10 min): heat, speed and memory every 30 s |
| `e` | 10 s idle, then 60 s of training next to live charts: frames and hitches |
| `f` | `PagedKVCache` reclamation & page reuse stress across 128–1,024 contexts (4 seqs × 6 churn cycles) |
| `g` | `DataFrame` scaling (10K → 1M rows): build, filter, groupBy, sort, `joinSIMD`, Parquet W/R |
| `h` | `Persistable` serialization save/load latency, file size, and prediction parity across 9 models |

Add `hold` to keep the app open after the measurement. Results are recorded in [4.0-Spike.md §2b](../../Documentation/Design/4.0-Spike.md).

## Run

```bash
cd Benchmarks/DeviceBench && xcodegen generate
xcodebuild build -project BenchHost.xcodeproj -scheme BenchHost -configuration Release \
  -destination 'id=<device UDID>' -derivedDataPath /tmp/bench DEVELOPMENT_TEAM=<team ID> -allowProvisioningUpdates
xcrun devicectl device install app --device <device UDID> /tmp/bench/Build/Products/Release-iphoneos/BenchHost.app
xcrun devicectl device process launch --device <device UDID> --console --terminate-existing dev.swiftsci.bench.BenchHost a
```

The iPhone must be unlocked when the app launches, with Developer Mode on.
