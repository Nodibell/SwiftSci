# Device smoke test (4.0, decision D2)

Checks that MLX works on a physical iPhone. A simulator cannot answer this, because MLX cannot create its Metal device there. Xcode also cannot run Swift package test bundles on a device, so this small app runs the checks at launch, prints `SMOKE …` lines and exits with 0 (pass) or 1 (fail).

It checks:
1. a 1024×1024 MLX matmul on the GPU, verifying the value;
2. `LinearRegression` and `LogisticRegression` with `device: .gpu` (prediction error and accuracy);
3. YOLOv8n detection at 640×640: one warm-up run and 10 timed runs (random weights, nothing is downloaded);
4. MLX peak memory and the app's peak physical footprint.

## Run

Until #125 step 13 enables MLX on iOS, build from a branch whose `mlxCondition` includes `.iOS` (the Phase 1 spike branch did).

```bash
cd Benchmarks/DeviceSmoke && xcodegen generate
xcodebuild build -project SmokeHost.xcodeproj -scheme SmokeHost -configuration Release \
  -destination 'id=<device UDID>' -derivedDataPath /tmp/smoke DEVELOPMENT_TEAM=<team ID> -allowProvisioningUpdates
xcrun devicectl device install app --device <device UDID> /tmp/smoke/Build/Products/Release-iphoneos/SmokeHost.app
xcrun devicectl device process launch --device <device UDID> --console --terminate-existing dev.swiftsci.smoke.SmokeHost
```

The iPhone needs Developer Mode on. The first launch also needs Settings → General → VPN & Device Management → your developer profile → Trust.

Results are recorded in [4.0-Spike.md §2a](../../Documentation/Design/4.0-Spike.md).
