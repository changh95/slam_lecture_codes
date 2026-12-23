# Performance Comparison: Qualcomm QCS8550 (RB5 Gen 2 DVT) vs AI MAX+ 395, Desktop 2, DGX Spark, Desktop 1

CPU-only easy_profiler `SLAM/*` block means, in milliseconds, from
`profiling/analyze_profiler.py`. Ratio columns are QCS8550 mean divided by
the comparator's mean. A ratio below `1` means the QCS8550 sample was shorter.

The GPU half of `desktop_2_vs_others.md` (GLIM-GPU, cuVSLAM, nvblox, MASt3R)
is absent here. The QCS8550 GPU is an Adreno 740, and those pipelines are
CUDA. Hardware, naming note (`RB5 gen2 DVT` board / `QCS8550` SoC), flags,
and dataset details are in `qcs8550/HARDWARE.md`.

## Platforms

| | DGX Spark | Desktop 1 | Desktop 2 | AI MAX+ 395 | **QCS8550** |
|---|---|---|---|---|---|
| CPU | Neoverse V2, 20C | Threadripper 2950X, 16C/32T | Ryzen 9 7950X, 16C/32T | Ryzen AI MAX+ 395, 16C/32T | **QCS8550 (1×X3 + 2×A715 + 2×A710 + 3×A510), 8C** |
| Arch | ARM, 2024 | Zen+, 2018 | Zen 4 | Zen 5 | **ARMv9 mobile, 2023** |
| Max clock | ~3.0 GHz | 4.4 GHz | 5.88 GHz | 5.19 GHz | **3.19 / 2.80 / 2.02 GHz** |
| Memory | LPDDR5x unified | DDR4 NUMA | DDR5 | LPDDR5X unified, 109 GiB | **LPDDR5X, 10.92 GiB visible** |
| SIMD in this run | NEON | AVX2 | AVX-512 where `-march=native` | AVX-512 where `-march=native` | **NEON (128-bit) where `-march=native`** |

`-march=native` is enabled for ORB-SLAM2, FAST-LIO2, Kimera, and Voxblox,
matching Desktop 2 and AI MAX+ 395. GLIM is built without `-march=native` on
all three. DGX Spark and Desktop 1 numbers are the existing stock Release
traces.

## ORB-SLAM2 (TUM freiburg1_xyz, 798 frames)

| Block | DGX Spark | Desktop 1 | Desktop 2 | AI MAX+ 395 | **QCS8550** | Q/Spark | Q/D1 | Q/D2 | Q/AI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KeyPoints | 7.55 | 7.45 | 3.87 | 4.13 | **7.36** | 0.98× | 0.99× | 1.90× | 1.78× |
| TrackLocalMap | 5.61 | 5.25 | 2.33 | 2.74 | **5.39** | 0.96× | 1.03× | 2.31× | 1.97× |
| LoopClosureDetection | 8.84 | 2.47 | 1.85 | 2.61 | **4.93** | 0.56× | 2.00× | 2.67× | 1.89× |
| Track | — | — | 4.36 | 4.88 | **13.46** | — | — | 3.09× | 2.76× |
| LocalMapping | 123.41 (n=2087) | 164.72 (n=99) | 7.13 (n=4138) | 90.11 (n=194) | **136.61 (n=137)** | different scope | | | |

On the per-frame tracking blocks (`KeyPoints`, `TrackLocalMap`), the Cortex-X3
/ A715 cluster matches DGX Spark and Desktop 1 (within 4%) and sits ~1.8–2.3×
behind Zen 4 and Zen 5. `LoopClosureDetection` is 0.56× of DGX Spark (4.93 ms
vs 8.84 ms). `LocalMapping` on QCS8550 wraps only `if (CheckNewKeyFrames())`
(137 samples), matching AI MAX+ 395's scope (194 samples, ratio 1.52×).
Desktop 2's 7.13 ms mean (4138 samples) includes idle `while (1)` iterations
and is a different scope, so that row is not used as a speed comparison.

## FAST-LIO2 (Hilti exp14_basement_2, 740 LiDAR frames)

| Block | DGX Spark | Desktop 1 | Desktop 2 | AI MAX+ 395 | **QCS8550** | Q/Spark | Q/D1 | Q/D2 | Q/AI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FrameProcess | 3.47 | 4.83 | 2.83 | 1.77 | **9.38** | 2.70× | 1.94× | 3.32× | 5.30× |
| Preprocessing | 1.61 | 2.19 | 0.61 | 1.22 | **11.87** | 7.38× | 5.42× | 19.49× | 9.71× |
| IMUProcessing | 1.08 | 2.04 | 0.49 | 0.57 | **3.53** | 3.28× | 1.73× | 7.26× | 6.16× |
| IMUProcessing/Undistort | 1.08 | 2.04 | 0.49 | 0.57 | **3.53** | 3.28× | 1.73× | 7.27× | 6.18× |
| EKFUpdate | 1.70 | 1.18 | 0.80 | 0.65 | **4.38** | 2.58× | 3.72× | 5.50× | 6.78× |
| ICP | 0.41 | 0.19 | 0.17 | 0.14 | **0.99** | 2.46× | 5.22× | 5.74× | 7.21× |
| MapUpdate | 0.07 | 0.30 | 0.08 | 0.10 | **0.19** | 2.54× | 0.63× | 2.36× | 1.95× |
| PointCloudPublish | 0.29 | 0.69 | 0.91 | 0.22 | **0.51** | 1.79× | 0.74× | 0.56× | 2.35× |

FAST-LIO2 stays comfortably inside the 100 ms (10 Hz) LiDAR scan budget
(`FrameProcess` 9.38 ms + `Preprocessing` 11.87 ms), though it shows the
widest gap against desktop CPUs on point-cloud preprocessing (`11.87 ms`,
19.5× slower than Desktop 2's AVX-512 and 7.4× slower than DGX Spark).
`MapUpdate` (0.19 ms) and `PointCloudPublish` (0.51 ms) finish ahead of
Desktop 1.

## Kimera-VIO (EuRoC MH_01_easy)

| Block | DGX Spark | Desktop 1 | Desktop 2 | AI MAX+ 395 | **QCS8550** | Q/Spark | Q/D1 | Q/D2 | Q/AI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FrameProcess | 8.91 | 12.50 | 5.76 | 5.88 | **13.43** | 1.51× | 1.07× | 2.33× | 2.28× |
| FeatureExtraction | 7.18 | 12.95 | 7.35 | 7.25 | **13.56** | 1.89× | 1.05× | 1.85× | 1.87× |
| FeatureTracking | 2.36 | 2.67 | 0.95 | 0.96 | **4.10** | 1.74× | 1.53× | 4.31× | 4.29× |
| RANSAC | 1.37 | 1.44 | 0.95 | 0.89 | **0.82** | 0.60× | 0.57× | 0.86× | 0.92× |
| StereoMatching | 8.95 | 13.87 | 7.17 | 6.99 | **13.42** | 1.50× | 0.97× | 1.87× | 1.92× |
| VIOOptimization | 10.92 | 12.04 | 4.43 | 5.39 | **11.23** | 1.03× | 0.93× | 2.53× | 2.08× |
| BackendUpdate | 11.45 | 13.05 | 4.89 | 5.93 | **12.11** | 1.06× | 0.93× | 2.48× | 2.04× |

Sample counts for `FrameProcess` are 1586 here, 2030 on AI MAX+ 395, 1900 on
Desktop 2, 2681 on DGX Spark, and 1552 on Desktop 1. QCS8550 tracks Desktop 1
(Threadripper 2950X) closely across the pipeline — beating Desktop 1 on
`StereoMatching`, `VIOOptimization`, and `BackendUpdate`, and nearly tying DGX
Spark on `VIOOptimization` (11.23 ms vs 10.92 ms) and `BackendUpdate` (12.11 ms
vs 11.45 ms). `RANSAC` (0.82 ms, n=346) is the shortest mean across all five
platforms. Kimera is not locked to sensor rate; spin took 21.5 s and exited
after `Pipeline successful? Yes!`.

## GLIM CPU (Hilti exp14_basement_2, 740 frames)

No `-march=native` on QCS8550, AI MAX+ 395, or Desktop 2. No GPU run.

| Block | DGX Spark | Desktop 1 | Desktop 2 | AI MAX+ 395 | **QCS8550** | Q/Spark | Q/D1 | Q/D2 | Q/AI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Preprocessing | 4.53 | 2.94 | 2.52 | 4.30 | **10.85** | 2.39× | 3.69× | 4.30× | 2.52× |
| FrameProcess | 13.55 | 15.35 | — | 13.86 | **25.78** | 1.90× | 1.68× | — | 1.86× |
| LocalMapping | 1.40 | 6.83 | 1.26 | 1.16 | **5.88** | 4.19× | 0.86× | 4.66× | 5.08× |

Desktop 2's `FrameProcess` mean is `0.00 ms` in that JSON, so it is left blank.
`SLAM/GlobalMapping` has **0 samples** in this QCS8550 trace after waiting 60 s
past `waiting for global mapping` and sending `SIGINT` (the same behavior as
AI MAX+ 395 and DGX Spark CPU; only Desktop 2 recorded 8 samples).
`LocalMapping` (5.88 ms, n=709) is faster than Desktop 1 (6.83 ms), while
`Preprocessing` (10.85 ms) and `FrameProcess` (25.78 ms) are ~1.9–2.5× behind
DGX Spark and AI MAX+ 395.

## Voxblox (cow_and_lady, 2831 frames, voxel 0.05, playback rate 2.0)

Desktop 1 (`desktop_1/`) has no voxblox trace (`desktop_1_mt/voxblox.json`
recorded 40.51 ms `FrameProcess` with 32 threads). OpenMP worker count follows
`hardware_concurrency()` (8 threads here, 32 on AI MAX+ 395 and Desktop 2, 20
on DGX Spark).

| Block | DGX Spark | Desktop 1 | Desktop 2 | AI MAX+ 395 | **QCS8550** | Q/Spark | Q/D2 | Q/AI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FrameProcess | 95.65 | — | 17.47 | 14.41 | **67.95** | 0.71× | 3.89× | 4.72× |
| TsdfIntegration | 96.17 | — | 15.19 | 12.36 | **41.00** | 0.43× | 2.70× | 3.32× |
| TsdfIntegration/Worker | 82.58 | — | 4.87 | 4.70 | **18.01** | 0.22× | 3.70× | 3.83× |
| MeshGeneration | 2.78 | — | 1.51 | 1.68 | **7.29** | 2.63× | 4.83× | 4.35× |
| MeshGeneration/Worker | 1.29 | — | 0.63 | 0.61 | **4.12** | 3.20× | 6.59× | 6.75× |

With `-march=native -O3 -fopenmp` across its 8 cores, QCS8550 integrates TSDF
point clouds in 41.00 ms (`FrameProcess` 67.95 ms) — shorter than DGX Spark's
stock Release build (95.65 ms `FrameProcess`, 96.17 ms `TsdfIntegration`),
though note that DGX Spark's existing trace was compiled without
`-march=native`. Against the identically-flagged Zen 4/5 platforms (32 threads
+ AVX-512), QCS8550 is 2.7–4.7× slower on TSDF integration and 4.4–4.8× slower
on mesh generation.

## What the CPU matrix says

On an embedded ~10 W mobile SoC with 8 heterogeneous cores, QCS8550 stays
real-time across ORB-SLAM2, FAST-LIO2, Kimera-VIO, and GLIM CPU, and roughly
matches a 2018 16-core Threadripper 2950X (Desktop 1) on visual/VIO pipelines
(ORB `KeyPoints` / `TrackLocalMap`, Kimera `FrameProcess` / `StereoMatching` /
`VIOOptimization` / `BackendUpdate`). Compared with DGX Spark, QCS8550 keeps
pace on single-thread visual tracking and Kimera iSAM2 backend optimization,
but trails by 2–7× on dense point-cloud loops (FAST-LIO2 `Preprocessing`, GLIM
`Preprocessing` / `LocalMapping`) and by 2–5× (up to 19.5× on FAST-LIO2
`Preprocessing`) against the modern 16C/32T AVX-512 x86 platforms (Desktop 2
and AI MAX+ 395).

## Files in `qcs8550/`

| File | Contents |
|---|---|
| `HARDWARE.md` | Platform, RB5 Gen 2 / QCS8550 naming note, build flags, datasets, scope notes |
| `orb_slam2.{prof,json}` | ORB-SLAM2 mono, 798 frames (`LocalMapping` keyframe branch only, n=137) |
| `fast_lio2.{prof,json}` | FAST-LIO2, 740 LiDAR frames |
| `kimera.{prof,json}` | Kimera-VIO, 1586 `FrameProcess` samples |
| `glim.{prof,json}` | GLIM CPU, 740 frames, SIGINT 60 s after `waiting for global mapping` (`GlobalMapping` n=0) |
| `voxblox.{prof,json}` | Voxblox, 2831 frames, voxel 0.05, playback rate 2.0 |
