# Performance Comparison: Ryzen AI MAX+ 395 vs Desktop 2, DGX Spark, Desktop 1

CPU-only easy_profiler block means, in milliseconds. Ratio columns are
this machine divided by the other machine. A ratio below 1 means the
AI MAX+ 395 sample was shorter.

The GPU half of `desktop_2_vs_others.md` (GLIM-GPU, cuVSLAM, nvblox, MASt3R)
is absent here. This APU's GPU is a Radeon 8060S, and those pipelines are CUDA.
Hardware, flags, and dataset notes are in `ai_max_395/HARDWARE.md`.

## Platforms

| | DGX Spark | Desktop 1 | Desktop 2 | **AI MAX+ 395** |
|---|---|---|---|---|
| CPU | Neoverse V2, 20C | Threadripper 2950X, 16C/32T | Ryzen 9 7950X, 16C/32T | **Ryzen AI MAX+ 395, 16C/32T** |
| Arch | ARM, 2024 | Zen+, 2018 | Zen 4 | **Zen 5** |
| Boost | ~3.0 GHz | 4.4 GHz | 5.88 GHz | **5.19 GHz** |
| Memory | LPDDR5x unified | DDR4 NUMA | DDR5 | **LPDDR5X unified, 109 GiB visible** |
| SIMD in this run | NEON | AVX2 | AVX-512 where `-march=native` | **AVX-512 where `-march=native`** |

`-march=native` is on for ORB-SLAM2, FAST-LIO2, Kimera, and Voxblox, matching
Desktop 2. GLIM is built without it on both machines. DGX Spark and Desktop 1
numbers are the existing stock Release traces.

## ORB-SLAM2 (TUM freiburg1_xyz, 798 frames)

| Block | Spark | Desktop 1 | Desktop 2 | **AI MAX+ 395** | AI/Spark | AI/D1 | AI/D2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| KeyPoints | 7.55 | 7.45 | 3.87 | **4.13** | 0.55× | 0.55× | 1.07× |
| TrackLocalMap | 5.61 | 5.25 | 2.33 | **2.74** | 0.49× | 0.52× | 1.17× |
| LoopClosureDetection | 8.84 | 2.47 | 1.85 | **2.61** | 0.29× | 1.06× | 1.41× |
| Track | — | — | 4.36 | **4.88** | — | — | 1.12× |
| LocalMapping | 123.41 (n=2087) | 164.72 (n=99) | 7.13 (n=4138) | **90.11 (n=194)** | different scope | | |

Per-frame tracking sits just behind the 7950X and about 2× ahead of DGX Spark
and the 2950X. `LocalMapping` on this run is the keyframe branch only
(194 samples). Desktop 2's 7.13 ms mean includes idle iterations of the
mapping thread, so that pair of means is not a speed comparison.

## FAST-LIO2 (Hilti exp14_basement_2, 740 LiDAR frames)

| Block | Spark | Desktop 1 | Desktop 2 | **AI MAX+ 395** | AI/Spark | AI/D1 | AI/D2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrameProcess | 3.47 | 4.83 | 2.83 | **1.77** | 0.51× | 0.37× | 0.63× |
| Preprocessing | 1.61 | 2.19 | 0.61 | **1.22** | 0.76× | 0.56× | 2.01× |
| IMUProcessing | 1.08 | 2.04 | 0.49 | **0.57** | 0.53× | 0.28× | 1.18× |
| IMUProcessing/Undistort | 1.08 | 2.04 | 0.49 | **0.57** | 0.53× | 0.28× | 1.18× |
| EKFUpdate | 1.70 | 1.18 | 0.80 | **0.65** | 0.38× | 0.55× | 0.81× |
| ICP | 0.41 | 0.19 | 0.17 | **0.14** | 0.34× | 0.73× | 0.80× |
| MapUpdate | 0.07 | 0.30 | 0.08 | **0.10** | 1.31× | 0.32× | 1.21× |
| PointCloudPublish | 0.29 | 0.69 | 0.91 | **0.22** | 0.76× | 0.32× | 0.24× |

The outer frame loop, the EKF update, and ICP are faster than the 7950X.
Preprocessing is the exception: 1.22 ms here versus 0.61 ms on Desktop 2,
still ahead of DGX Spark (1.61 ms) and Desktop 1 (2.19 ms). Both of those
builds used `-march=native`.

## Kimera-VIO (EuRoC MH_01_easy)

| Block | Spark | Desktop 1 | Desktop 2 | **AI MAX+ 395** | AI/Spark | AI/D1 | AI/D2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrameProcess | 8.91 | 12.50 | 5.76 | **5.88** | 0.66× | 0.47× | 1.02× |
| FeatureExtraction | 7.18 | 12.95 | 7.35 | **7.25** | 1.01× | 0.56× | 0.99× |
| FeatureTracking | 2.36 | 2.67 | 0.95 | **0.96** | 0.41× | 0.36× | 1.01× |
| RANSAC | 1.37 | 1.44 | 0.95 | **0.89** | 0.65× | 0.61× | 0.93× |
| StereoMatching | 8.95 | 13.87 | 7.17 | **6.99** | 0.78× | 0.50× | 0.98× |
| VIOOptimization | 10.92 | 12.04 | 4.43 | **5.39** | 0.49× | 0.45× | 1.22× |
| BackendUpdate | 11.45 | 13.05 | 4.89 | **5.93** | 0.52× | 0.45× | 1.21× |

Sample counts for `FrameProcess` are 2030 here, 1900 on Desktop 2, 2681 on
DGX Spark, and 1552 on Desktop 1. Frontend blocks (tracking, stereo, FAST)
match the 7950X within a few percent. iSAM2 (`VIOOptimization`, `BackendUpdate`)
is about 20% slower than Desktop 2 and about twice as fast as DGX Spark.
Kimera is not locked to sensor rate; the process exited in 12 s after
`Pipeline successful? Yes!`.

## GLIM CPU (Hilti exp14_basement_2, 740 frames)

No `-march=native` on this build or on Desktop 2. No GPU run.

| Block | Spark CPU | Desktop 1 | Desktop 2 CPU | **AI MAX+ 395** | AI/Spark | AI/D2 |
|---|---:|---:|---:|---:|---:|---:|
| Preprocessing | 4.53 | 2.94 | 2.52 | **4.30** | 0.95× | 1.70× |
| FrameProcess | 13.55 | 15.35 | — | **13.86** | 1.02× | — |
| LocalMapping | 1.40 | 6.83 | 1.26 | **1.16** | 0.82× | 0.92× |

Desktop 2's `FrameProcess` mean is 0.00 ms in that JSON, so it is left blank.
`GlobalMapping` has no samples in this trace (the DGX Spark CPU trace is the
same). Local mapping matches Desktop 2. Preprocessing matches DGX Spark and
is slower than the 7950X.

## Voxblox (cow_and_lady, ~2831 frames, voxel 0.05)

Desktop 1 has no voxblox trace. OpenMP worker count follows
`hardware_concurrency()` (32 threads here and on Desktop 2, 20 on DGX Spark).

| Block | Spark | Desktop 2 | **AI MAX+ 395** | AI/Spark | AI/D2 |
|---|---:|---:|---:|---:|---:|
| FrameProcess | 95.65 | 17.47 | **14.41** | 0.15× | 0.82× |
| TsdfIntegration | 96.17 | 15.19 | **12.36** | 0.13× | 0.81× |
| TsdfIntegration/Worker | 82.58 | 4.87 | **4.70** | 0.06× | 0.97× |
| MeshGeneration | 2.78 | 1.51 | **1.68** | 0.60× | 1.11× |
| MeshGeneration/Worker | 1.29 | 0.63 | **0.61** | 0.47× | 0.98× |

TSDF integration stays in the same band as the 7950X and is several times
faster than DGX Spark. The Radeon is unused; this is an OpenMP result.

## What the CPU matrix says

On the per-frame paths that Desktop 2 already won (ORB tracking, Kimera
frontend, Voxblox workers, FAST-LIO2 ICP/EKF), Zen 5 on this APU lands next
to the 7950X: a few percent slower on ORB and Kimera frontend, a bit faster
on the FAST-LIO2 frame loop and on Voxblox integration. The blocks where
this machine falls behind the 7950X are FAST-LIO2 preprocessing (2.0×) and
GLIM preprocessing (1.7×). Both machines see the same source and, for GLIM,
the same decision to leave `-march=native` off.

Unified LPDDR5X did not get a GPU pipeline to exercise. The CUDA workloads
that `desktop_2_vs_others.md` used for that question were not run.

## Files in `ai_max_395/`

| File | Contents |
|---|---|
| `HARDWARE.md` | Platform, flags, datasets, scope notes |
| `orb_slam2.{prof,json}` | ORB-SLAM2 mono, 798 frames |
| `fast_lio2.{prof,json}` | FAST-LIO2, 740 LiDAR frames |
| `kimera.{prof,json}` | Kimera-VIO, 2030 `FrameProcess` samples |
| `glim.{prof,json}` | GLIM CPU, 740 frames, SIGINT after the global-mapping wait |
| `voxblox.{prof,json}` | Voxblox, 2831 frames |
