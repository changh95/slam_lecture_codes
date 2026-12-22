# AI MAX+ 395 — Hardware & Methodology

## Platform

| Component | Spec |
|---|---|
| **CPU** | AMD Ryzen AI MAX+ 395 (Zen 5, Strix Halo, 16C/32T, 5.19 GHz boost, AVX-512, 64 MB L3) |
| **GPU** | Radeon 8060S (on-package, unified memory). CUDA workloads were not run |
| **RAM** | 109 GiB visible to the OS, LPDDR5X shared with the GPU |
| **OS** | Ubuntu 24.04.5 LTS, kernel 7.0.0-56-generic |
| **Container engine** | Docker 29.1.3 (legacy builder) |
| **Date** | 2026-12-23 |

## Comparison context

This run adds a Zen 5 APU with unified LPDDR5X to the CPU matrix in
`perf_bench/desktop_2_vs_others.md` (Ryzen 9 7950X + RTX 5090),
`perf_bench/spark_vs_desktop_2018.md` (DGX Spark, Threadripper 2950X).

The Radeon 8060S is not a CUDA device. GLIM-GPU, cuVSLAM, nvblox, and
MASt3R-SLAM from the earlier matrix are outside this run. The five CPU
pipelines below are the whole result.

| | DGX Spark | Desktop 1 | Desktop 2 | **AI MAX+ 395 (this run)** |
|---|---|---|---|---|
| CPU arch | ARM Neoverse V2 | x86 Zen+ | x86 Zen 4 | **x86 Zen 5** |
| Cores / threads | 20 / 20 | 16 / 32 | 16 / 32 | **16 / 32** |
| Boost | ~3.0 GHz | 4.4 GHz | 5.88 GHz | **5.19 GHz** |
| L2 / core | ~2 MB | 512 KB | 1 MB | **1 MB** |
| L3 total | shared | 32 MB | 64 MB | **64 MB** |
| SIMD | NEON + SVE2 | AVX2 | AVX-512 | **AVX-512** |
| Memory | LPDDR5x unified | DDR4 NUMA | DDR5 | **LPDDR5X unified** |
| GPU used here | — | — | RTX 5090 (other runs) | **none** |

## Build configuration

Same profiler Dockerfiles as Desktop 2, with `-march=native -mtune=native -O3 -DNDEBUG`
where those Dockerfiles already set it:

* ORB-SLAM2, FAST-LIO2, Kimera-VIO, Voxblox: `-march=native` (AVX-512 on this CPU).
* GLIM: no `-march=native`. Zen 4/5 AVX-512 raises Eigen's alignment to 64 bytes
  and `glim::RawPoints` uses the default allocator, so `gtsam_points::sample`
  SIGSEGVs. Desktop 2 omitted the flag for the same reason.

FAST-LIO was commit `7cc4175` with the `include/ikd-Tree` submodule checked out
(`e2e3f4e`) and `profiling/fast_lio2/patch_profiler.sh` applied.
ORB-SLAM2 is Portable_ORB_SLAM2 `8131ce6` with the easy_profiler blocks added
for this run. The viewer flag in `mono_tum` was forced off.

## Datasets

| Framework | Dataset |
|---|---|
| ORB-SLAM2 | TUM RGB-D `freiburg1_xyz` (mono, 798 frames) |
| FAST-LIO2 | Hilti 2022 `exp14_basement_2` (Hesai PandarXT-32 + Alphasense IMU, 740 LiDAR frames) |
| GLIM CPU | same Hilti bag |
| Kimera-VIO | EuRoC `MH_01_easy` (stereo + IMU) |
| Voxblox | cow_and_lady, voxel size 0.05, playback rate 2.0 |

EuRoC `sensor.yaml` files were given an OpenCV `%YAML:1.0` header before
Kimera started. OpenCV 4.2 `FileStorage` rejects the stock EuRoC files, which
begin with a `#` comment.

## Run methodology

1. Images and runs were sequential. No second SLAM process was running.
2. CPU governor was `powersave` before the timed section, `performance` during
   the five runs, then restored to `powersave`.
3. Numbers below are easy_profiler `SLAM/*` block means from
   `profiling/analyze_profiler.py`, in milliseconds. Wall-clock time is not
   the comparison.

GLIM was sent SIGINT 60 s after the log line `waiting for global mapping`,
the same drain workaround as Desktop 2. This trace contains
`Preprocessing`, `FrameProcess`, and `LocalMapping` samples and no
`GlobalMapping` samples. The DGX Spark CPU trace also has no `GlobalMapping`
block; Desktop 2 recorded 8.

ORB-SLAM2 `SLAM/LocalMapping` wraps only the body of `if (CheckNewKeyFrames())`
(194 samples). Desktop 2 wrapped the whole `while (1)` loop, including idle
waits (4138 samples, mean 7.13 ms). Those two means are different scopes.
