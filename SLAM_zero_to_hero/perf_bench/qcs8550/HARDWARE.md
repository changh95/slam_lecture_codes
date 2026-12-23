# Qualcomm QCS8550 (RB5 Gen 2 DVT) — Hardware & Methodology

## Platform

| Component | Spec |
|---|---|
| **Board** | Qualcomm Technologies, Inc. Kalamap RB5 gen2 DVT (`/proc/device-tree/model`) |
| **SoC** | Qualcomm **QCS8550** (`soc_id=603`, `machine=QCS_KALAMAP`, `chip_id=QCS_KAILUA`, `sku=QCS_KALAMAP-2-AC`, `nmodem_supported=0x0`) |
| **CPU** | 8-core heterogeneous ARM64 (1+2+2+3): 1× Cortex-X3 (`0xd4e`, r1p0, 3.19 GHz) + 2× Cortex-A715 (`0xd4d`, r1p0, 2.80 GHz) + 2× Cortex-A710 (`0xd47`, r2p0, 2.80 GHz) + 3× Cortex-A510 (`0xd46`, r1p1, 2.02 GHz) |
| **SIMD** | ARMv8/v9 NEON (128-bit `asimd`, `i8mm`, `bf16`; no SVE/SVE2) |
| **GPU** | Adreno 740 (`Adreno740v2acd`, max 680 MHz). CUDA workloads were not run |
| **RAM** | 10 GiB (`MemTotal: 11,445,440 kB`, ~10.92 GiB visible to OS; 5.5 GiB `/dev/zram0` swap) |
| **OS** | Ubuntu 22.04.2 LTS, kernel `5.15.149-qki-consolidate` (`aarch64`, hostname `kalama`) |
| **Container engine** | Docker 29.1.3 (legacy builder, native aarch64; `iptables-legacy` + `runc 1.1.0-0ubuntu1` because QKI kernel lacks `CONFIG_USER_NS` / `/proc/self/setgroups`) |
| **Date** | 2026-12-23 |

### Naming note

This machine was referred to as **Qualcomm RB5 Gen 2**, which matches the
device-tree board model (`Qualcomm Technologies, Inc. Kalamap RB5 gen2 DVT`).
The actual SoC part number is **QCS8550** (`soc_id=603`, `QCS_KALAMAP` /
`QCS_KAILUA`, confirmed by `/sys/devices/soc0/*` and the on-board QIRF/QIRP
SDK target `8550cs`). Per the naming convention to use the actual SoC part
number when it differs from the board name, this directory is named `qcs8550`.

## Comparison context

This run adds an embedded mobile-class Qualcomm ARM64 SoC (QCS8550) to the CPU
matrix in `perf_bench/ai_max_395_vs_others.md` (Ryzen AI MAX+ 395),
`perf_bench/desktop_2_vs_others.md` (Ryzen 9 7950X + RTX 5090), and
`perf_bench/spark_vs_desktop_2018.md` (DGX Spark, Threadripper 2950X).

The Adreno 740 is not a CUDA device. GLIM-GPU, cuVSLAM, nvblox, and
MASt3R-SLAM from the earlier matrix are outside this run. The five CPU
pipelines below are the whole result.

| | DGX Spark | Desktop 1 | Desktop 2 | AI MAX+ 395 | **QCS8550 (this run)** |
|---|---|---|---|---|---|
| CPU arch | ARM Neoverse V2 | x86 Zen+ | x86 Zen 4 | x86 Zen 5 | **ARM Cortex-X3 / A715 / A710 / A510** |
| Cores / threads | 20 / 20 | 16 / 32 | 16 / 32 | 16 / 32 | **8 / 8 (1+2+2+3)** |
| Max clock | ~3.0 GHz | 4.4 GHz | 5.88 GHz | 5.19 GHz | **3.19 / 2.80 / 2.02 GHz** |
| SIMD | NEON + SVE2 | AVX2 | AVX-512 | AVX-512 | **NEON (128-bit)** |
| Memory | LPDDR5x unified | DDR4 NUMA | DDR5 | LPDDR5X unified | **10.92 GiB visible (LPDDR5X)** |
| GPU used here | — | — | RTX 5090 (other runs) | none | **none (Adreno 740 unused)** |

## Build configuration

All five Docker images were built natively on the board (`aarch64`, no
`--platform` cross flag) using the same profiler Dockerfiles in `profiling/`:

* ORB-SLAM2, FAST-LIO2, Kimera-VIO, Voxblox: kept `-march=native` where the
  Dockerfiles or upstream CMakeLists already set it (native ARMv8/v9 tuning on
  this SoC).
* GLIM: no `-march=native` (kept unchanged from the Dockerfile). `easy_profiler`
  is rebuilt as a shared library (`BUILD_SHARED_LIBS=ON`) inside the image so
  `libglim.so` and `glim_rosbag` share a single runtime instance.

FAST-LIO2 was built from `profiling/fast_lio2/Dockerfile.profiler` (commit
`7cc4175`, `include/ikd-Tree` submodule `e2e3f4e`, `patch_profiler.sh`
applied).

ORB-SLAM2 was built from `Portable_ORB_SLAM2` commit `8131ce6` with the same
eight `SLAM/*` easy_profiler blocks as `ai_max_395` (`KeyPoints`, `Track`,
`TrackLocalMap`, `LoopClosureDetection`, `GlobalBA`, `SearchByBoW`,
`SearchByProjection`, `LocalMapping`), viewer forced off in `mono_tum`, and
profile dump written to `/output/orb_slam2_profiler.prof`. Two aarch64/10 GiB
build adjustments were applied inside the untracked `profiling/orb_slam2/src`
tree only: installing `libeasy_profiler.so` to `/usr/lib/aarch64-linux-gnu`
instead of hardcoded `x86_64-linux-gnu`, and capping unbounded `make -j` to
`make -j4` in `buildDeps.py` / `build.py` to stay safely within 10 GiB RAM.

GLIM was built from `glim` `v1.0.0` with `profiling/glim/patch_v110_profiler.sh`
applied and CPU Hilti configs (`config_odometry_cpu.json`,
`config_sub_mapping_cpu.json`, `config_global_mapping_pose_graph.json`,
`/alphasense/imu`, `/hesai/pandar`,
`T_lidar_imu=[-0.001, -0.00855, 0.055, 0.7071068, -0.7071068, 0.0, 0.0]`,
`extension_modules=[]`).

## Datasets

| Framework | Dataset |
|---|---|
| ORB-SLAM2 | TUM RGB-D `freiburg1_xyz` (mono, 798 frames) |
| FAST-LIO2 | Hilti 2022 `exp14_basement_2` (Hesai PandarXT-32 + Alphasense IMU, 740 LiDAR frames) |
| GLIM CPU | same Hilti bag |
| Kimera-VIO | EuRoC `MH_01_easy` (stereo + IMU) |
| Voxblox | `cow_and_lady`, voxel size 0.05, playback rate 2.0 (4,817,764,769 bytes) |

EuRoC `mav0/*/sensor.yaml` files (all five) were prefixed with `%YAML:1.0` and
`---` before Kimera ran so OpenCV 4.2 `FileStorage` accepts them.

## Run methodology

1. All five benchmark containers ran strictly sequentially on an idle board
   (starting die temp ~38 °C, no background downloads or builds).
2. CPU governor was `walt` on all 8 cores by default (`scaling_available_governors`:
   `walt conservative powersave performance schedutil`). It was switched to
   `performance` on all 8 cores only for the five timed runs, then restored to
   `walt`.
3. Binary `.prof` dumps were converted with `easy_profiler_converter` and
   analyzed with `profiling/analyze_profiler.py`. All comparison metrics are
   easy_profiler `SLAM/*` block means in milliseconds, not wall-clock time.

GLIM was sent `SIGINT` 60 s after `waiting for global mapping` appeared in the
log (same drain workaround as Desktop 2 and AI MAX+ 395). This trace contains
`Preprocessing` (740), `FrameProcess` (740), and `LocalMapping` (709) samples
and 0 `GlobalMapping` samples (matching AI MAX+ 395 and DGX Spark CPU; Desktop
2 recorded 8).

ORB-SLAM2 `SLAM/LocalMapping` wraps only the body of `if (CheckNewKeyFrames())`
(137 samples, matching AI MAX+ 395's scope of 194 samples). Desktop 2 wrapped
the whole `while (1)` loop including idle iterations (4138 samples, mean
7.13 ms); those two means are different scopes and are not compared as speed.
