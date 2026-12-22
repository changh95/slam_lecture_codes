# FAST-LIO2 Profiling with easy_profiler

This directory contains everything needed to build and run FAST-LIO2 with
[easy_profiler](https://github.com/yse/easy_profiler) instrumentation.

The image clones [hku-mars/FAST_LIO](https://github.com/hku-mars/FAST_LIO) at
commit `7cc4175` during `docker build`. `include/ikd-Tree` is a git submodule
(`hku-mars/ikd-Tree`, commit `e2e3f4e` on that pin). The Dockerfile runs
`git submodule update --init --recursive` so `include/ikd-Tree/ikd_Tree.cpp`
is present before CMake configures `fastlio_mapping`. A host-side
`profiling/fast_lio2/src` tree is not part of this repository and is not
copied into the image.

`patch_profiler.sh` then inserts the `EASY_BLOCK` sites and the
`BUILD_WITH_EASY_PROFILER` CMake option. `hilti_hesai.yaml` is installed as
`config/hilti.yaml`, and `mapping_hilti.launch` loads it.

## Directory layout

```
fast_lio2/
  Dockerfile.profiler     - clones FAST-LIO + ikd-Tree, applies the patch, builds
  patch_profiler.sh       - inserts easy_profiler blocks into a FAST-LIO tree
  hilti_hesai.yaml        - Hilti 2022 Hesai PandarXT-32 + Alphasense IMU config
  mapping_hilti.launch    - loads config/hilti.yaml, rviz off by default
  README.md               - this file
```

The build context for Docker is the `profiling/` directory (one level up).

## Instrumented blocks

| Block name                      | Color   | Source location              |
|---------------------------------|---------|------------------------------|
| `SLAM/FrameProcess`             | Red     | laserMapping.cpp main loop   |
| `SLAM/IMUProcessing`            | Orange  | laserMapping.cpp + IMU_Processing.hpp |
| `SLAM/FOVSegment`               | Cyan    | laserMapping.cpp             |
| `SLAM/ICP`                      | Blue    | h_share_model()              |
| `SLAM/MapUpdate`                | Green   | map_incremental()            |
| `SLAM/Preprocessing`            | Yellow  | preprocess.cpp               |
| `SLAM/IMUProcessing/Undistort`  | Orange  | ImuProcess::UndistortPcl()   |

## Build

```bash
# From slam_lecture_codes/SLAM_zero_to_hero/profiling/
docker build -f fast_lio2/Dockerfile.profiler -t slam:fastlio2-profiler .
```

## Run

Hilti 2022 `exp14_basement_2` (Hesai PandarXT-32 on `/hesai/pandar`,
Alphasense IMU on `/alphasense/imu`):

```bash
docker run --rm \
  -v /your/rosbag/dir:/data \
  -v /your/output/dir:/output \
  slam:fastlio2-profiler \
  roslaunch fast_lio mapping_hilti.launch rviz:=false
```

On `Ctrl-C` (SIGINT) the node dumps `fast_lio2_profiler.prof` to `/output/`.

## View results

Open the `.prof` file with the easy_profiler GUI (`profiler_gui`):

```bash
profiler_gui /your/output/dir/fast_lio2_profiler.prof
```

The `convert_prof.sh` script in the parent `profiling/` directory can convert
the binary profile to a CSV for offline analysis.
