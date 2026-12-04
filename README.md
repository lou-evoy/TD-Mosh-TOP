# MoshTOP

A real-time H.264 datamoshing TOP for TouchDesigner, built on NVENC/NVDEC.

Two video inputs are encoded on the GPU, the resulting bitstream or motion vector
field is manipulated, and the result is decoded back to a texture. Broken output is
the point.

Requires an NVIDIA GPU (Turing or newer), TouchDesigner 2025.33230 or newer (built against the 2025.33500 SDK), and a driver
supporting NVENC API 13.0.

## Status

Phase 2: two-input CUDA skeleton with the Source page. No codec work yet.

## Build

    cmake -B build -S . -G "NMake Makefiles"
    cmake --build build --target install_to_td

`install_to_td` runs the parameter test first and refuses to install if it fails.
