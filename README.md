# Edge AI Optimization Engine (Pure C)

A zero-dependency, bare-metal neural network quantization and inference engine written in **pure C (C99/C11)**. Designed for resource-constrained microcontrollers (ARM Cortex-M, ESP32, STM32) where dynamic heap allocation (`malloc`) and floating-point hardware are unavailable or restricted.

## Key Engineering Highlights
* **75% Memory Footprint Reduction:** Compresses 32-bit floating-point (`float`) weights and activations down to 8-bit signed integers (`int8_t`) using affine quantization (`scale` + `zero_point`) with saturation clamping.
* **Zero-Malloc Static Memory Arena:** Implements a deterministic bump-pointer allocator over a pre-allocated static RAM buffer—eliminating heap fragmentation and ensuring MISRA-C friendly memory safety.
* **Fused Linear + ReLU Operator:** Combines matrix-vector multiplication, 32-bit bias accumulation (`int32_t`), and ReLU activation inside CPU registers to avoid redundant RAM read/write cycles.
* **Cache-Friendly 1D Tensor Layout:** Stores multi-dimensional matrices as flat, contiguous 1D arrays to maximize CPU cache locality.

## Project Architecture
```text
edge-ai-inference-engine/
├── include/
│   ├── tensor.h      # Contiguous 1D INT8 tensor structure & quantization metadata
│   ├── arena.h       # Static memory arena interface
│   ├── quant.h       # Float32 <-> INT8 affine quantization declarations
│   └── layers.h      # Fused neural network layer interfaces
├── src/
│   ├── arena.c       # Zero-fragmentation bump allocator & O(1) reset
│   ├── quant.c       # Quantization math with [-128, 127] saturation guards
│   ├── layers.c      # Fused Linear + ReLU integer MAC kernel
│   └── main.c        # End-to-end inference pipeline & RAM benchmark demo
└── Makefile          # Clean GCC build automation (-Wall -Wextra -O2)
```

## Build & Run (Ubuntu / Linux)
```bash
# Compile with strict warnings and O2 optimization
make

# Run the inference and memory benchmark demo
./edge_ai_engine

# Clean build artifacts
make clean
```

## Sample Benchmark Output
```text
Edge AI Engine Inference Complete!
RAM Used in Static Arena: 11 / 1024 bytes (75% memory saved vs float32)
Neuron 0 -> Quantized INT8: 34 | Dequantized Float: 1.700
Neuron 1 -> Quantized INT8: 0 | Dequantized Float: 0.000
Arena reset cleanly. Current offset: 0
```

