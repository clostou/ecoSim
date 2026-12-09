# Static CUDA PCA implementation plan

> For agentic workers: use executing-plans for inline implementation; test each stage before integration.

**Goal:** Measure the independent benefits of static shapes and faster CUDA kernels, with comparable A/B/C data and nine-point curves.

**Architecture:** `State<Config>` and compile-time row-count entry points; a test-only reference derived from cba14bfa, and a static-only B build using the pre-optimization kernels. C replaces measured hotspots without changing the measurement workload.

**Tech stack:** CUDA/C++17, architecture-selectable CMake, CUDA events, Python for CSV/plots.

**Spec:** [Design](../specs/2026-12-09-stream-pca-static-performance.md).

## Global constraints

Fixed positive dimensions, batches, policy constants; keep non-menu K supported. No runtime shape compatibility interface. Measure only installed hardware; architecture parameter is deployment configuration, not a solver choice. Preserve seed, precision checks, optional outputs, asynchronous state and display version.

## Review focus

Count successful online updates, not calls. Distinguish failed auto-publish from failed training. Verify mixed precision near a plane and with a large DC shift. Check odd K and non-tile-aligned D, including 1000/3000/5000. Exclude setup and host copies from timings.

### 1. Static contract and reference variants
- [ ] Port `test/test-stream-pca/unit.cu` assertions to `State<Config>`, `initialize`, `warm_start`, `train`, `publish`, `project` with no runtime row parameter. Observe compile failure against dynamic header.
- [ ] Convert `agent/include/common/stream-pca.cuh` and preserve numerical/status tests. Assert first snapshot, fixed full burn and crossing, success cadence including invalid data and explicit publish. Allow selecting `CMAKE_CUDA_ARCHITECTURES` in the independent CMake module.
- [ ] Build and run testStreamPca; preserve this implementation as the static B reference for the benchmark.

### 2. Profile-driven accelerated kernels
- [ ] Use tests for deficient burn, close-to-zero residual, odd K, known spectrum, and 100 online updates on a gapped stream. Assert orthogonality and explained ratio vs double oracle at design tolerances.
- [ ] Optimize heatmap in the design: parallel burn solver/completion, small polar and alignment, layout-aware projection/energy, online scores and gradients. Check each optimization with numerical tests; keep a reliable fallback if unsupported or slower.
- [ ] Build Debug and Release and run standalone ctest and compute-sanitizer. Independent whole-change review.

### 3. Matched benchmark and curves
- [ ] Build the A/B/C timing adapters and fixed nine configurations in `test/test-stream-pca/`; check versions and numerical status for each group. Verify that each publish sample has a preceding update. Raw CSV: variant, D,K, stage, group, repeats, mean ms, publishes.
- [ ] Run D5000/K32 A/B/C then eight additional A/C cases, sequentially on the same GPU. Hot start: one warm-up plus five reset samples. Other stages: ten warm-ups and five groups of twenty. Save group means plus summary stats; check that group counts and shape keys are complete.
- [ ] Plot five public operations against D for each K, publish CSV, curves and reproducible report. Separate improvements due to frequency from per-call speedups. Note compiler/toolkit/driver/GPU, architecture options and time boundary.
