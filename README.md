# llama.cpp Model Quantization

> Reduce GGUF model file sizes by 2-10x while preserving inference quality, using llama.cpp's quantization tools.

## Overview

### What is this?

Model quantization converts the high-precision floating-point weights in a neural network (32-bit or 16-bit) into compact lower-precision representations (8-bit, 4-bit, or even 2-bit integers). This dramatically reduces the file size and memory needed to run the model, making it practical to deploy large language models on consumer hardware.

### Why use this?

Large language models can require tens or hundreds of gigabytes of memory in their original precision. Quantization solves this by compressing the model weights, typically reducing a 16 GB model to 4-5 GB with minimal quality loss. Without quantization, running a 7B-parameter model would require at least 14 GB of RAM or VRAM just for the weights alone.

### When to use this?

Use this workflow when you have a GGUF model in FP32 or FP16 format and need to:
- Deploy on hardware with limited memory (consumer GPUs, CPUs, edge devices)
- Reduce download and distribution size
- Improve inference throughput (quantized models often run faster)

**Example use cases:**
- Compress a 14 GB Llama-3-8B F16 model to 4.6 GB (Q4_K_M) for a 16 GB GPU
- Create multiple quantization variants of a model for different hardware targets
- Apply importance-matrix-guided quantization for maximum quality at low bit widths

---

## Quick Start

### Prerequisites

- **Python 3.10+**
- **llama.cpp** built from source (with `llama-quantize` binary)
  - Requires: CMake, a C++17 compiler
  - Optional: `llama-imatrix` (for importance matrix), `llama-perplexity` (for validation)
- A GGUF model file in FP16 or FP32 format

### Building llama.cpp

If you haven't built llama.cpp yet:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build
cmake --build build --target llama-quantize llama-imatrix llama-perplexity -j
```

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ggml-org-llama-cpp-model-quantization.git
cd workflow-ggml-org-llama-cpp-model-quantization
pip install -r requirements.txt
```

### Basic Usage

```bash
# Quantize a model to Q4_K_M (recommended default)
python scripts/quantize.py /path/to/model-f16.gguf Q4_K_M \
    --llama-cpp-dir /path/to/llama.cpp

# List all available quantization types
python scripts/quantize.py --list-types

# Run the full pipeline (imatrix + quantize + validate)
python scripts/run_pipeline.py /path/to/model-f16.gguf IQ4_XS \
    --llama-cpp-dir /path/to/llama.cpp \
    --calibration-file calibration.txt \
    --validation-dataset wikitext-2-raw/wiki.test.raw
```

---

## Project Structure

```
workflow-ggml-org-llama-cpp-model-quantization/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml             # Default quantization parameters
├── src/
│   ├── __init__.py
│   ├── quantization/
│   │   ├── __init__.py
│   │   └── quantizer.py         # Core quantization logic (wraps llama-quantize)
│   ├── imatrix/
│   │   ├── __init__.py
│   │   └── generator.py         # Importance matrix generation (wraps llama-imatrix)
│   ├── validation/
│   │   ├── __init__.py
│   │   └── evaluator.py         # Quality evaluation (wraps llama-perplexity)
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading with env var overrides
│       └── binary_finder.py      # Locates llama.cpp binaries on disk
├── scripts/
│   ├── quantize.py               # Single-step quantization entry point
│   ├── generate_imatrix.py       # Importance matrix generation entry point
│   ├── validate.py               # Post-quantization validation entry point
│   └── run_pipeline.py           # Full pipeline orchestration
└── tests/
    ├── __init__.py
    ├── test_config.py
    └── test_quantizer.py
```

**Why this structure?** The workflow has three distinct stages (imatrix generation, quantization, validation), each wrapping a separate llama.cpp binary. Organizing them into separate modules under `src/` keeps each concern isolated while the `scripts/` directory provides both individual entry points and a combined pipeline orchestrator.

---

## Configuration

Configuration is loaded in this priority order:
1. CLI arguments (highest priority)
2. Environment variables (`QUANT_<KEY>`)
3. User YAML config file (via `--config`)
4. `config/default.yaml` (lowest priority)

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `quant_type` | Quantization format (e.g. Q4_K_M, Q5_K_M, Q8_0) | `Q4_K_M` |
| `threads` | Number of CPU threads (0 = auto) | `0` |
| `llama_cpp_dir` | Path to llama.cpp build directory | `null` |
| `imatrix_path` | Path to pre-computed importance matrix | `null` |
| `allow_requantize` | Allow requantizing already-quantized tensors | `false` |
| `pure` | Disable k-quant mixtures | `false` |
| `leave_output_tensor` | Keep output.weight unquantized | `false` |
| `output_tensor_type` | Override quant type for output tensor | `null` |
| `token_embedding_type` | Override quant type for token embeddings | `null` |

---

## Detailed Usage

### Step 1: Select a Quantization Type

Choose based on your size/quality trade-off needs:

| Type | Size (8B model) | Quality Impact | Use Case |
|------|-----------------|----------------|----------|
| Q8_0 | ~8.0 GB | Near-lossless | When you have plenty of memory |
| Q6_K | ~6.1 GB | Minimal loss | High quality, moderate compression |
| Q5_K_M | ~5.3 GB | Very low loss | Good quality, good compression |
| **Q4_K_M** | **~4.6 GB** | **Low loss** | **Recommended default** |
| Q4_K_S | ~4.4 GB | Low loss | Slightly smaller than Q4_K_M |
| Q3_K_M | ~3.7 GB | Moderate loss | Aggressive compression |
| IQ4_XS | ~4.2 GB | Low loss (with imatrix) | Best quality at 4-bit with imatrix |
| Q2_K | ~3.0 GB | Significant loss | Extreme compression |

### Step 2: Generate an Importance Matrix (Optional)

Required for IQ1\_\*, IQ2\_\*, and Q2\_K\_S types. Recommended for all IQ-series formats.

```bash
# Generate imatrix from a calibration text file
python scripts/generate_imatrix.py /path/to/model-f16.gguf calibration.txt \
    --llama-cpp-dir /path/to/llama.cpp \
    -o imatrix.gguf \
    --chunks 100
```

Use representative text from your target domain as calibration data.

### Step 3: Run Quantization

```bash
# Basic quantization
python scripts/quantize.py model-f16.gguf Q4_K_M \
    --llama-cpp-dir /path/to/llama.cpp

# With importance matrix
python scripts/quantize.py model-f16.gguf IQ4_XS \
    --llama-cpp-dir /path/to/llama.cpp \
    --imatrix imatrix.gguf

# With advanced options
python scripts/quantize.py model-f16.gguf Q4_K_M \
    --llama-cpp-dir /path/to/llama.cpp \
    --output-tensor-type q5_k \
    --token-embedding-type q3_k \
    --threads 8
```

### Step 4: Validate the Result (Optional)

```bash
# Perplexity evaluation (lower is better)
python scripts/validate.py model-Q4_K_M.gguf wikitext-2-raw/wiki.test.raw \
    --llama-cpp-dir /path/to/llama.cpp

# HellaSwag accuracy (higher is better)
python scripts/validate.py model-Q4_K_M.gguf hellaswag_val_full.txt \
    --llama-cpp-dir /path/to/llama.cpp \
    --eval-type hellaswag
```

A perplexity increase of less than 0.5 compared to the FP16 baseline is generally acceptable for Q4_K_M and above.

### Advanced Options

| Flag | Description |
|------|-------------|
| `--allow-requantize` | Requantize already-quantized models (quality warning) |
| `--pure` | Disable k-quant mixing; use uniform quantization |
| `--leave-output-tensor` | Keep output.weight at full precision |
| `--keep-split` | Preserve multi-file shard structure |
| `--output-tensor-type TYPE` | Set specific quant type for output tensor |
| `--token-embedding-type TYPE` | Set specific quant type for token embeddings |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `LLAMA_CPP_DIR` | Path to llama.cpp (alternative to `--llama-cpp-dir`) |
| `QUANT_QUANT_TYPE` | Override default quantization type |
| `QUANT_THREADS` | Override thread count |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Code Style

The project uses standard Python conventions with type hints throughout.

---

## References

- [llama.cpp repository](https://github.com/ggml-org/llama.cpp)
- [Quantize tool documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize)
- [GGUF format specification](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
- [k-quants explanation](https://github.com/ggml-org/llama.cpp/pull/1684)
- [Importance matrix (imatrix)](https://github.com/ggml-org/llama.cpp/pull/4861)
- [GGUF-my-repo (browser-based quantization)](https://huggingface.co/spaces/ggml-org/gguf-my-repo)

---

## License

This project is provided under the MIT License. The underlying llama.cpp project is licensed under the MIT License.
