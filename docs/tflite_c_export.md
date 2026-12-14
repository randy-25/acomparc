# Export TinyStories parameters and C test fixtures

Run the commands from the project root in the [project Python environment](../README.md#python-dependencies). To reproduce the benchmark, start with the committed TFLite files. You can skip FP32 conversion.

## 1. Export the verified model

```bash
python scripts/export_c_parameters.py
python scripts/export_full_fixtures.py
```

Run the fixture exporter after the parameter export succeeds. Both commands protect existing outputs. Choose a new `--out-dir` or use `--overwrite` when intentionally regenerating files.

| Input | What it supplies |
|---|---|
| [Verified blocks](../models/tinystories_3m_blocks_w8a8/verified/) | `block0_w8a8.tflite` through `block7_w8a8.tflite`, including weights, biases and tensor quantization metadata |
| [Integer profile](../models/profiles/int8_boundaries_v1.json) | Model hashes, dimensions, boundary scales and rounding policy |
| [Frozen vectors](../tests/sw/data/chain_reference.npz) and [metadata](../tests/sw/data/chain_reference.json) | Eight input cases and expected INT32 and INT8 results at each block boundary |

The [parameter exporter](../scripts/export_c_parameters.py) checks the eight file hashes and graph layouts. It reads the projection parameters and derives the LayerNorm constants, softmax and tanh tables, residual alignment factors and requantization multipliers. The [numerical specification](numerical_spec.md) shows where the C kernels use each value.

| Generated location | Contents |
|---|---|
| `build/parameter_export/` | `parameters.json` and `parameters.npz` for the Python reference |
| `build/parameter_export/c/` | `integer_parameter_types.h` and eight pairs of `blockN_params.h` and `blockN_params.c` |
| `build/fixtures/full/` | `full_golden.h`, `full_golden.c` and `manifest.json` for the C self-check |

The [fixture exporter](../scripts/export_full_fixtures.py) checks the vector metadata and regenerates the C parameters in a temporary directory for a byte comparison. A successful export covers eight inputs, 64 block boundaries and 262,144 reference values of each type. Continue with [full-block simulation](../tests/sw/full/README.md).

## 2. Use another set of TFLite blocks

Put eight compatible files named `block0_w8a8.tflite` through `block7_w8a8.tflite` in `models/tinystories_3m_blocks_w8a8/candidate/`. Keep `verified/` unchanged. The exporter expects one graph per transformer block.

For copies of the verified files, the default profile still applies.

```bash
python scripts/export_c_parameters.py \
    --models-dir models/tinystories_3m_blocks_w8a8/candidate \
    --out-dir build/candidate_parameters
```

For changed weights or a fresh quantization, supply a validated profile matching the new graphs. The current exporter enforces the original dimensions and boundary policy. Changing a hash alone cannot establish that the scales, operator layout or intermediate bounds are valid.

```bash
python scripts/export_c_parameters.py \
    --models-dir models/tinystories_3m_blocks_w8a8/candidate \
    --profile models/tinystories_3m_blocks_w8a8/candidate/profile.json \
    --out-dir build/candidate_parameters
```

A changed model also needs independently validated vectors and their matching JSON metadata. Once those files exist, export them separately.

```bash
python scripts/export_full_fixtures.py \
    --params build/candidate_parameters \
    --vectors models/tinystories_3m_blocks_w8a8/candidate/chain_reference.npz \
    --out-dir build/candidate_fixtures
```

Pass `PARAMS_DIR="$PWD/build/candidate_parameters/c"`, `GOLDEN_DIR="$PWD/build/candidate_fixtures"` and a separate `BUILD_DIR` to Make from the project root. Use a distinct build directory for each backend and report format to avoid reusing objects from another configuration.

## 3. Optional FP32 to W8A8 export

Put the checkpoint configuration, weights and tokenizer in `models/tinystories_3m_fp32/` and run

```bash
python scripts/export_tflite.py
```

The [quantization script](../scripts/export_tflite.py) captures FP32 inputs to each block for calibration. It creates a timestamped directory under `models/tinystories_3m_blocks_w8a8/` containing eight TFLite files, `validation_inputs.npz` and `export_report.json`. The saved calibration and validation inputs serve a different purpose from the C regression vectors.

To select another compatible checkpoint, choose an output directory that does not already exist.

```bash
python scripts/export_tflite.py \
    --fp32-dir models/candidate_fp32 \
    --out-dir models/tinystories_3m_blocks_w8a8/new_export
```

The supported model has eight GPT-Neo blocks, 128 hidden features, 16 heads and 512 MLP features. The generated graphs include INT8 projections and floating-point operations. The integer kernels implement the remaining operations using the project’s fixed-point policy. Record the actual checkpoint identity separately if you change the source, since the script records the original model ID and revision.

The verified workflow above starts from the committed blocks. A fresh end-to-end FP32 conversion with the extracted script remains unverified.
