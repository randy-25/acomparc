# Exploratory notebooks

These notebooks preserve the original experiments and their local paths. Start with the [current export guide](../../docs/tflite_c_export.md) for the verified model or the [eight-block notebook](../../notebooks/analyze_integer_inference.ipynb) for numerical analysis.

| Notebook | Original purpose |
|---|---|
| [Inspect model](inspect_model.ipynb) | Inspect model structure and tensor shapes. |
| [Single transformer](testoneTransformer.ipynb) | Explore FP32 block conversion. |
| [Multi-prompt export](OneTransformer.ipynb) | Explore quantization, calibration and generation. |
| [Model to C](model_to_c.ipynb) | Export data for an early projection kernel. See the [scalar baseline](../block0/qproj/README.md) for the measured implementation. |
