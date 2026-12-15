# Integer inference implementation history

The [original eight-block package](../../../experiments/integer_inference_allblocks/README.md) contains the implementation notes listed below. The JSON manifests in this directory record the files used at each step. For the current equations and quantization boundaries, see the [numerical specification](../../numerical_spec.md).

| Step | Implementation notes | Manifest |
|---|---|---|
| 1 | [First layer normalization](../../../experiments/integer_inference_allblocks/docs/c_ln1_steps.md) | [Files](c_ln1_manifest.json) |
| 2 | [Q, K and V projections](../../../experiments/integer_inference_allblocks/docs/c_qkv_steps.md) | [Files](c_qkv_manifest.json) |
| 3 | [Causal attention](../../../experiments/integer_inference_allblocks/docs/c_attention_steps.md) | [Files](c_attention_manifest.json) |
| 4 | [Output projection and residual](../../../experiments/integer_inference_allblocks/docs/c_out_residual_steps.md) | [Files](c_out_residual_manifest.json) |
| 5 | [Second layer normalization](../../../experiments/integer_inference_allblocks/docs/c_ln2_steps.md) | [Files](c_ln2_manifest.json) |
| 6 | [MLP expansion and GELU](../../../experiments/integer_inference_allblocks/docs/c_mlp_gelu_steps.md) | [Files](c_mlp_gelu_manifest.json) |
| 7 | [MLP output and residual](../../../experiments/integer_inference_allblocks/docs/c_mlp_out_steps.md) | [Files](c_mlp_out_manifest.json) |
| All | [Eight-block integration](../../../experiments/integer_inference_allblocks/docs/c_full_steps.md) | [Files](c_full_manifest.json) |

The [parser correction](../../../experiments/integer_inference_allblocks/docs/profile_parser_fix.md) explains how the original instruction counts were recovered. See the [extraction record](extraction_provenance.json) for the source of the manifests.
