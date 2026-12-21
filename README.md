# Megatron-Bridge-utils
Utility scripts for converting models with Megatron-Bridge

`export_with_custom_tokenizer_standalone.sh` takes four required arguments:

```
<megatron_path>   directory containing the Megatron checkpoint
<hf_path>         output directory for the exported HF model
<hf_model>        HF model ID for architecture reference (e.g. Qwen/Qwen3-0.6B)
<tokenizer_path>  HF tokenizer ID or local path to use in the exported model
```

## Example with Qwen3-0.6B and gpt-oss-120b tokenizer:

```
bash export_with_custom_tokenizer_standalone.sh \
        /path/to/megatron_checkpoint \
        /path/to/hf_output \
        Qwen/Qwen3-0.6B \
        openai/gpt-oss-120b
```

## Offline export with local resources

`megatron-to-hf.sh` uses the configs, templates and tokenizers in this repository.
Its input is an iteration checkpoint directory. Normalization epsilon comes from
`common.pt`'s saved `args.layernorm_epsilon`, or a checkpoint's
`run_config.yaml` under `model.layernorm_epsilon`. Both sources must agree when
present. Missing or invalid epsilon stops export rather than using the reference
model's default. Convert only trusted checkpoints: loading saved Megatron args
requires PyTorch pickle deserialization.

The source epsilon is applied to both the temporary Bridge run config and the
dummy HF model config. Repository architecture defaults remain unchanged.
Python dependencies include PyTorch, PyYAML and Transformers.

Run the focused CPU regression tests with:

```sh
python -m unittest discover -s tests -v
```
