#!/usr/bin/env python3
"""Carry the checkpoint's normalization epsilon into both export configs."""

import argparse
import json
import math
from pathlib import Path

import yaml


def checkpoint_epsilon(checkpoint):
    checkpoint = Path(checkpoint)
    values = []
    common = checkpoint / 'common.pt'
    if common.is_file():
        import torch

        # Megatron checkpoints contain an argparse.Namespace, not just tensors.
        # Only run conversion on trusted checkpoints.
        state = torch.load(common, map_location='cpu', weights_only=False)
        args = state.get('args')
        value = args.get('layernorm_epsilon') if isinstance(args, dict) else getattr(args, 'layernorm_epsilon', None)
        if value is not None:
            values.append(('common.pt args.layernorm_epsilon', float(value)))
    run_config = checkpoint / 'run_config.yaml'
    if run_config.is_file():
        model = yaml.safe_load(run_config.read_text()).get('model', {})
        if model.get('layernorm_epsilon') is not None:
            values.append(('run_config.yaml model.layernorm_epsilon', float(model['layernorm_epsilon'])))
    if not values:
        raise ValueError('Checkpoint normalization epsilon is missing: expected common.pt args.layernorm_epsilon or run_config.yaml model.layernorm_epsilon')
    if any(not math.isfinite(value) or value <= 0 for _, value in values):
        raise ValueError(f'Checkpoint normalization epsilon must be finite and positive: {values}')
    if any(value != values[0][1] for _, value in values):
        raise ValueError(f'Conflicting checkpoint normalization epsilon: {values}')
    return values[0][1]


def prepare(checkpoint, config_dir, template, vocab_size, output_config, output_run_config):
    epsilon = checkpoint_epsilon(checkpoint)
    config = json.loads((Path(config_dir) / 'config.json').read_text())
    if 'rms_norm_eps' not in config:
        raise ValueError('Reference HF config must contain rms_norm_eps')
    config['rms_norm_eps'] = epsilon
    run_config = yaml.safe_load(Path(template).read_text().replace('<<<VOCAB_SIZE>>>', str(vocab_size)))
    run_config['model']['layernorm_epsilon'] = epsilon
    Path(output_config).mkdir(parents=True, exist_ok=True)
    (Path(output_config) / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    Path(output_run_config).write_text(yaml.safe_dump(run_config, sort_keys=False))
    print(f'Export normalization epsilon: {epsilon}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('config_dir')
    parser.add_argument('template')
    parser.add_argument('vocab_size', type=int)
    parser.add_argument('output_config')
    parser.add_argument('output_run_config')
    args = parser.parse_args()
    prepare(**vars(args))


if __name__ == '__main__':
    main()
