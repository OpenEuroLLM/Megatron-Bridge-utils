import argparse
import json
from pathlib import Path
import tempfile
import os
import subprocess
import sys
import unittest

import torch
import yaml

from prepare_export_config import checkpoint_epsilon, prepare


class ExportConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.checkpoint = self.path / 'iter_0000001'
        self.checkpoint.mkdir()

    def save_args(self, epsilon):
        torch.save({'args': argparse.Namespace(layernorm_epsilon=epsilon)}, self.checkpoint / 'common.pt')

    def test_native_epsilon_reaches_both_configs(self):
        root = Path(__file__).resolve().parents[1]
        for epsilon in (1e-5, 1e-6):
            with self.subTest(epsilon=epsilon):
                self.save_args(epsilon)
                output = self.path / 'hf_config'
                run = self.path / 'run_config.yaml'
                prepare(self.checkpoint, root / 'configs/Qwen/Qwen3-8B', root / 'templates/Qwen/Qwen3-8B/run_config.yaml', 12345, output, run)
                hf = json.loads((output / 'config.json').read_text())
                model = yaml.safe_load(run.read_text())['model']
                self.assertEqual(hf['rms_norm_eps'], epsilon)
                self.assertEqual(model['layernorm_epsilon'], epsilon)
                self.assertEqual(model['vocab_size'], 12345)
                self.assertEqual(hf['hidden_size'], 4096)
        self.assertEqual(json.loads((root / 'configs/Qwen/Qwen3-8B/config.json').read_text())['rms_norm_eps'], 1e-6)

    def test_shell_export_passes_source_epsilon_to_bridge(self):
        self.save_args(1e-5)
        root = Path(__file__).resolve().parents[1]
        bridge = self.path / 'bridge/examples/conversion'
        bridge.mkdir(parents=True)
        (bridge / 'convert_checkpoints.py').touch()
        bin_dir = self.path / 'bin'
        bin_dir.mkdir()
        shim = bin_dir / 'python3'
        shim.write_text('#!' + sys.executable + '\n' + r"""
import json, pathlib, shutil, subprocess, sys
import yaml
args = sys.argv[1:]
if args[0] == '-c':
    print(12345)
elif pathlib.Path(args[0]).name == 'prepare_export_config.py':
    subprocess.run([sys.executable, *args], check=True)
elif pathlib.Path(args[0]).name == 'create_dummy_model.py':
    shutil.copy(pathlib.Path(args[1]) / 'config.json', pathlib.Path(args[3]) / 'config.json')
elif pathlib.Path(args[0]).name == 'convert_checkpoints.py':
    checkpoint = pathlib.Path(args[args.index('--megatron-path') + 1])
    dummy = pathlib.Path(args[args.index('--hf-model') + 1])
    output = pathlib.Path(args[args.index('--hf-path') + 1])
    assert yaml.safe_load((checkpoint / 'run_config.yaml').read_text())['model']['layernorm_epsilon'] == 1e-5
    assert json.loads((dummy / 'config.json').read_text())['rms_norm_eps'] == 1e-5
    output.mkdir()
    shutil.copy(dummy / 'config.json', output / 'config.json')
elif pathlib.Path(args[0]).name != 'export_custom_tokenizer_standalone.py':
    raise AssertionError(args)
""")
        shim.chmod(0o755)
        (bin_dir / 'python').symlink_to(shim)
        output = self.path / 'export'
        result = subprocess.run(['bash', str(root / 'megatron-to-hf.sh'), str(self.checkpoint), str(output), 'Qwen/Qwen3-8B', 'Qwen/Qwen3-8B', str(root), str(self.path / 'bridge')], env={**os.environ, 'PATH': str(bin_dir) + ':' + os.environ['PATH']}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads((output / 'config.json').read_text())['rms_norm_eps'], 1e-5)
        self.assertFalse((self.checkpoint / 'run_config.yaml').exists())

    def test_bridge_checkpoint(self):
        (self.checkpoint / 'run_config.yaml').write_text('model:\n  layernorm_epsilon: 1.0e-5\n')
        self.assertEqual(checkpoint_epsilon(self.checkpoint), 1e-5)

    def test_matching_sources_and_dict_args(self):
        torch.save({'args': {'layernorm_epsilon': 1e-5}}, self.checkpoint / 'common.pt')
        (self.checkpoint / 'run_config.yaml').write_text('model:\n  layernorm_epsilon: 1.0e-5\n')
        self.assertEqual(checkpoint_epsilon(self.checkpoint), 1e-5)

    def test_saved_args_without_epsilon_fail(self):
        torch.save({'args': argparse.Namespace(hidden_size=4096)}, self.checkpoint / 'common.pt')
        with self.assertRaisesRegex(ValueError, 'missing'):
            checkpoint_epsilon(self.checkpoint)

    def test_missing_epsilon_fails(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            checkpoint_epsilon(self.checkpoint)

    def test_invalid_epsilon_fails(self):
        for epsilon in (0, -1e-5, float('nan'), float('inf')):
            self.save_args(epsilon)
            with self.assertRaisesRegex(ValueError, 'finite and positive'):
                checkpoint_epsilon(self.checkpoint)

    def test_conflicting_sources_fail(self):
        self.save_args(1e-5)
        (self.checkpoint / 'run_config.yaml').write_text('model:\n  layernorm_epsilon: 1.0e-6\n')
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            checkpoint_epsilon(self.checkpoint)


if __name__ == '__main__':
    unittest.main()
