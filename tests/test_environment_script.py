"""환경 진단 명령을 실제 실행하고, 비밀 환경값 비노출·기존 결과 보호를 검사합니다."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class EnvironmentScriptTests(unittest.TestCase):
    def setUp(self):
        self.script = Path(__file__).resolve().parents[1] / 'scripts' / 'check_environment.py'
        self.assertTrue(self.script.exists(), '진단 스크립트 구현이 아직 없습니다')
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name) / 'baseline.json'

    def test_diagnostic_serializes_actual_baseline_without_secret_environment_values(self):
        result = subprocess.run([sys.executable, str(self.script), '--output', str(self.output)],
                                env={**os.environ, 'UNRELATED_SECRET_SENTINEL': 'never-export-this'},
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        raw = self.output.read_text()
        data = json.loads(raw)
        self.assertEqual(data['diagnostic_kind'], 'baseline_only')
        self.assertEqual(data['python']['executable'], sys.executable)
        self.assertEqual(set(data['packages']), {'pip', 'ensurepip', 'venv', 'numpy', 'torch', 'transformers'})
        self.assertNotIn('never-export-this', raw + result.stdout + result.stderr)
        self.assertEqual(set(data['job_environment']), {'SLURM_JOB_ID', 'CUDA_VISIBLE_DEVICES'})
        self.assertIsNone(data['torch_cuda_verified'])

    def test_existing_output_is_not_overwritten(self):
        self.output.write_text('previous evidence')
        result = subprocess.run([sys.executable, str(self.script), '--output', str(self.output)],
                                capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_text(), 'previous evidence')


if __name__ == '__main__':
    unittest.main()
