import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def env_for(tmp_path, code=0, message=''):
    interpreter = tmp_path / 'test-python'
    interpreter.write_text(f'#!/bin/sh\necho "{message}"\nexit {code}\n')
    interpreter.chmod(0o755)
    return os.environ | {'PYTHON': str(interpreter), 'GEOSTEERING_DT_ARTIFACTS': str(tmp_path / 'artifacts')}


@pytest.mark.parametrize('mode,code,message,success', [
    ('unsupported', 0, '', False),
    ('main', 17, 'evaluation failed', False),
    ('main', 0, 'Warn: filtered output', True),
    ('main', 0, 'evaluation complete', True),
])
def test_evaluation_wrapper_status(tmp_path, mode, code, message, success):
    r = subprocess.run(['bash', 'scripts/sim/evaluate_all.sh', mode], cwd=ROOT,
                       env=env_for(tmp_path, code, message), capture_output=True, text=True)
    assert (r.returncode == 0) == success


@pytest.mark.parametrize('code', [0, 17])
def test_training_queue_status(tmp_path, code):
    r = subprocess.run(['bash', 'scripts/sim/train_queue.sh', '1', '0', '0', '1000'], cwd=ROOT,
                       env=env_for(tmp_path, code, 'best 0.5'), capture_output=True, text=True)
    assert (r.returncode == 0) == (code == 0)
    assert ('done dt_' in r.stdout) == (code == 0)
    if code:
        assert 'failed dt_' in r.stderr


@pytest.mark.parametrize('mode', ['main', 'offline', 'ablation', 'shift', 'experts'])
def test_no_checkpoints_fails_before_reading_data(tmp_path, mode):
    script = '03_evaluate_experts.py' if mode == 'experts' else '02_evaluate.py'
    args = [] if mode == 'experts' else [mode]
    r = subprocess.run([sys.executable, 'scripts/sim/' + script, *args, '--runs', str(tmp_path / 'missing*')],
                       cwd=ROOT, env=os.environ | {'GEOSTEERING_DT_ARTIFACTS': str(tmp_path)},
                       capture_output=True, text=True, timeout=60)
    assert r.returncode != 0
    assert 'no valid runs matched' in r.stderr
    assert not (tmp_path / 'results').exists()
