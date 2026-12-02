"""The CLI must never silently overwrite trained models, data or results."""
import sys

import pytest

import main


def run_cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, 'argv', ['main.py', *argv])
    main.main()


@pytest.fixture
def no_real_work(monkeypatch):
    """Replace the expensive steps with recorders, so the tests only check the overwrite guard."""
    calls = []
    monkeypatch.setattr(main, 'train_q', lambda *a, **k: calls.append('train_q'))
    monkeypatch.setattr(main, 'train_generator', lambda *a, **k: calls.append('train_generator'))
    monkeypatch.setattr(main, 'prepare', lambda *a, **k: calls.append('prepare'))
    monkeypatch.setattr(main, 'evaluate', lambda *a, **k: calls.append('evaluate'))
    monkeypatch.setattr(main, 'read_jsonl', lambda *a, **k: [{}])
    return calls


def test_existing_outputs_ignores_missing_and_empty(tmp_path):
    empty = tmp_path / 'empty'
    empty.mkdir()
    full = tmp_path / 'full'
    full.mkdir()
    (full / 'config.json').write_text('{}')
    file = tmp_path / 'q.pt'
    file.write_text('x')
    assert main.existing_outputs([tmp_path / 'missing', empty, full, file]) == [full, file]


def test_train_q_refuses_existing_checkpoint(tmp_path, monkeypatch, no_real_work, capsys):
    ckpt = tmp_path / 'q_prop.pt'
    ckpt.write_text('trained weights')
    with pytest.raises(SystemExit) as stop:
        run_cli(monkeypatch, 'train-q', '--method', 'prop', '--backend', 'template', '--output', str(ckpt))
    assert stop.value.code == 2
    assert 'refusing to overwrite' in capsys.readouterr().err
    assert no_real_work == [] and ckpt.read_text() == 'trained weights'


def test_train_q_runs_with_new_path_or_overwrite(tmp_path, monkeypatch, no_real_work):
    run_cli(monkeypatch, 'train-q', '--method', 'prop', '--backend', 'template',
            '--output', str(tmp_path / 'new.pt'))
    old = tmp_path / 'old.pt'
    old.write_text('x')
    run_cli(monkeypatch, 'train-q', '--method', 'prop', '--backend', 'template',
            '--output', str(old), '--overwrite')
    assert no_real_work == ['train_q', 'train_q']


def test_train_lm_refuses_non_empty_model_folder(tmp_path, monkeypatch, no_real_work):
    model_dir = tmp_path / 'generator'
    model_dir.mkdir()
    (model_dir / 'config.json').write_text('{}')
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, 'train-lm', '--output', str(model_dir))
    assert no_real_work == []


def test_prepare_refuses_existing_data(tmp_path, monkeypatch, no_real_work):
    (tmp_path / 'train_transitions.jsonl').write_text('{}\n')
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, 'prepare', '--raw-dir', str(tmp_path), '--output', str(tmp_path))
    assert no_real_work == []


def test_evaluate_refuses_before_loading_models(tmp_path, monkeypatch, no_real_work):
    monkeypatch.setattr(main, 'get_generator', lambda args: pytest.fail('GPT-2 loaded before the check'))
    result = tmp_path / 'eval.json'
    result.write_text('{}')
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, 'evaluate', '--policies', 'rule', '--output', str(result))
    assert no_real_work == []
