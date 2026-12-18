import json
import os
from pathlib import Path

import pytest
from text_removal.data import prepare, validate

NB = Path(__file__).resolve().parents[1]/'notebooks/assignment.ipynb'


def config(tmp_path, action='pretrained'):
    notebook = json.loads(NB.read_text())
    cell = next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and ''.join(c['source']).startswith("ACTION = 'pretrained'"))
    scope = dict(os=os, WORK=tmp_path, Path=Path, json=json, prepare=prepare, validate=validate)
    exec(cell.replace("ACTION = 'pretrained'", f"ACTION = '{action}'"),scope)
    return scope


def test_pretrained_paths_survive_working_directory_change(tmp_path, monkeypatch):
    scope=config(tmp_path)
    manifest=scope['DATA']/'manifest.jsonl'
    manifest.parent.mkdir(parents=True);manifest.write_text('{}')
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir();monkeypatch.chdir(elsewhere)
    assert scope['DATA'] == tmp_path/'pretrained/a6000_v1/data/full'
    scope['require_ready']('가중치 불러오기',manifest)


def test_partial_mode_change_and_missing_evaluation_explain_next_step(tmp_path):
    scope=config(tmp_path)
    with pytest.raises(RuntimeError,match='7. 최종 테스트 평가'):
        scope['require_ready']('7. 최종 테스트 평가',scope['OUT']/'test/summary.json')
    scope['ACTION']='train'
    with pytest.raises(RuntimeError,match='실험 설정 셀 전체'):
        scope['require_ready']('가중치 불러오기')


def test_existing_training_dataset_is_verified_and_reused(tmp_path):
    scope=config(tmp_path,action='train')
    root=tmp_path/'small'
    scope['prepare_training_data'](root,(4,2,2))
    manifest=(root/'manifest.jsonl').read_bytes()
    assert scope['prepare_training_data'](root,(4,2,2))['integrity']=='passed'
    assert (root/'manifest.jsonl').read_bytes()==manifest
    with pytest.raises(RuntimeError,match='기존 데이터 설정이 다릅니다'):
        scope['prepare_training_data'](root,(6,2,2))


@pytest.mark.parametrize('change', ['settings', 'experiment', 'runs'])
def test_partial_settings_changes_rejected(tmp_path, change):
    scope = config(tmp_path)
    if change == 'settings':
        scope['settings']['seeds'].append(99)
    elif change == 'experiment':
        scope['EXPERIMENT'] = 'different'
    else:
        scope['RUNS'] = tmp_path/'different'
    with pytest.raises(RuntimeError, match='실험 설정 셀 전체'):
        scope['require_ready']('설정')


def test_downstream_requires_completed_evaluation(tmp_path):
    scope = config(tmp_path)
    manifest = scope['DATA']/'manifest.jsonl'
    manifest.parent.mkdir(parents=True); manifest.write_text('{}')
    (scope['OUT']/'test').mkdir()
    (scope['OUT']/'test/per_sample.csv').write_text('old evaluation')
    with pytest.raises(RuntimeError, match='7. 최종 테스트 평가'):
        scope['completed_test_results']()
