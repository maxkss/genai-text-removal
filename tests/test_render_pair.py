import json

import pytest

from text_removal import data


def test_prepare_recovers_when_first_new_start_layout_cannot_match(tmp_path, monkeypatch):
    original = data.render
    def first_pair_unmatchable(background, text, font_path, seed, target_ratio=None):
        if text == 'New start' and seed == 451:
            # Exercise the real renderer's rejection path for an unreachable area.
            return original(background, text, font_path, seed, target_ratio=.5)
        return original(background, text, font_path, seed, target_ratio)
    monkeypatch.setattr(data, 'render', first_pair_unmatchable)
    first = tmp_path/'first'
    second = tmp_path/'second'
    assert data.prepare(first, (8,2,2))['integrity'] == 'passed'
    data.prepare(second, (8,2,2))
    rows = [json.loads(line) for line in (first/'manifest.jsonl').read_text().splitlines()]
    pair = [r for r in rows if r['id'].startswith('train_00003_')]
    assert len(pair) == 2
    assert pair[0]['render_seed'] >= 10000000 + 450
    assert pair[1]['render_seed'] == pair[0]['render_seed'] + 1
    assert abs(pair[0]['mask_ratio']-pair[1]['mask_ratio']) <= .025
    assert (first/'manifest.jsonl').read_bytes() == (second/'manifest.jsonl').read_bytes()


def test_pair_does_not_hide_font_or_io_errors(monkeypatch):
    def bad_font(*args, **kwargs):
        raise OSError('font unavailable')
    monkeypatch.setattr(data, 'render', bad_font)
    with pytest.raises(OSError,match='font unavailable'):
        data.render_pair(None, ['한글','English'], None, 42)


def test_pair_retry_is_bounded(monkeypatch):
    attempts = []
    def impossible(*args, **kwargs):
        attempts.append(args[3])
        raise data.MaskRenderError('unmatchable')
    monkeypatch.setattr(data, 'render', impossible)
    with pytest.raises(data.MaskRenderError,match='after 3 attempts'):
        data.render_pair(None, ['한글','English'], None, 42, max_attempts=3)
    assert len(attempts) == 3
