from pathlib import Path

import numpy as np
import pytest

from foot_overlay.areas import Area, scene_areas
from foot_overlay.scene_layout import (
    COLUMN,
    LAYOUT_FILE,
    PASSAGE,
    UNKNOWN,
    frame_digest,
    load_layout,
    passage_support,
    save_layout,
    split_candidates,
)
from foot_overlay.suggest import suggest_lines
from foot_overlay.tracking import TrackPoint


def test_layout_is_bound_to_the_first_frame(tmp_path: Path) -> None:
    frame = tmp_path / "first_frame.png"
    frame.write_bytes(b"first")
    layout = np.array([[UNKNOWN, PASSAGE, COLUMN]], dtype=np.uint8)
    save_layout(tmp_path, layout, {"first_frame_sha256": frame_digest(tmp_path)})
    restored = load_layout(tmp_path, layout.shape)
    assert restored is not None and np.array_equal(restored[0], layout)
    assert load_layout(tmp_path, (2, 3)) is None
    frame.write_bytes(b"new first frame")
    assert load_layout(tmp_path, layout.shape) is None
    (tmp_path / LAYOUT_FILE).write_bytes(b"corrupt")
    assert load_layout(tmp_path, layout.shape) is None


def test_column_splits_a_count_line_into_usable_segments() -> None:
    layout = np.full((40, 100), PASSAGE, dtype=np.uint8)
    layout[:, 45:55] = COLUMN
    layout[:, :25] = UNKNOWN
    segments, support = split_candidates(np.array([[0.2, 20, 98.9, 20],
                                                    [45, 0, 45, 39]]), layout)
    assert segments.tolist() == [[0, 20, 44, 20], [55, 20, 99, 20]]
    assert support.tolist() == pytest.approx([20 / 45, 1])
    assert passage_support(np.array([0, 20, 99, 20]), layout) is None


def test_suggestions_exclude_columns_and_keep_passage_crossings() -> None:
    layout = np.full((150, 200), PASSAGE, dtype=np.uint8)
    layout[:, 98:103] = COLUMN
    area = Area(polygon=[[10, 10], [190, 10], [190, 140], [10, 140]])
    tracks = {1: [TrackPoint(i, float(x), 75.) for i, x in enumerate(range(20, 181, 5))]}
    candidates = np.array([[100, 10, 100, 140], [140, 10, 140, 140]], dtype=float)
    found = suggest_lines(area, 0, tracks, 200, 150, 1, candidates=candidates, scene_layout=layout)
    assert len(found) == 1
    assert found[0].people == 1
    line = found[0].line
    assert passage_support(np.array([line.x1, line.y1, line.x2, line.y2]), layout) == 1


def test_majority_preserves_occluded_and_unobserved_pixels() -> None:
    pytest.importorskip("av")
    from foot_overlay.high_precision.scene import vote_layout

    samples = np.array([[PASSAGE, COLUMN, COLUMN], [PASSAGE, COLUMN, PASSAGE],
                        [UNKNOWN, UNKNOWN, UNKNOWN]], dtype=np.uint8).reshape(3, 1, 3)
    assert vote_layout(iter(samples), (1, 3)).tolist() == [[PASSAGE, COLUMN, UNKNOWN]]
    with pytest.raises(ValueError, match="解像度"):
        vote_layout(iter(samples), (3, 1))


def test_green_surface_drives_candidate_areas_and_clips_lines() -> None:
    layout = np.zeros((100, 150), dtype=np.uint8)
    layout[20:81, 30:121] = PASSAGE
    layout[45:56, 70:76] = COLUMN
    areas = scene_areas(layout)
    assert len(areas) == 1 and areas[0].from_scene
    assert areas[0].contains(50, 50) and not areas[0].contains(5, 50)
    segments, support = split_candidates(np.array([[0, 50, 149, 50]]), layout, green_only=True)
    assert segments.tolist() == [[30, 50, 69, 50], [76, 50, 120, 50]]
    assert support.tolist() == [1, 1]
