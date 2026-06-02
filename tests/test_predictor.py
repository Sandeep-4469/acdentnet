"""Tests for acdentnet package."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from acdentnet import DiscrepancyPredictor, DiscrepancyResult, FormulaResult
from acdentnet.discrepancy import compute_discrepancy
from acdentnet.keypoints import build_lines, decode_heatmap, detect_arch

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def dummy_heatmap() -> np.ndarray:
    """14 heatmaps with a single peak each at fixed positions."""
    hm = np.zeros((14, 128, 128), dtype=np.float32)
    positions = [
        (32, 32), (32, 40),   # scale line
        (50, 20), (50, 35),   # incisor_1 / maxilla arc_a  (left side)
        (70, 20), (70, 35),   # incisor_2 / maxilla arc_b  (right side)
        (50, 70), (50, 85),   # incisor_3
        (70, 70), (70, 85),   # incisor_4
        (30, 10), (30, 25),   # left_arc  (lower x → left)
        (90, 80), (90, 95),   # right_arc (higher x → right)
    ]
    for i, (y, x) in enumerate(positions):
        hm[i, y, x] = 1.0
    return hm


@pytest.fixture
def mandible_lines():
    def _ln(name, x1, y1, x2, y2, px, mm):
        return {"name": name, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "length_px": px, "length_mm": mm}
    return [
        _ln("scale",     10,  10,  50,  10,  40.0, 5.0),
        _ln("incisor_1", 60,  10,  85,  10,  25.0, 6.0),
        _ln("incisor_2", 85,  10, 110,  10,  25.0, 5.5),
        _ln("incisor_3", 110, 10, 135,  10,  25.0, 5.5),
        _ln("incisor_4", 135, 10, 160,  10,  25.0, 5.0),
        _ln("left_arc",  20,  50,  60,  80,  50.0, 22.0),
        _ln("right_arc", 200, 50, 240,  80,  50.0, 22.5),
    ]


@pytest.fixture
def maxilla_lines():
    def _ln(name, x1, y1, x2, y2, px, mm):
        return {"name": name, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "length_px": px, "length_mm": mm}
    return [
        _ln("scale",     10,  10,  50,  10, 40.0, 5.0),
        _ln("left_arc",  20,  50,  60,  80, 50.0, 23.0),
        _ln("right_arc", 200, 50, 240,  80, 50.0, 23.5),
    ]


# ---------------------------------------------------------------------------
# Keypoints
# ---------------------------------------------------------------------------

class TestDecodeHeatmap:
    def test_returns_14_coords(self, dummy_heatmap):
        coords, confs = decode_heatmap(dummy_heatmap)
        assert len(coords) == 14
        assert len(confs) == 14

    def test_peak_confidence_is_one(self, dummy_heatmap):
        _, confs = decode_heatmap(dummy_heatmap)
        assert all(c == pytest.approx(1.0) for c in confs)

    def test_coords_scaled_to_img_size(self, dummy_heatmap):
        coords, _ = decode_heatmap(dummy_heatmap)
        for x, y in coords:
            assert 0 <= x <= 512
            assert 0 <= y <= 512


class TestDetectArch:
    def test_mandible_high_all_confs(self):
        confs = [1.0] * 14
        assert detect_arch(confs) == "mandible"

    def test_maxilla_low_later_confs(self):
        confs = [1.0] * 6 + [0.01] * 8
        assert detect_arch(confs) == "maxilla"


class TestBuildLines:
    def test_mandible_returns_7_lines(self, dummy_heatmap):
        coords, _ = decode_heatmap(dummy_heatmap)
        lines = build_lines(coords, "mandible")
        assert len(lines) == 7

    def test_maxilla_returns_3_lines(self, dummy_heatmap):
        coords, _ = decode_heatmap(dummy_heatmap)
        lines = build_lines(coords, "maxilla")
        assert len(lines) == 3

    def test_has_length_mm(self, dummy_heatmap):
        coords, _ = decode_heatmap(dummy_heatmap)
        lines = build_lines(coords, "mandible")
        assert all("length_mm" in ln for ln in lines)

    def test_arcs_sorted_left_right(self, dummy_heatmap):
        coords, _ = decode_heatmap(dummy_heatmap)
        lines = build_lines(coords, "mandible")
        left = next(ln for ln in lines if ln["name"] == "left_arc")
        right = next(ln for ln in lines if ln["name"] == "right_arc")
        left_cx = (left["x1"] + left["x2"]) / 2
        right_cx = (right["x1"] + right["x2"]) / 2
        assert left_cx < right_cx


# ---------------------------------------------------------------------------
# Discrepancy formulas
# ---------------------------------------------------------------------------

class TestComputeDiscrepancy:
    def test_mandible_result(self, mandible_lines):
        r = compute_discrepancy(mandible_lines, "mandible", "male")
        assert r.arch == "mandible"
        assert r.lower_incisor_sum_mm == pytest.approx(22.0)
        assert r.left_available_mm == pytest.approx(22.0)
        assert r.right_available_mm == pytest.approx(22.5)

    def test_tanaka_mandible_formula(self, mandible_lines):
        r = compute_discrepancy(mandible_lines, "mandible", "male")
        expected_pred = (22.0 / 2.0) + 10.5  # = 21.5
        assert r.tanaka.predicted_per_side_mm == pytest.approx(expected_pred)

    def test_tanaka_maxilla_formula(self, maxilla_lines):
        r = compute_discrepancy(maxilla_lines, "maxilla", "male", lower_incisor_sum_mm=22.0)
        expected_pred = (22.0 / 2.0) + 11.0  # = 22.0
        assert r.tanaka.predicted_per_side_mm == pytest.approx(expected_pred)

    def test_maxilla_requires_incisor_sum(self, maxilla_lines):
        with pytest.raises(ValueError, match="lower_incisor_sum_mm"):
            compute_discrepancy(maxilla_lines, "maxilla", "male")

    def test_discrepancy_sign(self, mandible_lines):
        r = compute_discrepancy(mandible_lines, "mandible", "male")
        # available=22.0, predicted=21.5 → positive (spacing)
        assert r.tanaka.left_discrepancy_mm > 0

    def test_to_dict_keys(self, mandible_lines):
        r = compute_discrepancy(mandible_lines, "mandible", "male")
        d = r.to_dict()
        assert "tanaka_johnston" in d
        assert "moyers" in d
        assert "lower_incisor_sum_mm" in d


class TestFormulaResult:
    def test_interpretation_spacing(self):
        fr = FormulaResult("T", 21.5, 1.5, 1.0, 1.25)
        assert "spacing" in fr.interpretation()

    def test_interpretation_crowding(self):
        fr = FormulaResult("T", 21.5, -1.5, -1.0, -1.25)
        assert "crowding" in fr.interpretation()


# ---------------------------------------------------------------------------
# DiscrepancyPredictor (mocked model)
# ---------------------------------------------------------------------------

def _make_mock_predictor(tmp_path, dummy_heatmap):
    weights = tmp_path / "dummy.pth"
    weights.touch()

    import torch

    hm_tensor = torch.from_numpy(dummy_heatmap).unsqueeze(0)

    with patch("acdentnet.predictor._load_checkpoint"):
        with patch("acdentnet.predictor.HeatmapNet") as MockNet:
            mock_model = MagicMock()
            mock_model.return_value = hm_tensor
            mock_model.eval.return_value = None
            MockNet.return_value = mock_model
            predictor = DiscrepancyPredictor(str(weights))
            predictor._model = mock_model
    return predictor


@pytest.fixture
def mock_predictor(tmp_path, dummy_heatmap):
    return _make_mock_predictor(tmp_path, dummy_heatmap)


class TestDiscrepancyPredictor:
    def test_model_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            DiscrepancyPredictor("/nonexistent/model.pth")

    def test_predict_returns_result(self, mock_predictor):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        result = mock_predictor.predict(img, arch="mandible")
        assert isinstance(result, DiscrepancyResult)

    def test_predict_to_json(self, mock_predictor):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        js = mock_predictor.predict_to_json(img, arch="mandible")
        data = json.loads(js)
        assert "tanaka_johnston" in data
        assert "moyers" in data

    def test_annotate_returns_pil(self, mock_predictor):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        result = mock_predictor.annotate(img, arch="mandible")
        assert isinstance(result, Image.Image)

    def test_annotate_and_save(self, mock_predictor, tmp_path):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        out = tmp_path / "out.jpg"
        returned = mock_predictor.annotate_and_save(img, out, arch="mandible")
        assert returned == out
        assert out.exists()

    def test_repr(self, mock_predictor):
        assert "DiscrepancyPredictor" in repr(mock_predictor)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

class TestCLI:
    def test_basic_output(self, tmp_path, capsys):
        img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        img_path = tmp_path / "test.jpg"
        img.save(img_path)
        weights = tmp_path / "dummy.pth"
        weights.touch()

        from acdentnet.cli import main

        mock_result = DiscrepancyResult(
            arch="mandible", gender="male", has_scale=True,
            lower_incisor_sum_mm=22.0,
            left_available_mm=22.5,
            right_available_mm=22.0,
            tanaka=FormulaResult("Tanaka-Johnston", 21.5, 1.0, 0.5, 0.75),
            moyers=FormulaResult("Moyers", 22.11, 0.39, -0.11, 0.14),
            lines=[],
        )

        with patch("acdentnet.cli.DiscrepancyPredictor") as MockPred:
            inst = MagicMock()
            inst.predict.return_value = mock_result
            MockPred.return_value = inst
            rc = main([str(img_path), "--model", str(weights), "--arch", "mandible", "--scale"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "Tanaka" in out
        assert "Moyers" in out

    def test_json_flag(self, tmp_path, capsys):
        img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        img_path = tmp_path / "test.jpg"
        img.save(img_path)
        weights = tmp_path / "dummy.pth"
        weights.touch()

        from acdentnet.cli import main

        mock_result = DiscrepancyResult(
            arch="mandible", gender="male", has_scale=True,
            lower_incisor_sum_mm=22.0,
            left_available_mm=22.5,
            right_available_mm=22.0,
            tanaka=FormulaResult("Tanaka-Johnston", 21.5, 1.0, 0.5, 0.75),
            moyers=FormulaResult("Moyers", 22.11, 0.39, -0.11, 0.14),
            lines=[],
        )

        with patch("acdentnet.cli.DiscrepancyPredictor") as MockPred:
            inst = MagicMock()
            inst.predict.return_value = mock_result
            MockPred.return_value = inst
            rc = main([str(img_path), "--model", str(weights), "--json", "--scale"])

        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert "tanaka_johnston" in data
