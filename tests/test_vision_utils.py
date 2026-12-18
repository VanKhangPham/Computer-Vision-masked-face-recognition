import numpy as np
import pytest

from config import CFG
from src.vision_utils import TemporalSmoother, decode_prediction, prepare_classifier_input


@pytest.mark.parametrize(
    "probs, expected_label, expected_status",
    [
        ([0.8, 0.1, 0.1], "Mask OK", "correct_mask"),
        ([0.1, 0.7, 0.2], "Mask Wrong", "incorrect_mask"),
        ([0.2, 0.1, 0.7], "No Mask", "without_mask"),
    ],
)
def test_decode_prediction_three_classes(probs, expected_label, expected_status):
    label, confidence, status = decode_prediction(np.array(probs, dtype=np.float32))

    assert label == expected_label
    assert status == expected_status
    assert np.isclose(confidence, max(probs))


def test_decode_prediction_rejects_wrong_class_count():
    with pytest.raises(ValueError):
        decode_prediction(np.array([0.2, 0.8], dtype=np.float32))


def test_prepare_classifier_input_normalizes_uint8_image():
    image = np.full((32, 32, 3), 255, dtype=np.uint8)
    prepared = prepare_classifier_input(image)

    assert prepared.shape == (*CFG.IMAGE_SIZE, 3)
    assert prepared.dtype == np.float32
    assert np.max(prepared) <= 1.0
    assert np.min(prepared) >= 0.0


def test_temporal_smoother_blends_probabilities():
    smoother = TemporalSmoother(alpha=0.5, max_distance=100, ttl=2)
    faces = [(0, 0, 20, 20, 0.9)]

    first = smoother.update(faces, [np.array([0.8, 0.1, 0.1], dtype=np.float32)])
    second = smoother.update(faces, [np.array([0.2, 0.1, 0.7], dtype=np.float32)])

    assert np.allclose(first[0], [0.8, 0.1, 0.1], atol=1e-5)
    assert np.allclose(second[0], [0.5, 0.1, 0.4], atol=1e-5)
