"""
tests/test_classifier.py
========================
Unit tests for the pure-Python / NumPy parts of classifier.py.

Scope
-----
* custom_collate       – batch assembly, None-item filtering

The data splits and the training helpers are on the `research` branch with the training code.

No GPU, no trained model, and no network access required.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from classifier import custom_collate  # noqa: E402


def test_custom_collate_filters_none():
    """Ensure custom_collate gracefully drops None records resulting from corrupt images."""
    mock_batch = [
        {"pixel_values": torch.zeros((3, 224, 224)), "label": torch.tensor([1.0, 0.0])},
        None,
        {"pixel_values": torch.ones((3, 224, 224)), "label": torch.tensor([0.0, 1.0])},
    ]

    result = custom_collate(mock_batch)
    assert result is not None
    assert result["pixel_values"].shape == (2, 3, 224, 224)
    assert result["labels"].shape == (2, 2)
    assert torch.all(result["labels"][1] == torch.tensor([0.0, 1.0]))


def test_custom_collate_empty():
    """Ensure custom_collate handles entirely empty/corrupt batches."""
    assert custom_collate([None, None]) == (None, None)
    assert custom_collate([]) == (None, None)


def test_a_model_loaded_from_the_hub_is_moved_to_the_classifier_s_device():
    """A first start downloads the models from the Hub. Left on the CPU there, a model failed
    every inference on a GPU node, and the "all" ensemble silently went on without it
    (atrium-digital-convert#5: 3 of 5 models, 533 pages)."""
    from unittest.mock import MagicMock, patch

    import classifier

    clf = classifier.ImageClassifier.__new__(classifier.ImageClassifier)
    clf.device = torch.device("cpu")
    clf.model = MagicMock()
    clf.model.config.num_labels = 11
    loaded = MagicMock()
    with (
        patch.object(
            classifier.AutoModelForImageClassification, "from_pretrained", return_value=loaded
        ) as from_pretrained,
        patch.object(classifier.AutoImageProcessor, "from_pretrained", return_value="processor"),
    ):
        clf.load_from_hub("ufal/vit-historical-page", revision="v2.4")
    loaded.to.assert_called_once_with(clf.device)
    assert clf.model is loaded.to.return_value and clf.processor == "processor"
    assert from_pretrained.call_args.kwargs["revision"] == "v2.4"
    assert from_pretrained.call_args.kwargs["num_labels"] == 11


@pytest.mark.slow
def test_image_classifier_instantiation():
    """Test actual model loading logic (marked slow to skip in fast CI)."""
    from classifier import ImageClassifier

    try:
        clf = ImageClassifier(checkpoint="google/vit-base-patch16-224", num_labels=11)
        assert clf.model is not None
        assert clf.processor is not None
        assert clf.model.config.num_labels == 11
    except Exception as e:
        pytest.fail(f"Failed to load checkpoint: {e}")


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════


def _pixel_tensor(b=3, h=4, w=4):
    """Return a minimal (C, H, W) float tensor suitable for pixel_values."""
    return torch.zeros(b, h, w)


def _item(label=None, n_classes=5):
    """Build a dataset-item dict as produced by ImageDataset.__getitem__."""
    lbl = torch.zeros(n_classes) if label is None else label
    return {"pixel_values": _pixel_tensor(), "label": lbl}


# ════════════════════════════════════════════════════════════════════════════
# custom_collate
# ════════════════════════════════════════════════════════════════════════════
class TestCustomCollate:
    """custom_collate filters None entries and stacks pixel_values / labels."""

    def test_valid_batch_returns_dict(self):
        batch = [_item(), _item()]
        result = custom_collate(batch)
        assert isinstance(result, dict)
        assert "pixel_values" in result
        assert "labels" in result

    def test_pixel_values_stacked_correctly(self):
        batch = [_item() for _ in range(3)]
        result = custom_collate(batch)
        # Shape: (batch_size, channels, H, W)
        assert result["pixel_values"].shape == (3, 3, 4, 4)

    def test_none_items_filtered_before_stacking(self):
        batch = [None, _item(), None, _item()]
        result = custom_collate(batch)
        assert isinstance(result, dict)
        assert result["pixel_values"].shape[0] == 2

    def test_all_none_batch_returns_sentinel(self):
        """Entirely-None batch should return the (None, None) sentinel that
        infer_dataloader checks for before processing."""
        result = custom_collate([None, None])
        # The function returns a tuple (None, None) – not a dict
        assert result == (None, None)

    def test_labels_stacked_into_2d_float_tensor(self):
        labels = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]
        batch = [{"pixel_values": _pixel_tensor(), "label": lbl} for lbl in labels]
        result = custom_collate(batch)
        assert result["labels"].shape == (2, 2)
        assert result["labels"].dtype == torch.float32

    def test_none_labels_produce_empty_tensor(self):
        batch = [
            {"pixel_values": _pixel_tensor(), "label": None},
            {"pixel_values": _pixel_tensor(), "label": None},
        ]
        result = custom_collate(batch)
        assert result["labels"].numel() == 0

    def test_numpy_label_converted_to_tensor(self):
        lbl = np.array([0.0, 1.0, 0.0])
        batch = [{"pixel_values": _pixel_tensor(), "label": lbl}]
        result = custom_collate(batch)
        assert isinstance(result["labels"], torch.Tensor)
        assert result["labels"].shape == (1, 3)

    def test_list_label_converted_to_tensor(self):
        batch = [{"pixel_values": _pixel_tensor(), "label": [1.0, 0.0]}]
        result = custom_collate(batch)
        assert isinstance(result["labels"], torch.Tensor)
