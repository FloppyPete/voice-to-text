"""Speaker encoder offline load (mock SpeechBrain; no network/GPU)."""

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest


def _install_fake_speechbrain(enc_cls_mock):
    sb = ModuleType("speechbrain")
    inference = ModuleType("speechbrain.inference")
    speaker = ModuleType("speechbrain.inference.speaker")
    speaker.EncoderClassifier = enc_cls_mock
    inference.speaker = speaker
    sb.inference = inference
    sys.modules["speechbrain"] = sb
    sys.modules["speechbrain.inference"] = inference
    sys.modules["speechbrain.inference.speaker"] = speaker


def test_from_hparams_overrides_pretrained_path_to_absolute_local(tmp_path, monkeypatch):
    model_dir = tmp_path / "spkrec-ecapa-voxceleb"
    model_dir.mkdir()
    (model_dir / "hyperparams.yaml").write_text("pretrained_path: speechbrain/spkrec-ecapa-voxceleb\n")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    mock_classifier = MagicMock()
    mock_classifier.encode_batch.return_value = MagicMock(
        squeeze=lambda: MagicMock(
            cpu=lambda: MagicMock(numpy=lambda: __import__("numpy").zeros(192))
        )
    )
    enc_cls = MagicMock(from_hparams=MagicMock(return_value=mock_classifier))
    _install_fake_speechbrain(enc_cls)

    from utils.speaker_encoder import SpeakerEncoder

    enc = SpeakerEncoder(str(model_dir))
    enc.embed_pcm(b"\x00\x01" * 8000)

    enc_cls.from_hparams.assert_called_once()
    _, kwargs = enc_cls.from_hparams.call_args
    local = str(model_dir.resolve())
    assert kwargs["overrides"] == {"pretrained_path": local}
    assert kwargs["source"] == local
    assert kwargs["savedir"] == local
