"""MiCLA Table IV ViT-B/16 baselines (EAT, SSLAM, AudioMosaic, BAT) from their official Hugging Face releases.

Each model runs the release's own code. EAT and SSLAM are built from their model files directly, because the
``EATModel`` wrapper breaks in both ``transformers`` lines: 5.x needs a ``post_init`` call it never makes, and 4.x does
not copy its nested relative imports. AudioMosaic's ``modeling.py`` imports ``torchlibrosa``.

Every model takes 1024 x 128 log-mel frames (10.24 s at 16 kHz) and returns a CLS token followed by 512 patch tokens;
``pool`` picks the patch-token mean (the repo's time-averaged default) or the CLS token.
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path

import torch

from .base import AudioEncoder

_FRAMES = 1024


def _kaldi_fbank(audio: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """AST-style Kaldi log-mel per clip, zero-padded or cut to 1024 frames before ``(x - mean) / std``; (B, 1, 1024, 128)."""
    import torchaudio

    out = []
    for wave in audio:
        fbank = torchaudio.compliance.kaldi.fbank(
            (wave - wave.mean())[None],
            htk_compat=True,
            sample_frequency=16_000,
            use_energy=False,
            window_type="hanning",
            num_mel_bins=128,
            dither=0.0,
            frame_shift=10,
        )
        fbank = torch.nn.functional.pad(fbank, (0, 0, 0, max(0, _FRAMES - fbank.shape[0])))[:_FRAMES]
        out.append((fbank - mean) / std)
    return torch.stack(out).unsqueeze(1)


def _pool(tokens: torch.Tensor, pool: str) -> torch.Tensor:
    """Reduce ``(B, 1 + N, D)`` tokens, CLS first, to ``(B, D)``."""
    return tokens[:, 0] if pool == "cls" else tokens[:, 1:].mean(1)


def _check_pool(pool: str, allowed: tuple[str, ...]) -> str:
    if pool not in allowed:
        raise ValueError(f"pool must be one of {allowed}, got {pool!r}")
    return pool


def _file_module(model_dir: str, name: str):
    """Import ``<model_dir>/<name>.py`` inside a private package, so relative imports resolve and same-named files cannot collide."""
    package = "_ssl_vit_" + "".join(c if c.isalnum() else "_" for c in Path(model_dir).name)
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(model_dir)]
        sys.modules[package] = module
    return importlib.import_module(f"{package}.{name}")


class EATEncoder(AudioEncoder):
    """``model_dir`` is a snapshot of worstchan/EAT-base_epoch30_pretrain or ta012/SSLAM_pretrain, which ships SSLAM in EAT's format."""

    sample_rate: int = 16_000

    def __init__(self, model_dir: str, pool: str = "mean") -> None:
        from safetensors.torch import load_file

        self._pool = _check_pool(pool, ("mean", "cls"))
        cfg = types.SimpleNamespace(**json.loads((Path(model_dir) / "config.json").read_text()))
        self._model = _file_module(model_dir, "eat_model").EAT(cfg)
        weights = load_file(Path(model_dir) / "model.safetensors")
        self._model.load_state_dict({k.removeprefix("model."): v for k, v in weights.items()}, strict=True)
        self._model.eval()
        self.embedding_dim = cfg.embed_dim

    def embed(self, audio: torch.Tensor) -> torch.Tensor:
        # The model card's normalisation divides by twice the AudioSet std.
        x = _kaldi_fbank(audio, mean=-4.268, std=4.569 * 2)
        with torch.no_grad():
            return _pool(self._model.extract_features(x), self._pool)


class BATEncoder(AudioEncoder):
    """``model_dir`` is a snapshot of lrauch/BAT-vit-b16-pretrainedAS2M; its own processor makes the dB, per-clip min-max mel input."""

    sample_rate: int = 16_000

    def __init__(self, model_dir: str, pool: str = "mean") -> None:
        from transformers import AutoModel

        self._pool = _check_pool(pool, ("mean", "cls"))
        self._model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).eval()
        self._processor = _file_module(model_dir, "processing_bat").BatAudioProcessor.from_pretrained(model_dir)
        self.embedding_dim = self._model.config.hidden_size

    def embed(self, audio: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tokens = self._model(input_features=self._processor(audio), return_dict=True).last_hidden_state
        return _pool(tokens, self._pool)


class AudioMosaicEncoder(AudioEncoder):
    """``model_dir`` is a snapshot of hanxunh/AudioMosaic-vit-b16-pretrained; ``pool="proj"`` returns its NT-Xent projector output."""

    sample_rate: int = 16_000

    def __init__(self, model_dir: str, pool: str = "mean") -> None:
        self._pool = _check_pool(pool, ("mean", "cls", "proj"))
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        self._norm = cfg["audio_preprocessing"]
        # The release's loader imports its sibling ``modeling.py`` by bare name.
        sys.path.insert(0, model_dir)
        try:
            self._model = _file_module(model_dir, "load_model").load_pretrained_encoder(repo_dir=model_dir)
        finally:
            sys.path.remove(model_dir)
        self.embedding_dim = cfg["project_embedding_dim"] if pool == "proj" else cfg["embed_dim"]

    def embed(self, audio: torch.Tensor) -> torch.Tensor:
        x = _kaldi_fbank(audio, mean=self._norm["norm_mean"], std=self._norm["norm_std"])
        with torch.no_grad():
            out = self._model(x)
        # "proj" follows the release's own path: mean of all tokens, fc_norm, then the projector.
        return out["z"] if self._pool == "proj" else _pool(out["toks"], self._pool)
