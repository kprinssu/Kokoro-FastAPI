"""Startup voice prewarm: env parsing and warmup behavior."""

from unittest.mock import AsyncMock

from api.src.core.config import Settings, settings
from api.src.inference import model_manager as mm
from api.src.inference.model_manager import ModelManager


def test_prewarm_voices_parse_from_env(tmp_path):
    env_file = tmp_path / "dotenv"
    env_file.write_text('PREWARM_VOICES=["af_heart","zf_xiaobei"]\n', encoding="utf-8")

    loaded = Settings(_env_file=str(env_file))

    assert loaded.prewarm_voices == ["af_heart", "zf_xiaobei"]


async def test_warmup_prewarms_listed_voices(monkeypatch):
    manager = ModelManager()
    generated = []

    async def fake_generate(text, voice, **kwargs):
        generated.append(voice[0])
        if False:
            yield None

    async def fake_voice_path(name):
        if name == "missing_voice":
            raise FileNotFoundError(name)
        return f"/voices/{name}.pt"

    monkeypatch.setattr(manager, "initialize", AsyncMock())
    monkeypatch.setattr(manager, "load_model", AsyncMock())
    monkeypatch.setattr(manager, "generate", fake_generate)
    monkeypatch.setattr(
        mm.paths, "list_voices", AsyncMock(return_value=["af_heart", "zf_xiaobei"])
    )
    monkeypatch.setattr(mm.paths, "get_voice_path", fake_voice_path)
    monkeypatch.setattr(
        settings, "prewarm_voices", ["zf_xiaobei", "missing_voice", "af_heart"]
    )

    await manager.initialize_with_warmup(None)

    # default voice warms up first; the list adds zf_xiaobei, skips the unknown
    # voice and does not repeat the default
    assert generated == ["af_heart", "zf_xiaobei"]
