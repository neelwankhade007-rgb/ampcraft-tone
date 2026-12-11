import json
from pathlib import Path

import numpy as np
import soundfile as sf

from tone_engine.cli import main
from tone_engine.pipeline import ToneAdaptResult, run_tone_adapt
from tone_engine.schemas import AmpFamily
from tone_engine.schemas.document import DocumentChunk, RetrievedChunk


def _write_test_wav(path: Path, sr: int = 44100, duration_sec: float = 2.0) -> Path:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    raw = (
        0.6 * np.sin(2 * np.pi * 110.0 * t)
        + 0.4 * np.sin(2 * np.pi * 220.0 * t)
        + 0.3 * np.sin(2 * np.pi * 440.0 * t)
    )
    wave = np.tanh(6.0 * raw).astype(np.float32)
    sf.write(str(path), wave, sr)
    return path


def test_run_tone_adapt_with_mocked_rag_and_audio(tmp_path: Path):
    wav_path = _write_test_wav(tmp_path / "stem.wav")

    def fake_rag_fn(song_title: str, artist: str = "", device_id: str = "tonelib_gfx"):
        return [
            RetrievedChunk(
                chunk=DocumentChunk(
                    chunk_id="rag-1",
                    document_id="doc-1",
                    text=(
                        "Faint uses a Mesa Boogie Dual Rectifier into a 4x12 Vintage 30 cab "
                        "with a Tube Screamer boost and humbucker pickups."
                    ),
                    chunk_index=0,
                    metadata={"source_uri": "https://example.com/faint", "source_type": "rig_rundown"},
                ),
                rank=1,
                combined_score=0.03,
            )
        ]

    result = run_tone_adapt(
        song_title="Faint",
        artist="Linkin Park",
        section="chorus",
        audio_path=wav_path,
        device_id="tonelib_gfx",
        user_pickup="humbucker",
        use_rag=True,
        use_llm=False,
        rag_fn=fake_rag_fn,
    )

    assert isinstance(result, ToneAdaptResult)
    assert AmpFamily.MESA_RECTIFIER in result.blueprint.amp_families
    assert result.acoustic_profile is not None
    assert result.dsp_explanation is not None
    assert result.preset.device_id == "tonelib_gfx"
    assert any(b.display_name == "Mesa Rect" for b in result.preset.signal_chain)
    assert any(ev.source_type == "dsp" for ev in result.blueprint.evidence)


def test_run_tone_adapt_no_rag_dsp_only(tmp_path: Path):
    wav_path = _write_test_wav(tmp_path / "dsp_only.wav")

    result = run_tone_adapt(
        song_title="Test Riff",
        audio_path=wav_path,
        use_rag=False,
        use_llm=False,
    )

    assert isinstance(result, ToneAdaptResult)
    assert result.acoustic_profile is not None
    assert result.dsp_explanation is not None
    assert len(result.preset.signal_chain) >= 2


def test_cli_list_devices_and_json_output(tmp_path: Path, capsys):
    assert main(["--list-devices"]) == 0
    out_list = capsys.readouterr().out
    assert "tonelib_gfx" in out_list
    assert "ToneLib GFX" in out_list

    wav_path = _write_test_wav(tmp_path / "cli_test.wav")
    assert (
        main(
            [
                "--song",
                "Test Song",
                "--no-rag",
                "--no-llm",
                "--audio",
                str(wav_path),
                "--json",
            ]
        )
        == 0
    )
    raw_json = capsys.readouterr().out
    parsed = json.loads(raw_json)
    assert parsed["blueprint"]["song_title"] == "Test Song"
    assert parsed["preset"]["device_id"] == "tonelib_gfx"
    assert parsed["acoustic_profile"] is not None

    # Text mode with --show-dsp and --show-blueprint
    assert (
        main(
            [
                "--song",
                "Test Song",
                "--no-rag",
                "--no-llm",
                "--audio",
                str(wav_path),
                "--show-dsp",
                "--show-blueprint",
            ]
        )
        == 0
    )
    text_out = capsys.readouterr().out
    assert "=== DSP Analysis: Test Song ===" in text_out
    assert "=== SongToneBlueprint: Test Song" in text_out
    assert "=== ToneLib GFX Preset: Test Song" in text_out


def test_cli_user_rig_flags(tmp_path: Path, capsys):
    wav_path = _write_test_wav(tmp_path / "rig_flags.wav")
    assert (
        main(
            [
                "--song",
                "Rig Test",
                "--no-rag",
                "--no-llm",
                "--audio",
                str(wav_path),
                "--guitar",
                "HH Electric",
                "--pickup",
                "humbucker",
                "--output",
                "guitar_amp",
                "--json",
            ]
        )
        == 0
    )
    parsed = json.loads(capsys.readouterr().out)
    cab_block = next(b for b in parsed["preset"]["signal_chain"] if b["slot"] == "CAB_IR")
    assert cab_block["enabled"] is False
    assert any("HH Electric" in n for n in parsed["preset"]["rig_notes"])
