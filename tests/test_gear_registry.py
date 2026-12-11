import json
from pathlib import Path

import numpy as np
import pytest

from tone_engine.dsp import analyze_signal, compare_profiles, preprocess_signal
from tone_engine.gear import GearRegistry
from tone_engine.schemas import AmpFamily, CabType, FxType


def test_tonelib_gfx_profile_counts_and_lookups():
    registry = GearRegistry()
    devices = registry.list_devices()
    assert any(d.device_id == "tonelib_gfx" for d in devices)

    summary = registry.summarize_device("tonelib_gfx")
    assert summary["amp_count"] == 22
    assert summary["cab_count"] == 36
    assert summary["effect_count"] == 69
    assert summary["supports_custom_ir"] is True
    assert summary["effects_by_slot"] == {
        "DYNAMICS_FILTER": 15,
        "DRIVE": 11,
        "MOD_SFX": 17,
        "DELAY": 11,
        "REVERB": 15,
    }

    custom_cabs = registry.find_cabs("tonelib_gfx", cab_type=CabType.CUSTOM_IR)
    assert len(custom_cabs) == 1
    assert custom_cabs[0].is_user_slot is True
    assert custom_cabs[0].module == "IR Processor"

    greenbacks = registry.find_cabs("tonelib_gfx", cab_type=CabType.CAB_4X12_GREENBACK)
    assert any(c.display_name == '4x12" Greenback' for c in greenbacks)

    v30s = registry.find_cabs("tonelib_gfx", cab_type=CabType.CAB_4X12_V30)
    assert any(c.display_name == 'Mesa Rectifier (4x12")' for c in v30s)

    mesa_amps = registry.find_amps("tonelib_gfx", family=AmpFamily.MESA_RECTIFIER)
    assert len(mesa_amps) == 1
    assert mesa_amps[0].display_name == "Mesa Rect"
    assert mesa_amps[0].based_on == "Mesa Boogie Dual Rectifier"

    ts = registry.find_effects("tonelib_gfx", fx_type=FxType.TUBESCREAMER)
    assert len(ts) == 1
    assert ts[0].display_name == "T-Scream"
    assert "TS808" in ts[0].based_on

    doublers = registry.find_effects("tonelib_gfx", fx_type=FxType.DOUBLER)
    assert len(doublers) == 1
    assert doublers[0].display_name == "Doubler"

    eqs = registry.find_effects("tonelib_gfx", fx_type=FxType.EQ_GRAPHIC)
    assert any(fx.display_name == "Studio EQ" for fx in eqs)


def test_unknown_device_raises_key_error():
    registry = GearRegistry()
    with pytest.raises(KeyError, match="Unknown device_id"):
        registry.get_device("nonexistent_modeler")


def test_custom_json_profile_plug_and_play(tmp_path: Path):
    custom_profile = {
        "device_id": "custom_mini_amp",
        "display_name": "Custom Mini Amp",
        "category": "practice_amp",
        "chain_mode": "fixed",
        "signal_chain_slots": ["AMP", "CAB_IR", "REVERB"],
        "supports_custom_ir": False,
        "amps": [
            {
                "id": "mini_clean",
                "display_name": "Mini Clean",
                "based_on": "Fender Deluxe",
                "family": "fender_blackface",
                "gain_range": [0.05, 0.4],
                "default_eq_character": "warm_clean",
                "knobs": [{"name": "Gain", "default_val": 3.0}],
            }
        ],
        "cabs": [],
        "effects": [],
        "quirks": [],
    }
    (tmp_path / "custom_mini_amp.json").write_text(
        json.dumps(custom_profile), encoding="utf-8"
    )

    registry = GearRegistry(profiles_dir=tmp_path)
    assert [d.device_id for d in registry.list_devices()] == ["custom_mini_amp"]
    amps = registry.find_amps("custom_mini_amp", family=AmpFamily.FENDER_BLACKFACE)
    assert len(amps) == 1
    assert amps[0].display_name == "Mini Clean"


def test_comparator_air_guard_suppresses_noise_floor_recommendations():
    sr = 44100
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    wave = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    base = analyze_signal(preprocess_signal(wave, sr=sr), sr=sr)

    # Both air bands below -22 dB, even with a large 10 dB delta -> guard suppresses air rec
    target_low_air = base.model_copy(
        update={
            "spectral": base.spectral.model_copy(
                update={"eq_bands_db": {**base.spectral.eq_bands_db, "air": -25.0}}
            )
        }
    )
    current_low_air = base.model_copy(
        update={
            "spectral": base.spectral.model_copy(
                update={"eq_bands_db": {**base.spectral.eq_bands_db, "air": -35.0}}
            )
        }
    )
    comp_suppressed = compare_profiles(target_low_air, current_low_air)
    assert not any("Air / Fizz" in rec for rec in comp_suppressed.recommendations)

    # Target air band above -22 dB with delta >= 2.5 dB -> emits air recommendation
    target_bright_air = base.model_copy(
        update={
            "spectral": base.spectral.model_copy(
                update={"eq_bands_db": {**base.spectral.eq_bands_db, "air": -15.0}}
            )
        }
    )
    comp_emitted = compare_profiles(target_bright_air, current_low_air)
    assert any("Air / Fizz" in rec for rec in comp_emitted.recommendations)
