from __future__ import annotations

from tone_engine.blueprint.fusion import NEUTRAL_GUITAR_CAB_DB
from tone_engine.gear import GearRegistry
from tone_engine.schemas.audio import GainStage
from tone_engine.schemas.blueprint import FxIntent, SongToneBlueprint
from tone_engine.schemas.gear import (
    AmpFamily,
    AmpModelSpec,
    CabIRSpec,
    CabType,
    DeviceProfile,
    FxModelSpec,
    FxType,
    KnobSpec,
)
from tone_engine.schemas.preset import BlockPreset, KnobSetting, TranslatedPreset

_INTENSITY_FACTOR = {
    "subtle": 0.30,
    "moderate": 0.50,
    "heavy": 0.75,
}

_BRIGHTNESS_KEYWORDS = {
    "dark": ("warm", "dark", "vintage", "boxy", "deep"),
    "bright": ("bright", "cutting", "glassy", "chime", "aggressive", "snappy", "crisp"),
    "balanced": ("balanced", "tight", "modern", "focused", "clean"),
}


def _clamp_round(val: float, min_val: float, max_val: float) -> float:
    return round(max(min_val, min(max_val, val)), 1)


def _brightness_matches(cab_brightness_str: str, target: str) -> bool:
    lower = cab_brightness_str.lower()
    keywords = _BRIGHTNESS_KEYWORDS.get(target, ())
    return any(k in lower for k in keywords)


def _gain_range_distance(gain_range: tuple[float, float], gain_score: float) -> tuple[float, float]:
    lo, hi = gain_range
    if lo <= gain_score <= hi:
        range_dist = 0.0
    else:
        range_dist = min(abs(gain_score - lo), abs(gain_score - hi))
    midpoint = (lo + hi) / 2.0
    return range_dist, abs(gain_score - midpoint)


class ToneTranslator:
    """Translates a SongToneBlueprint into an explainable device-specific preset."""

    def __init__(self, registry: GearRegistry | None = None):
        self.registry = registry if registry is not None else GearRegistry()

    def _select_amp(
        self,
        blueprint: SongToneBlueprint,
        device: DeviceProfile,
    ) -> tuple[AmpModelSpec, bool, str]:
        for family in blueprint.amp_families:
            matches = self.registry.find_amps(device.device_id, family=family)
            if matches:
                best = min(
                    matches,
                    key=lambda a: abs(((a.gain_range[0] + a.gain_range[1]) / 2.0) - blueprint.gain_score),
                )
                return (
                    best,
                    False,
                    f"Matched target amp family '{family.value}' ({best.based_on}) closest to gain_score={blueprint.gain_score:.2f}.",
                )

        # Fallback substitution when requested amp family isn't on the target device
        is_bass = AmpFamily.BASS_SVT in blueprint.amp_families
        candidates = [
            a for a in device.amps if is_bass or a.family != AmpFamily.BASS_SVT
        ] or list(device.amps)

        best = min(
            candidates,
            key=lambda a: _gain_range_distance(a.gain_range, blueprint.gain_score),
        )
        requested = ", ".join(f.value for f in blueprint.amp_families) or "unspecified"
        return (
            best,
            True,
            f"Substituted '{best.display_name}' ({best.based_on}): target family [{requested}] not available on {device.display_name}; best gain_range match for {blueprint.gain_score:.2f}.",
        )

    def _build_amp_knobs(
        self,
        amp: AmpModelSpec,
        blueprint: SongToneBlueprint,
    ) -> list[KnobSetting]:
        eq = blueprint.eq_intent
        eq_db = eq.target_eq_bands_db or {}
        eq_source = "dsp" if eq.target_eq_bands_db is not None else "rag"

        bias_map = {
            "bass": ("bass", eq.bass_bias),
            "mid": ("mid", eq.mid_bias),
            "middle": ("mid", eq.mid_bias),
            "treble": ("treble", eq.treble_bias),
            "presence": ("high_mid", eq.high_mid_bias),
        }

        knobs: list[KnobSetting] = []
        lo, hi = amp.gain_range

        for spec in amp.knobs:
            key = spec.name.lower()
            span = spec.max_val - spec.min_val

            if key in ("gain", "drive"):
                norm = 0.5 if hi <= lo else max(0.0, min(1.0, (blueprint.gain_score - lo) / (hi - lo)))
                val = _clamp_round(spec.min_val + norm * span, spec.min_val, spec.max_val)
                reason = (
                    f"Scaled gain_score={blueprint.gain_score:.2f} ({blueprint.gain_stage.value}) "
                    f"within {amp.display_name} gain_range [{lo:.2f}, {hi:.2f}]"
                )
                source = "rag+dsp"
            elif key in bias_map:
                band_name, bias = bias_map[key]
                val = _clamp_round(spec.default_val + bias * 0.35 * span, spec.min_val, spec.max_val)
                if band_name in eq_db:
                    reason = f"Adjusted from {band_name} target ({eq_db[band_name]:+.1f} dB, bias={bias:+.2f})"
                else:
                    reason = f"Adjusted from {band_name} EQ bias ({bias:+.2f})"
                source = eq_source
            else:
                val = _clamp_round(spec.default_val, spec.min_val, spec.max_val)
                reason = "Balanced device default"
                source = "device_default"

            knobs.append(
                KnobSetting(
                    name=spec.name,
                    value=val,
                    min_val=spec.min_val,
                    max_val=spec.max_val,
                    unit=spec.unit,
                    reason=reason,
                    source=source,
                )
            )
        return knobs

    def _select_cab(
        self,
        blueprint: SongToneBlueprint,
        device: DeviceProfile,
    ) -> tuple[CabIRSpec, bool, str]:
        target_bright = blueprint.eq_intent.cab_brightness

        for cab_type in blueprint.cab_types:
            matches = self.registry.find_cabs(device.device_id, cab_type=cab_type)
            if cab_type != CabType.CUSTOM_IR:
                matches = [c for c in matches if not c.is_user_slot]
            if matches:
                bright_matches = [c for c in matches if _brightness_matches(c.brightness, target_bright)]
                chosen = bright_matches[0] if bright_matches else matches[0]
                return (
                    chosen,
                    False,
                    f"Matched cab_type '{cab_type.value}' with '{chosen.brightness}' character for {target_bright} top end.",
                )

        is_bass = AmpFamily.BASS_SVT in blueprint.amp_families
        candidates = [
            c
            for c in device.cabs
            if not c.is_user_slot and (is_bass or c.cab_type != CabType.BASS_CAB)
        ] or list(device.cabs)

        bright_matches = [c for c in candidates if _brightness_matches(c.brightness, target_bright)]
        chosen = bright_matches[0] if bright_matches else candidates[0]
        requested = ", ".join(c.value for c in blueprint.cab_types) or "unspecified"
        return (
            chosen,
            True,
            f"Substituted '{chosen.display_name}' ({chosen.cab_type.value}): requested cab [{requested}] unavailable; matched '{target_bright}' brightness.",
        )

    @staticmethod
    def _scale_fx_knobs(
        fx_spec: FxModelSpec,
        intensity: str,
        source: str,
        reason: str,
    ) -> list[KnobSetting]:
        factor = _INTENSITY_FACTOR.get(intensity, 0.50)
        knobs: list[KnobSetting] = []
        for spec in fx_spec.knobs:
            span = spec.max_val - spec.min_val
            val = _clamp_round(spec.min_val + factor * span, spec.min_val, spec.max_val)
            knobs.append(
                KnobSetting(
                    name=spec.name,
                    value=val,
                    min_val=spec.min_val,
                    max_val=spec.max_val,
                    unit=spec.unit,
                    reason=reason,
                    source=source,
                )
            )
        return knobs

    def _find_fx_with_fallback(
        self,
        device: DeviceProfile,
        fx_type: FxType,
        notes: str = "",
    ) -> tuple[FxModelSpec | None, bool]:
        exact = self.registry.find_effects(device.device_id, fx_type=fx_type)
        if exact:
            if fx_type == FxType.REVERB_HALL:
                notes_lower = notes.lower()
                if "ambient" not in notes_lower and "canyon" not in notes_lower:
                    preferred = next(
                        (fx for fx in exact if fx.id in ("hd_hall_rvb", "hall_rvb")),
                        exact[0],
                    )
                    return preferred, False
            return exact[0], False

        prefix = fx_type.value.split("_")[0] + "_"
        for fx in device.effects:
            if fx.fx_type.value.startswith(prefix):
                return fx, True

        return None, False

    @staticmethod
    def _build_tighten_boost_knobs(fx_spec: FxModelSpec, source: str) -> list[KnobSetting]:
        knobs: list[KnobSetting] = []
        for spec in fx_spec.knobs:
            k_lower = spec.name.lower()
            span = spec.max_val - spec.min_val
            if k_lower in ("drive", "gain"):
                val = _clamp_round(spec.min_val + 0.12 * span, spec.min_val, spec.max_val)
                k_reason = "Low drive (~12%) to tighten low end without mud"
            elif k_lower in ("level", "volume", "output"):
                val = _clamp_round(spec.min_val + 0.80 * span, spec.min_val, spec.max_val)
                k_reason = "High output (~80%) to push amp input tight"
            else:
                val = _clamp_round(spec.min_val + 0.60 * span, spec.min_val, spec.max_val)
                k_reason = "Mid/tone focus (~60%)"
            knobs.append(
                KnobSetting(
                    name=spec.name,
                    value=val,
                    min_val=spec.min_val,
                    max_val=spec.max_val,
                    unit=spec.unit,
                    reason=k_reason,
                    source=source,
                )
            )
        return knobs

    def translate(
        self,
        blueprint: SongToneBlueprint,
        device_id: str = "tonelib_gfx",
        user_pickup: str = "unknown",
    ) -> TranslatedPreset:
        device = self.registry.get_device(device_id)
        blocks: list[BlockPreset] = []
        added_model_ids: set[str] = set()

        # 1. Amp block
        amp, amp_sub, amp_reason = self._select_amp(blueprint, device)
        blocks.append(
            BlockPreset(
                slot="AMP",
                model_id=amp.id,
                display_name=amp.display_name,
                based_on=amp.based_on,
                is_substitution=amp_sub,
                selection_reason=amp_reason,
                knobs=self._build_amp_knobs(amp, blueprint),
            )
        )

        # 2. Cab / IR block
        cab, cab_sub, cab_reason = self._select_cab(blueprint, device)
        blocks.append(
            BlockPreset(
                slot="CAB_IR",
                module=cab.module,
                model_id=cab.id,
                display_name=cab.display_name,
                based_on=cab.brightness,
                is_substitution=cab_sub,
                selection_reason=cab_reason,
                knobs=[],
            )
        )

        # 3. Noise Gate for high gain
        if blueprint.gain_stage == GainStage.HIGH_GAIN or blueprint.gain_score >= 0.72:
            gates = self.registry.find_effects(device_id, fx_type=FxType.NOISE_GATE)
            if gates:
                gate = next((g for g in gates if g.id == "noise_gate"), gates[0])
                added_model_ids.add(gate.id)
                blocks.append(
                    BlockPreset(
                        slot=gate.slot,
                        model_id=gate.id,
                        display_name=gate.display_name,
                        based_on=gate.based_on,
                        selection_reason=f"Added noise gate for {blueprint.gain_stage.value} (gain_score={blueprint.gain_score:.2f}).",
                        knobs=self._scale_fx_knobs(gate, "moderate", "dsp", "High-gain noise suppression"),
                    )
                )

        # 4. Pickup Mode bridge on pickup mismatch
        if (
            user_pickup != "unknown"
            and blueprint.pickup_hint != "unknown"
            and user_pickup != blueprint.pickup_hint
        ):
            pickup_sims = self.registry.find_effects(device_id, fx_type=FxType.PICKUP_SIM)
            if pickup_sims:
                psim = pickup_sims[0]
                added_model_ids.add(psim.id)
                blocks.append(
                    BlockPreset(
                        slot=psim.slot,
                        model_id=psim.id,
                        display_name=psim.display_name,
                        based_on=psim.based_on,
                        selection_reason=(
                            f"Added {psim.display_name} to bridge user's '{user_pickup}' guitar "
                            f"toward target '{blueprint.pickup_hint}' voicing."
                        ),
                        knobs=self._scale_fx_knobs(psim, "moderate", "quirk", "Pickup voicing compensation"),
                    )
                )

        # 5. Map Blueprint FxIntents
        for fx_intent in blueprint.effects:
            fx_spec, is_sub = self._find_fx_with_fallback(
                device, fx_intent.fx_type, notes=fx_intent.notes
            )
            if fx_spec is None or fx_spec.id in added_model_ids:
                continue
            added_model_ids.add(fx_spec.id)
            reason = (
                f"Substituted '{fx_spec.display_name}' for '{fx_intent.fx_type.value}' ({fx_intent.role})"
                if is_sub
                else f"Mapped '{fx_intent.fx_type.value}' ({fx_intent.role}, {fx_intent.intensity})"
            )
            if fx_intent.notes:
                reason += f" — {fx_intent.notes}"

            if (
                fx_intent.fx_type in (FxType.TUBESCREAMER, FxType.OVERDRIVE)
                and fx_intent.role == "tighten_low_end"
            ):
                fx_knobs = self._build_tighten_boost_knobs(fx_spec, fx_intent.source)
            else:
                fx_knobs = self._scale_fx_knobs(
                    fx_spec,
                    fx_intent.intensity,
                    fx_intent.source,
                    f"Scaled for {fx_intent.intensity} {fx_intent.role}",
                )

            blocks.append(
                BlockPreset(
                    slot=fx_spec.slot,
                    model_id=fx_spec.id,
                    display_name=fx_spec.display_name,
                    based_on=fx_spec.based_on,
                    is_substitution=is_sub,
                    selection_reason=reason,
                    knobs=fx_knobs,
                )
            )

        # 6. Tightness Tube Screamer boost if crunch/high_gain and no drive block yet
        has_drive = any(b.slot == "DRIVE" for b in blocks)
        if (
            not has_drive
            and blueprint.tightness_score >= 0.65
            and blueprint.gain_stage in (GainStage.CRUNCH, GainStage.HIGH_GAIN)
        ):
            ts_list = self.registry.find_effects(device_id, fx_type=FxType.TUBESCREAMER)
            if ts_list and ts_list[0].id not in added_model_ids:
                ts = ts_list[0]
                added_model_ids.add(ts.id)
                blocks.append(
                    BlockPreset(
                        slot=ts.slot,
                        model_id=ts.id,
                        display_name=ts.display_name,
                        based_on=ts.based_on,
                        selection_reason=f"Added {ts.display_name} clean boost for tight pick attack (tightness={blueprint.tightness_score:.2f}).",
                        knobs=self._build_tighten_boost_knobs(ts, "dsp"),
                    )
                )

        # 7. Stereo Width Doubler
        if blueprint.stereo_width in ("wide_stereo", "very_wide_or_double_tracked"):
            has_stereo_fx = any(
                b.model_id in ("doubler", "chorus_st", "bi_chorus", "multi_tap_chorus")
                for b in blocks
            )
            if not has_stereo_fx:
                doublers = self.registry.find_effects(device_id, fx_type=FxType.DOUBLER)
                if doublers and doublers[0].id not in added_model_ids:
                    dbl = doublers[0]
                    added_model_ids.add(dbl.id)
                    blocks.append(
                        BlockPreset(
                            slot=dbl.slot,
                            model_id=dbl.id,
                            display_name=dbl.display_name,
                            based_on=dbl.based_on,
                            selection_reason=f"Added {dbl.display_name} to match target stereo width ('{blueprint.stereo_width}').",
                            knobs=self._scale_fx_knobs(dbl, "moderate", "dsp", "Stereo width emulation"),
                        )
                    )

        # 8. Graphic EQ when per-band dB adjustments vs neutral guitar cab exceed 1.5 dB
        eq = blueprint.eq_intent
        if eq.target_eq_bands_db is not None:
            eq_db = eq.target_eq_bands_db
            band_adjs = {
                band: round(max(-4.0, min(4.0, eq_db.get(band, neutral) - neutral)), 1)
                for band, neutral in NEUTRAL_GUITAR_CAB_DB.items()
            }
            slider_band_map = {
                "100hz": "bass",
                "125hz": "bass",
                "200hz": "bass",
                "250hz": "bass",
                "400hz": "low_mid",
                "500hz": "low_mid",
                "800hz": "mid",
                "1khz": "mid",
                "1.6khz": "high_mid",
                "2khz": "high_mid",
                "3.2khz": "high_mid",
                "4khz": "high_mid",
                "6.4khz": "treble",
                "8khz": "treble",
            }
            if any(abs(v) >= 1.5 for v in band_adjs.values()):
                eq_list = self.registry.find_effects(device_id, fx_type=FxType.EQ_GRAPHIC)
                if eq_list:
                    eq_spec = next(
                        (e for e in eq_list if e.id in ("studio_eq", "guitar_eq")),
                        eq_list[0],
                    )
                    if eq_spec.id not in added_model_ids:
                        eq_knobs: list[KnobSetting] = []
                        has_significant_slider = False
                        for spec in eq_spec.knobs:
                            mapped_band = slider_band_map.get(spec.name.lower())
                            if mapped_band is not None:
                                adj = band_adjs[mapped_band]
                                val = _clamp_round(adj, spec.min_val, spec.max_val)
                                if abs(val) >= 1.5:
                                    has_significant_slider = True
                                k_reason = f"{mapped_band} delta vs neutral cab ({adj:+.1f} dB)"
                            else:
                                val = 0.0
                                k_reason = "Sub/air extreme left flat"
                            eq_knobs.append(
                                KnobSetting(
                                    name=spec.name,
                                    value=val,
                                    min_val=spec.min_val,
                                    max_val=spec.max_val,
                                    unit=spec.unit,
                                    reason=k_reason,
                                    source="dsp",
                                )
                            )
                        if has_significant_slider:
                            added_model_ids.add(eq_spec.id)
                            strong_bands = ", ".join(
                                f"{k}={v:+.1f}dB"
                                for k, v in band_adjs.items()
                                if abs(v) >= 1.5
                            )
                            blocks.append(
                                BlockPreset(
                                    slot=eq_spec.slot,
                                    model_id=eq_spec.id,
                                    display_name=eq_spec.display_name,
                                    based_on=eq_spec.based_on,
                                    selection_reason=f"Added {eq_spec.display_name} post-cab for surgical EQ shaping ({strong_bands}).",
                                    knobs=eq_knobs,
                                )
                            )

        # 9. Order signal chain according to device.signal_chain_slots, placing EQ_GRAPHIC & DOUBLER post-CAB_IR
        slot_order = {slot: idx for idx, slot in enumerate(device.signal_chain_slots)}
        post_cab_rank = float(slot_order.get("CAB_IR", 3)) + 0.5
        post_cab_models = {"studio_eq", "guitar_eq", "bass_eq", "doubler"}

        def _block_sort_key(pair: tuple[int, BlockPreset]) -> tuple[float, int]:
            orig_idx, blk = pair
            if blk.model_id in post_cab_models:
                return (post_cab_rank, orig_idx)
            return (float(slot_order.get(blk.slot, 99)), orig_idx)

        ordered_chain = [
            b for _, b in sorted(enumerate(blocks), key=_block_sort_key)
        ]

        quirk_notes = [f"{q.code}: {q.adjustment_hint}" for q in device.quirks]

        return TranslatedPreset(
            song_title=blueprint.song_title,
            artist=blueprint.artist,
            section=blueprint.section,
            device_id=device.device_id,
            device_name=device.display_name,
            signal_chain=ordered_chain,
            quirk_notes=quirk_notes,
            conflicts=list(blueprint.conflicts),
            confidence=blueprint.confidence,
            evidence=list(blueprint.evidence),
        )
