from __future__ import annotations

from tone_engine.blueprint.fusion import NEUTRAL_GUITAR_CAB_DB
from tone_engine.gear import GearRegistry
from tone_engine.schemas.audio import GainStage
from tone_engine.schemas.blueprint import SongToneBlueprint
from tone_engine.schemas.gear import (
    AmpFamily,
    AmpModelSpec,
    CabIRSpec,
    CabType,
    DeviceProfile,
    FxModelSpec,
    FxType,
    OutputMonitoring,
    UserRigProfile,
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

_AMP_DEFAULT_CAB: dict[AmpFamily, CabType] = {
    AmpFamily.MESA_RECTIFIER: CabType.CAB_4X12_V30,
    AmpFamily.SOLDANO_SLO: CabType.CAB_4X12_V30,
    AmpFamily.BOGNER: CabType.CAB_4X12_V30,
    AmpFamily.DIEZEL: CabType.CAB_4X12_V30,
    AmpFamily.ORANGE: CabType.CAB_4X12_V30,
    AmpFamily.RANDALL: CabType.CAB_4X12_V30,
    AmpFamily.PEAVEY_5150: CabType.CAB_4X12_V30,
    AmpFamily.MARSHALL_PLEXI: CabType.CAB_4X12_GREENBACK,
    AmpFamily.MARSHALL_JCM: CabType.CAB_4X12_GREENBACK,
    AmpFamily.FRIEDMAN_BE: CabType.CAB_4X12_GREENBACK,
    AmpFamily.FENDER_BLACKFACE: CabType.CAB_1X12_OPEN,
    AmpFamily.DUMBLE: CabType.CAB_1X12_OPEN,
    AmpFamily.FENDER_TWEED: CabType.CAB_4X10_TWEED,
    AmpFamily.VOX_AC: CabType.CAB_2X12_OPEN,
    AmpFamily.ROLAND_JC: CabType.CAB_2X12_OPEN,
    AmpFamily.BASS_SVT: CabType.BASS_CAB,
}

_SINGLE_INSTANCE_FX_TYPES = frozenset(
    {
        FxType.NOISE_GATE,
        FxType.DOUBLER,
        FxType.EQ_GRAPHIC,
        FxType.PICKUP_SIM,
    }
)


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


def _normalize_pickup(pickup: str) -> str:
    lower = pickup.strip().lower()
    if not lower or lower == "unknown":
        return "unknown"
    if any(k in lower for k in ("humbucker", "hh", "emg", "active")):
        return "humbucker"
    if any(k in lower for k in ("single", "sss", "strat", "tele")):
        return "single_coil"
    if "p90" in lower or "p-90" in lower:
        return "p90"
    return lower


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
        selected_amp: AmpModelSpec,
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

        # Amp-family default cab inference when cab_types is empty or unavailable
        default_cab_type = _AMP_DEFAULT_CAB.get(selected_amp.family)
        if default_cab_type is not None:
            amp_cab_matches = [
                c
                for c in self.registry.find_cabs(device.device_id, cab_type=default_cab_type)
                if not c.is_user_slot
            ]
            if amp_cab_matches:
                bright_matches = [
                    c for c in amp_cab_matches if _brightness_matches(c.brightness, target_bright)
                ]
                chosen = bright_matches[0] if bright_matches else amp_cab_matches[0]
                is_sub = bool(blueprint.cab_types)
                return (
                    chosen,
                    is_sub,
                    f"Inferred default cab '{chosen.display_name}' ({default_cab_type.value}) for amp family '{selected_amp.family.value}'.",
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
            if fx_type == FxType.NOISE_GATE:
                preferred = next((fx for fx in exact if fx.id == "noise_reducer"), exact[0])
                return preferred, False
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
    def _build_noise_reducer_knobs(
        fx_spec: FxModelSpec,
        blueprint: SongToneBlueprint,
        source: str,
    ) -> list[KnobSetting]:
        is_high_gain = (
            blueprint.gain_stage == GainStage.HIGH_GAIN or blueprint.gain_score >= 0.72
        )
        knobs: list[KnobSetting] = []
        for spec in fx_spec.knobs:
            k_lower = spec.name.lower()
            if k_lower == "mode":
                val = 1.0 if is_high_gain else 0.0
                reason = "Hard mode (1.0) for tight high-gain gating" if is_high_gain else "Soft mode (0.0) for natural crunch sustain"
            elif k_lower == "attack":
                val = 6.0 if is_high_gain else 4.0
                reason = "Fast attack for tight palm-mute gating" if is_high_gain else "Gentle attack for dynamics"
            else:
                span = spec.max_val - spec.min_val
                val = _clamp_round(spec.min_val + 0.50 * span, spec.min_val, spec.max_val)
                reason = "Moderate noise suppression"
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
        user_rig: UserRigProfile | None = None,
    ) -> TranslatedPreset:
        rig = user_rig if user_rig is not None else UserRigProfile(pickup_type=user_pickup)
        device = self.registry.get_device(device_id)
        blocks: list[BlockPreset] = []
        added_model_ids: set[str] = set()
        added_fx_types: set[FxType] = set()
        rig_notes: list[str] = []

        if rig.guitar_name:
            rig_notes.append(f"User guitar: {rig.guitar_name} ({rig.pickup_type}).")

        if blueprint.pickup_hint != "unknown":
            rig_notes.append(
                f"Target pickup: {blueprint.pickup_hint} (switch to matching pickup position if available)."
            )

        # 1. Amp block
        amp, amp_sub, amp_reason = self._select_amp(blueprint, device)
        amp_block = BlockPreset(
            slot="AMP",
            model_id=amp.id,
            display_name=amp.display_name,
            based_on=amp.based_on,
            is_substitution=amp_sub,
            selection_reason=amp_reason,
            knobs=self._build_amp_knobs(amp, blueprint),
        )
        blocks.append(amp_block)

        # 2. Cab / IR block
        cab, cab_sub, cab_reason = self._select_cab(blueprint, device, amp)
        cab_block = BlockPreset(
            slot="CAB_IR",
            module=cab.module,
            model_id=cab.id,
            display_name=cab.display_name,
            based_on=cab.brightness,
            is_substitution=cab_sub,
            selection_reason=cab_reason,
            knobs=[],
        )
        blocks.append(cab_block)

        # 3. Single Noise Reducer for high gain (never duplicate Noise Gate + Noise Reducer)
        if blueprint.gain_stage == GainStage.HIGH_GAIN or blueprint.gain_score >= 0.72:
            nr_spec, _ = self._find_fx_with_fallback(device, FxType.NOISE_GATE)
            if nr_spec is not None:
                added_model_ids.add(nr_spec.id)
                added_fx_types.add(FxType.NOISE_GATE)
                blocks.append(
                    BlockPreset(
                        slot=nr_spec.slot,
                        model_id=nr_spec.id,
                        display_name=nr_spec.display_name,
                        based_on=nr_spec.based_on,
                        selection_reason=f"Added {nr_spec.display_name} for {blueprint.gain_stage.value} (gain_score={blueprint.gain_score:.2f}).",
                        knobs=self._build_noise_reducer_knobs(nr_spec, blueprint, "dsp"),
                    )
                )

        # 4. Pickup Mode ONLY when allow_pickup_sim=True AND normalized pickup families differ
        norm_user = _normalize_pickup(rig.pickup_type)
        norm_target = _normalize_pickup(blueprint.pickup_hint)
        if (
            rig.allow_pickup_sim
            and norm_user != "unknown"
            and norm_target != "unknown"
            and norm_user != norm_target
        ):
            pickup_sims = self.registry.find_effects(device_id, fx_type=FxType.PICKUP_SIM)
            if pickup_sims:
                psim = pickup_sims[0]
                added_model_ids.add(psim.id)
                added_fx_types.add(FxType.PICKUP_SIM)
                blocks.append(
                    BlockPreset(
                        slot=psim.slot,
                        model_id=psim.id,
                        display_name=psim.display_name,
                        based_on=psim.based_on,
                        selection_reason=(
                            f"Added {psim.display_name} (allow_pickup_sim=True) to bridge user's '{norm_user}' "
                            f"guitar toward target '{norm_target}' voicing."
                        ),
                        knobs=self._scale_fx_knobs(psim, "moderate", "quirk", "Pickup voicing compensation"),
                    )
                )

        # 5. Map Blueprint FxIntents
        for fx_intent in blueprint.effects:
            if fx_intent.fx_type in _SINGLE_INSTANCE_FX_TYPES and fx_intent.fx_type in added_fx_types:
                continue
            fx_spec, is_sub = self._find_fx_with_fallback(
                device, fx_intent.fx_type, notes=fx_intent.notes
            )
            if fx_spec is None or fx_spec.id in added_model_ids:
                continue
            added_model_ids.add(fx_spec.id)
            if fx_intent.fx_type in _SINGLE_INSTANCE_FX_TYPES:
                added_fx_types.add(fx_intent.fx_type)

            reason = (
                f"Substituted '{fx_spec.display_name}' for '{fx_intent.fx_type.value}' ({fx_intent.role})"
                if is_sub
                else f"Mapped '{fx_intent.fx_type.value}' ({fx_intent.role}, {fx_intent.intensity})"
            )
            if fx_intent.notes:
                reason += f" — {fx_intent.notes}"

            if fx_intent.fx_type == FxType.NOISE_GATE:
                fx_knobs = self._build_noise_reducer_knobs(fx_spec, blueprint, fx_intent.source)
            elif (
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
        if (
            FxType.DOUBLER not in added_fx_types
            and blueprint.stereo_width in ("wide_stereo", "very_wide_or_double_tracked")
        ):
            has_stereo_fx = any(
                b.model_id in ("doubler", "chorus_st", "bi_chorus", "multi_tap_chorus")
                for b in blocks
            )
            if not has_stereo_fx:
                doublers = self.registry.find_effects(device_id, fx_type=FxType.DOUBLER)
                if doublers and doublers[0].id not in added_model_ids:
                    dbl = doublers[0]
                    added_model_ids.add(dbl.id)
                    added_fx_types.add(FxType.DOUBLER)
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
        eq_block: BlockPreset | None = None
        if FxType.EQ_GRAPHIC not in added_fx_types and eq.target_eq_bands_db is not None:
            eq_db = eq.target_eq_bands_db
            band_adjs = {
                band: round(
                    max(-4.0, min(4.0, 0.45 * (eq_db.get(band, neutral) - neutral))),
                    1,
                )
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
                                k_reason = f"Residual {mapped_band} trim vs neutral cab ({adj:+.1f} dB)"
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
                            added_fx_types.add(FxType.EQ_GRAPHIC)
                            strong_bands = ", ".join(
                                f"{k}={v:+.1f}dB"
                                for k, v in band_adjs.items()
                                if abs(v) >= 1.5
                            )
                            eq_block = BlockPreset(
                                slot=eq_spec.slot,
                                model_id=eq_spec.id,
                                display_name=eq_spec.display_name,
                                based_on=eq_spec.based_on,
                                selection_reason=f"Added {eq_spec.display_name} post-cab for surgical EQ shaping ({strong_bands}).",
                                knobs=eq_knobs,
                            )
                            blocks.append(eq_block)

        # 9. Output Monitoring Adaptation
        mon = rig.output_monitoring
        if mon == OutputMonitoring.GUITAR_AMP:
            cab_block.enabled = False
            cab_block.selection_reason = "Bypassed cab sim: monitoring through a real guitar amp/speaker."
            rig_notes.append(
                "Output monitoring (guitar_amp): CAB_IR block disabled so you don't double-cab through a physical guitar speaker."
            )
        elif mon == OutputMonitoring.IEM_HEADPHONES:
            for k in amp_block.knobs:
                if k.name.lower() == "presence":
                    k.value = _clamp_round(k.value - 1.0, k.min_val, k.max_val)
                    k.reason += " (tamed -1.0 for IEM high-end sensitivity)"
                    k.source = "quirk"
            if eq_block is not None:
                for k in eq_block.knobs:
                    if k.name.lower() == "8khz" and k.value > -1.5:
                        k.value = -1.5
                        k.reason = "Gently tamed at -1.5 dB for IEM treble comfort"
                        k.source = "quirk"
            rig_notes.append(
                "Output monitoring (iem_headphones): Gently tamed Presence/8kHz for IEM sensitivity; stereo imaging will feel pronounced."
            )
        elif mon == OutputMonitoring.DESKTOP_SPEAKERS:
            for k in amp_block.knobs:
                if k.name.lower() == "bass" and k.value > 6.5:
                    k.value = 6.5
                    k.reason += " (capped at 6.5 for small desktop speakers)"
                    k.source = "quirk"
            if eq_block is not None:
                for k in eq_block.knobs:
                    if k.name.lower() in ("125hz", "250hz") and k.value > 1.5:
                        k.value = 1.5
                        k.reason = "Capped at +1.5 dB for desktop speaker low-end limits"
                        k.source = "quirk"
            rig_notes.append(
                "Output monitoring (desktop_speakers): Capped Bass at 6.5 and 125Hz/250Hz boosts at +1.5 dB to avoid small-speaker flub."
            )
        elif mon == OutputMonitoring.STUDIO_MONITORS:
            rig_notes.append(
                "Output monitoring (studio_monitors): Flat reference settings used without output compensation."
            )

        # 10. Order signal chain according to device.signal_chain_slots, placing EQ_GRAPHIC & DOUBLER post-CAB_IR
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
            rig_notes=rig_notes,
            quirk_notes=quirk_notes,
            conflicts=list(blueprint.conflicts),
            confidence=blueprint.confidence,
            evidence=list(blueprint.evidence),
        )
