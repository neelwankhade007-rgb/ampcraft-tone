from __future__ import annotations

import json
from pathlib import Path

from tone_engine.schemas.gear import (
    AmpFamily,
    AmpModelSpec,
    CabIRSpec,
    CabType,
    DeviceProfile,
    FxModelSpec,
    FxType,
)

_DEFAULT_PROFILES_DIR = Path(__file__).resolve().parent / "profiles"


class GearRegistry:
    """Auto-loads and indexes JSON device profiles from a directory."""

    def __init__(self, profiles_dir: Path | str | None = None):
        self.profiles_dir = (
            Path(profiles_dir) if profiles_dir is not None else _DEFAULT_PROFILES_DIR
        )
        self._devices: dict[str, DeviceProfile] = {}
        self._load_profiles()

    def _load_profiles(self) -> None:
        if not self.profiles_dir.exists():
            return
        for json_path in sorted(self.profiles_dir.glob("*.json")):
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            profile = DeviceProfile.model_validate(raw)
            self._devices[profile.device_id] = profile

    def list_devices(self) -> list[DeviceProfile]:
        return [self._devices[k] for k in sorted(self._devices)]

    def get_device(self, device_id: str) -> DeviceProfile:
        if device_id not in self._devices:
            raise KeyError(f"Unknown device_id: '{device_id}'")
        return self._devices[device_id]

    def find_amps(
        self,
        device_id: str,
        family: AmpFamily | str | None = None,
    ) -> list[AmpModelSpec]:
        device = self.get_device(device_id)
        if family is None:
            return list(device.amps)
        target_family = AmpFamily(family) if isinstance(family, str) else family
        return [amp for amp in device.amps if amp.family == target_family]

    def find_cabs(
        self,
        device_id: str,
        cab_type: CabType | str | None = None,
    ) -> list[CabIRSpec]:
        device = self.get_device(device_id)
        if cab_type is None:
            return list(device.cabs)
        target_cab = CabType(cab_type) if isinstance(cab_type, str) else cab_type
        return [cab for cab in device.cabs if cab.cab_type == target_cab]

    def find_effects(
        self,
        device_id: str,
        fx_type: FxType | str | None = None,
        slot: str | None = None,
    ) -> list[FxModelSpec]:
        device = self.get_device(device_id)
        results = list(device.effects)
        if fx_type is not None:
            target_fx = FxType(fx_type) if isinstance(fx_type, str) else fx_type
            results = [fx for fx in results if fx.fx_type == target_fx]
        if slot is not None:
            results = [fx for fx in results if fx.slot == slot]
        return results

    def summarize_device(self, device_id: str) -> dict:
        device = self.get_device(device_id)
        slots_summary: dict[str, int] = {}
        for fx in device.effects:
            slots_summary[fx.slot] = slots_summary.get(fx.slot, 0) + 1
        return {
            "device_id": device.device_id,
            "display_name": device.display_name,
            "category": device.category,
            "chain_mode": device.chain_mode,
            "supports_custom_ir": device.supports_custom_ir,
            "amp_count": len(device.amps),
            "cab_count": len(device.cabs),
            "effect_count": len(device.effects),
            "effects_by_slot": slots_summary,
            "quirk_count": len(device.quirks),
        }
