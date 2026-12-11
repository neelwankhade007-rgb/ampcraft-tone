from __future__ import annotations

from tone_engine.schemas.preset import TranslatedPreset


def format_preset(preset: TranslatedPreset) -> str:
    """Render a TranslatedPreset into a clean, scannable terminal preset sheet."""
    title = f"=== {preset.device_name} Preset: {preset.song_title}"
    if preset.artist:
        title += f" — {preset.artist}"
    title += f" [{preset.section}] ==="

    lines = [
        title,
        f"Confidence : {round(preset.confidence * 100)}%",
        "",
        "Signal Chain:",
    ]

    for idx, block in enumerate(preset.signal_chain, start=1):
        sub_tag = " [SUB]" if block.is_substitution else ""
        bypass_tag = " [BYPASSED]" if not block.enabled else ""
        based = f" ({block.based_on})" if block.based_on else ""
        mod = f" <{block.module}>" if block.module else ""
        lines.append(
            f"  {idx}. [{block.slot}]{mod} {block.display_name}{based}{sub_tag}{bypass_tag}"
        )
        lines.append(f"     Why: {block.selection_reason}")
        for knob in block.knobs:
            if "=" in knob.unit:
                lines.append(
                    f"       - {knob.name}: {knob.value} ({knob.unit}) "
                    f"[{knob.source}] — {knob.reason}"
                )
            else:
                unit = f" {knob.unit}" if knob.unit else ""
                lines.append(
                    f"       - {knob.name}: {knob.value}{unit} / {knob.max_val}{unit} "
                    f"[{knob.source}] — {knob.reason}"
                )

    if preset.rig_notes:
        lines.append("")
        lines.append("Guitar & Monitoring Notes:")
        for note in preset.rig_notes:
            lines.append(f"  * {note}")

    if preset.quirk_notes:
        lines.append("")
        lines.append("Quirks & Tips:")
        for note in preset.quirk_notes:
            lines.append(f"  * {note}")

    if preset.conflicts:
        lines.append("")
        lines.append("RAG vs DSP Conflicts:")
        for c in preset.conflicts:
            lines.append(f"  [!] {c}")

    if preset.evidence:
        lines.append("")
        lines.append("Evidence:")
        for ev in preset.evidence:
            lines.append(f"  - [{ev.source_type}] ({ev.source_ref}) {ev.claim}")

    return "\n".join(lines)
