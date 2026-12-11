from __future__ import annotations

import argparse
import sys

from tone_engine.blueprint import format_blueprint
from tone_engine.dsp import format_explanation
from tone_engine.gear import GearRegistry
from tone_engine.pipeline import run_tone_adapt
from tone_engine.schemas import OutputMonitoring, UserRigProfile
from tone_engine.translator import format_preset


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tone_engine.cli",
        description="AmpCraft-Tone — End-to-End Tone Adaptation CLI",
    )
    parser.add_argument("--song", default="", help="Target song title")
    parser.add_argument("--artist", default="", help="Artist or band name")
    parser.add_argument("--section", default="main", help="Song section (e.g. main, chorus, solo)")
    parser.add_argument("--audio", default=None, help="Optional path to .wav/.mp3 guitar stem")
    parser.add_argument("--start", type=float, default=None, help="Optional slice start (seconds)")
    parser.add_argument("--end", type=float, default=None, help="Optional slice end (seconds)")
    parser.add_argument(
        "--auto-window",
        type=float,
        default=None,
        help="Automatically pick loudest window of N seconds (e.g. 10.0)",
    )
    parser.add_argument("--device", default="tonelib_gfx", help="Target gear device_id")
    parser.add_argument(
        "--pickup",
        default="unknown",
        choices=["unknown", "humbucker", "single_coil", "p90"],
        help="Your guitar pickup type",
    )
    parser.add_argument("--guitar", default="", help="Optional guitar name (e.g. 'HH Electric')")
    parser.add_argument(
        "--output",
        default="unknown",
        choices=[m.value for m in OutputMonitoring],
        help="Output monitoring setup",
    )
    parser.add_argument(
        "--allow-pickup-sim",
        action="store_true",
        help="Allow inserting Pickup Mode simulator when pickup differs from target",
    )
    parser.add_argument("--no-rag", action="store_true", help="Skip Stage 1 RAG retrieval")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Use deterministic rule-based blueprint extractor instead of LLM",
    )
    parser.add_argument(
        "--show-dsp",
        action="store_true",
        help="Print DSP Tone Card above the preset",
    )
    parser.add_argument(
        "--show-blueprint",
        action="store_true",
        help="Print SongToneBlueprint above the preset",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full ToneAdaptResult as pretty JSON",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available gear devices and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list_devices:
        registry = GearRegistry()
        for dev in registry.list_devices():
            summary = registry.summarize_device(dev.device_id)
            print(
                f"{dev.device_id}: {dev.display_name} ({dev.category}) — "
                f"{summary['amp_count']} amps, {summary['cab_count']} cabs, "
                f"{summary['effect_count']} effects"
            )
        return 0

    if not args.song.strip():
        parser.error("--song is required unless --list-devices is specified.")

    user_rig = UserRigProfile(
        guitar_name=args.guitar.strip(),
        pickup_type=args.pickup,
        output_monitoring=OutputMonitoring(args.output),
        allow_pickup_sim=args.allow_pickup_sim,
    )

    result = run_tone_adapt(
        song_title=args.song.strip(),
        artist=args.artist.strip(),
        section=args.section.strip(),
        audio_path=args.audio,
        start_sec=args.start,
        end_sec=args.end,
        auto_window_sec=args.auto_window,
        device_id=args.device,
        user_pickup=args.pickup,
        user_rig=user_rig,
        use_rag=not args.no_rag,
        use_llm=not args.no_llm,
    )

    if args.json:
        print(result.model_dump_json(indent=2))
        return 0

    if args.show_dsp and result.dsp_explanation is not None:
        print(format_explanation(result.dsp_explanation, title=f"DSP Analysis: {args.song}"))
        print()

    if args.show_blueprint:
        print(format_blueprint(result.blueprint))
        print()

    print(format_preset(result.preset))
    return 0


if __name__ == "__main__":
    sys.exit(main())
