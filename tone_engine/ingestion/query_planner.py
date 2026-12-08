from __future__ import annotations


def _clean(value: str) -> str:
    return " ".join(value.split())


def build_song_queries(
    song: str,
    artist: str = "",
    target_gear: str = "",
) -> list[str]:
    clean_song = _clean(song)
    if not clean_song:
        raise ValueError("Song name must not be empty.")

    clean_artist = _clean(artist)
    clean_gear = _clean(target_gear)

    prefix = f"{clean_artist} {clean_song}".strip()
    candidates = [
        f"{prefix} guitar rig rundown original amp gear",
        f"{prefix} guitar tone amp settings",
    ]
    if clean_gear:
        candidates.append(f"{prefix} {clean_gear} preset settings")

    return list(dict.fromkeys(_clean(q) for q in candidates))


def build_youtube_queries(
    song: str,
    artist: str = "",
    target_gear: str = "",
) -> list[str]:
    clean_song = _clean(song)
    if not clean_song:
        raise ValueError("Song name must not be empty.")

    clean_artist = _clean(artist)
    clean_gear = _clean(target_gear)

    prefix = f"{clean_artist} {clean_song}".strip()
    candidates = [
        f"{prefix} guitar tone",
        f"{prefix} rig rundown",
    ]
    if clean_gear:
        candidates.append(f"{prefix} {clean_gear} preset tone")

    return list(dict.fromkeys(_clean(q) for q in candidates))
