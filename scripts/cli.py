"""CLI entry point for podcast-bilingual-diarizer (zero hardcoded paths)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from robopapers.metadata_enricher import enrich_episode_metadata
from robopapers.pipeline import (
    bind_episode_speakers,
    render_episode_deliverables,
    transcribe_and_diarize,
)


def _ensure_registry(registry_path: Path) -> None:
    if registry_path.is_file():
        return
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "description": "Global canonical speaker registry. Edit display_name and run `sync-names`.",
                "speakers": {},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Podcast Bilingual Diarizer CLI")
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path(os.environ.get("PODCAST_SERIES_ROOT", ".")),
        help="Series root containing _channel/ and episode folders (or set PODCAST_SERIES_ROOT)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_meta = sub.add_parser("enrich-metadata", help="Fetch arXiv/Substack paper & author metadata")
    p_meta.add_argument("ep_dir", type=Path)
    p_meta.add_argument("--force", action="store_true")

    p_prep = sub.add_parser("prepare", help="Run Whisper word-level ASR + WeSpeaker diarization + visual sheets")
    p_prep.add_argument("ep_dir", type=Path)
    p_prep.add_argument("--num-speakers", type=int, default=None)
    p_prep.add_argument("--force-asr", action="store_true")

    p_bind = sub.add_parser("bind", help="Bind speaker clusters from JSON file or inline JSON")
    p_bind.add_argument("ep_dir", type=Path)
    p_bind.add_argument("--bindings-json", required=True, help="JSON string or path to JSON array")
    p_bind.add_argument("--no-enroll", action="store_true")

    p_render = sub.add_parser("render", help="Render .bilingual.ass, .srt, and transcript.bilingual.{md,csv}")
    p_render.add_argument("ep_dir", type=Path)

    sub.add_parser("sync-names", help="Re-render all completed episodes after speaker name edits")

    args = parser.parse_args()
    root_dir = args.root_dir.expanduser().resolve()
    registry_path = root_dir / "_channel" / "speakers_registry.json"
    voiceprint_bank_path = root_dir / "_channel" / "host_voiceprints.npz"
    _ensure_registry(registry_path)

    if args.cmd == "enrich-metadata":
        res = enrich_episode_metadata(args.ep_dir, force=args.force)
        print(json.dumps(res, ensure_ascii=False, indent=2))

    elif args.cmd == "prepare":
        res = transcribe_and_diarize(
            args.ep_dir,
            registry_path=registry_path,
            voiceprint_bank_path=voiceprint_bank_path,
            num_speakers=args.num_speakers,
            force_asr=args.force_asr,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))

    elif args.cmd == "bind":
        cand = Path(args.bindings_json)
        bindings = (
            json.loads(cand.read_text(encoding="utf-8"))
            if cand.is_file()
            else json.loads(args.bindings_json)
        )
        res = bind_episode_speakers(
            args.ep_dir,
            registry_path=registry_path,
            voiceprint_bank_path=voiceprint_bank_path,
            cluster_bindings=bindings,
            enroll_voiceprints=not args.no_enroll,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))

    elif args.cmd == "render":
        res = render_episode_deliverables(args.ep_dir, registry_path=registry_path)
        print(json.dumps(res, ensure_ascii=False, indent=2))

    elif args.cmd == "sync-names":
        updated = []
        for ep_dir in sorted(root_dir.iterdir()):
            if not ep_dir.is_dir() or ep_dir.name.startswith("_"):
                continue
            if (ep_dir / "subtitles" / "speakers.json").is_file() and (
                ep_dir / "subtitles" / "work" / "translation-output"
            ).is_dir():
                try:
                    render_episode_deliverables(ep_dir, registry_path=registry_path)
                    updated.append(ep_dir.name)
                except Exception as exc:
                    print(f"[SKIP] {ep_dir.name}: {exc}")
        print(json.dumps({"synced_episodes": updated, "count": len(updated)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
