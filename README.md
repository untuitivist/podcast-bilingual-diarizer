# Podcast Bilingual Diarizer (Agent Skill)

An open-source **AI Agent Skill & local GPU pipeline** for turning technical podcasts and academic interview video series (e.g. YouTube paper-reading channels like `@RoboPapers`) into:

- **Role-colored auto-loading bilingual subtitles** (`<video>.bilingual.ass`, `en.srt`, `zh-CN.srt`, `bilingual.srt`)
- **Sentence-level speaker-attributed bilingual transcripts** (`transcript.bilingual.md` & Excel-ready UTF-8-SIG `transcript.bilingual.csv`)
- **Persistent cross-episode Host Voiceprint Bank** (`_channel/host_voiceprints.npz`) & **Global Speaker Registry** (`_channel/speakers_registry.json`) with 1-second global name sync

---

## Why This Pipeline?

Standard YouTube auto-captions + lightweight MFCC clustering suffer from three major failure modes on academic interviews:
1. **Broken technical terms & author names** (e.g., `MolmoAct 2` → `Momo act 2`, `Zhenan Bao` → `Shan Bao`, `CoRL` → `coral`, `flow matching` → `full matching`).
2. **Mid-sentence speaker mixing** (YouTube `>>` markers miss rapid 1–2s host interjections and cut mid-phrase).
3. **Host/Guest identity confusion across episodes** (hosts rotate across episodes; MFCC cannot reliably distinguish recurring hosts or map faces to voices).

**Podcast Bilingual Diarizer** solves all three via a 4-modal architecture:

```mermaid
flowchart LR
    A[Source MP4 + Description] --> B[arXiv / Substack Metadata & Glossary]
    A --> C[faster-whisper large-v3-turbo\nWord-Level Timestamps]
    A --> D[WeSpeaker ResNet293-LM ONNX GPU\nCalibrated Auto-K + Viterbi]
    A --> E[Visual Contact Sheet +\nWebcam Tile Motion Z-Scores]
    B --> F[4-Modal LLM Speaker & Paper Resolver\n+ Host Voiceprint Bank]
    C --> D --> F
    E --> F
    F --> G[Parallel LLM Glossary-Grounded Translation]
    G --> H[.bilingual.ass + .srt +\ntranscript.bilingual.md / .csv]
```

## Key Features

- **Calibrated Auto-$K$ Neural Diarization**: Uses `WeSpeaker ResNet293-LM` (0.447% VoxCeleb EER) with exact Kaldi 80-dim log-Mel Fbank (`25ms` Povey window, `10ms` shift, CMN), average-linkage cosine clustering (`distance_threshold=0.60`), Trimmed Cosine vMF refinement, and punctuation-/pause-aware word-level Viterbi decoding. Automatically adapts across 2-person interviews and 6–7 person panels.
- **Cross-Episode Host Voiceprint Bank**: Verified recurring hosts match across episodes with `0.94–0.96` cosine similarity vs `0.05–0.35` between different speakers.
- **Audio-Visual Active-Speaker Correlation**: Computes motion z-scores across right-column webcam tiles to verify `Audio Cluster <-> Visual Face Tile`.
- **Instant Global Name Sync**: Edit any `display_name` in `_channel/speakers_registry.json` and run `sync-names` to re-render all subtitles and transcripts across the entire archive in seconds.
- **Balanced Multi-Line ASS Rendering**: Role-colored speaker badges (`[Host · Name]` cyan, `[Guest · Name]` emerald) on a single unified `BorderStyle=4` translucent backdrop with balanced line wrapping (no 1-word orphans).
- **Optional `link-downloader` Integration**: Supports [MoyerZhang-Claude/link-downloader](https://github.com/MoyerZhang-Claude/link-downloader) (`yt-dlp` + `yt-dlp-ejs` + `curl_cffi` + isolated browser DPAPI cookie store) for authenticated 1080p/4K downloads without touching your main browser.

## Quickstart

### Requirements
- Python 3.12+, [uv](https://docs.astral.sh/uv/), `ffmpeg` / `ffprobe` on `PATH`
- NVIDIA GPU with CUDA 12.x + cuDNN 9 (tested on RTX 4070 Ti 12 GB: ~2.5 min per 1-hour episode for full Whisper + WeSpeaker + visual grounding)

### Install

```bash
git clone https://github.com/untuitivist/podcast-bilingual-diarizer.git
cd podcast-bilingual-diarizer
uv sync
# Windows CUDA 12 users: ensure CUDA-12 onnxruntime-gpu build is active
uv pip install --reinstall --no-deps "onnxruntime-gpu==1.22.0"
```

### Run on One Episode

```bash
# 1. Enrich paper & author metadata (arXiv + description)
uv run python scripts/cli.py --root-dir /path/to/Series enrich-metadata /path/to/Series/Ep088

# 2. GPU Word-Level ASR + WeSpeaker ResNet293-LM Diarization + Visual Sheets
uv run python scripts/cli.py --root-dir /path/to/Series prepare /path/to/Series/Ep088

# 3. Bind resolved speakers (and enroll hosts into _channel/host_voiceprints.npz)
uv run python scripts/cli.py --root-dir /path/to/Series bind /path/to/Series/Ep088 \
  --bindings-json /path/to/Series/Ep088/subtitles/work/bindings_input.json

# 4. Translate subtitles/work/translation-input/batch-*.json -> translation-output/batch-*.json via your AI Agent

# 5. Render auto-loading .bilingual.ass, .srt, and transcript.bilingual.{md,csv}
uv run python scripts/cli.py --root-dir /path/to/Series render /path/to/Series/Ep088

# 6. Anytime you rename a speaker in _channel/speakers_registry.json:
uv run python scripts/cli.py --root-dir /path/to/Series sync-names
```

## Installing as an AI Agent Skill

Copy or symlink this repository folder into your agent's skills directory (e.g. `~/.gemini/config/skills/podcast-bilingual-diarizer` or `~/.codex/skills/podcast-bilingual-diarizer`).

## License

MIT License. See [LICENSE](LICENSE).
