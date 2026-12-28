---
name: podcast-bilingual-diarizer
description: End-to-end SOTA audio-visual speaker diarization, word-level ASR, multi-modal host/guest naming (video tiles + voiceprint bank + arXiv/web author search), and glossary-grounded bilingual subtitle & sentence-level transcript generation for technical podcasts and academic interviews. Outputs auto-loading role-colored .bilingual.ass, .srt, and sentence-aligned Markdown/CSV transcripts with one-command global speaker-name sync.
---

# Podcast Bilingual Diarizer

Process technical podcasts, research interviews, and multi-speaker video series (such as YouTube paper-reading channels) into **sentence-level speaker-attributed bilingual subtitles and transcripts** with a **persistent cross-episode Host Voiceprint Bank** and **global Speaker Registry**.

## Core Capabilities

1. **Word-Level ASR with Paper/Domain Glossary Grounding**: Runs local GPU `faster-whisper` (`large-v3-turbo` FP16) seeded with compact per-episode `initial_prompt` extracted from episode descriptions, Substack/project pages, and the arXiv API.
2. **SOTA Neural Speaker Diarization (Auto-$K$)**: Extracts Kaldi 80-dim log-Mel Fbank features (`25ms` Povey window, `10ms` shift, CMN) and `WeSpeaker ResNet293-LM` (256-dim L2-normalized ONNX GPU embeddings, 0.447% VoxCeleb EER), discovers true speaker count $K$ automatically via calibrated average-linkage cosine clustering (`distance_threshold=0.60`), refines centroids with Trimmed Cosine vMF EM, and runs punctuation-/pause-aware Viterbi decoding at the word level so **every sentence belongs to one exact speaker**.
3. **4-Modal Host & Guest Identity Resolution**:
   - **Audio Biometrics**: Matches clusters against `_channel/host_voiceprints.npz` (cross-episode cosine similarity `> 0.90` for recurring hosts).
   - **Visual Grounding**: Generates `subtitles/visual-speakers.jpg` (opening slide + zoomed webcam columns) and computes right-column webcam tile motion z-scores correlated with each audio cluster.
   - **Dialogue Anchors**: Surfaces self-introductions (`"My name is..."`) and conversational turn handoffs (`prev_speaker -> cluster`).
   - **Web / arXiv Author Lookup**: Resolves exact canonical full names and affiliations of invited paper authors.
4. **One-Command Global Name Sync**: Every episode binds clusters to canonical `speaker_id`s in `_channel/speakers_registry.json`. Editing any `display_name` and running `sync-names` refreshes every `.ass`, `.srt`, `.md`, and `.csv` across the entire archive in seconds without re-running ASR or translation.
5. **Non-Destructive Sidecar Delivery**: Writes `<video_stem>.bilingual.ass` right next to the source `.mp4` (auto-loaded by PotPlayer / MPV / VLC with role-colored `[Host · Name]` / `[Guest · Name]` badges and balanced multi-line wrapping), avoiding redundant 70+ GB re-encoded video copies.
6. **Optional Authenticated HD Acquisition**: Integrates cleanly with [MoyerZhang-Claude/link-downloader](https://github.com/MoyerZhang-Claude/link-downloader) (`yt-dlp` + `yt-dlp-ejs` + `curl_cffi` + isolated browser DPAPI cookie store) to fetch missing or HD-upgraded episodes without locking the user's daily browser.

## Standard Episode Layout

See [references/file-structure.md](references/file-structure.md) for the complete channel and episode directory contract.

## Workflow (Single Episode or Full Series)

### 1. Environment Setup (`uv`)

```bash
uv sync
# On Windows with CUDA 12.x, ensure onnxruntime-gpu (CUDA 12 build) is active:
uv pip install --reinstall --no-deps "onnxruntime-gpu==1.22.0"
```

### 2. Enrich Paper & Author Metadata

```bash
uv run python scripts/cli.py --root-dir "<series-root>" enrich-metadata "<ep-dir>"
```

### 3. Run GPU Word-Level ASR + WeSpeaker Diarization + Visual Sheets

```bash
uv run python scripts/cli.py --root-dir "<series-root>" prepare "<ep-dir>"
```

- Pass `--num-speakers K` only if you want to override automatic speaker count discovery.
- Outputs `subtitles/contact-sheet.jpg`, `subtitles/visual-speakers.jpg`, and `subtitles/work/clusters_summary.json`.

### 4. Resolve & Bind Speakers (4-Modal)

Inspect `subtitles/work/clusters_summary.json` and `subtitles/visual-speakers.jpg` (plus web search for any guest lacking a full name in `metadata.json`), following [references/speaker-protocol.md](references/speaker-protocol.md). Write `bindings_input.json` and run:

```bash
uv run python scripts/cli.py --root-dir "<series-root>" bind "<ep-dir>" \
  --bindings-json "<ep-dir>/subtitles/work/bindings_input.json"
```

- Set `"enroll": true` on high-confidence recurring hosts (`role: "host"`) to populate `_channel/host_voiceprints.npz`.
- `bind` automatically refreshes `subtitles/work/translation-input/batch-*.json` with resolved speaker names and updated glossary terms.

### 5. Glossary-Grounded LLM Batch Translation

Translate every `subtitles/work/translation-input/batch-XXXX.json` into `subtitles/work/translation-output/batch-XXXX.json` (`{"translations": [{"id": "...", "translation": "..."}]}`) using the active LLM (recommended cost/quality split: medium reasoning model for the 1-per-episode speaker resolver, fast `flash`-tier model for parallel batch translation). Never use raw machine-translation APIs.

### 6. Render & Validate Deliverables

```bash
uv run python scripts/cli.py --root-dir "<series-root>" render "<ep-dir>"
```

Produces:
- `<source_stem>.bilingual.ass` (auto-loading sidecar next to `.mp4`)
- `transcript.bilingual.md` (participant roster + sentence-level bilingual table)
- `transcript.bilingual.csv` (UTF-8-SIG Excel-ready structured table)
- `subtitles/{en.srt, zh-CN.srt, bilingual.srt, bilingual.ass}`

### 7. Global Name Sync (After Any User Correction)

After editing any `display_name` in `_channel/speakers_registry.json`:

```bash
uv run python scripts/cli.py --root-dir "<series-root>" sync-names
```

## Invariants

- Never delete or overwrite original source `.mp4` files without explicit user confirmation.
- Never print, export, or inspect browser cookie values.
- Keep `initial_prompt` under ~320 characters (<75 BPE tokens) and cap Whisper temperature at `(0.0, 0.2, 0.4)` to prevent opening-chunk decoder overflow hallucinations.
- On Windows CUDA 12, initialize `WeSpeakerEmbedder` (ONNX Runtime) before `faster-whisper` (CTranslate2) so the full cuDNN 9 DLL loads before CTranslate2's stripped stub.
