# Standard Series & Episode File Structure

```text
<SeriesRoot>/
├── _channel/
│   ├── speakers_registry.json             # Global canonical speaker registry (edit display_name -> sync-names)
│   ├── host_voiceprints.npz               # Persistent WeSpeaker ResNet293-LM 256-d host centroids
│   └── batch_progress.json                # Resumable episode completion ledger
│
└── EpNNN - <video_id>/
    ├── <id> - <title>.mp4                 # Original source video (read-only)
    ├── <id> - <title>.info.json           # yt-dlp metadata
    ├── <id> - <title>.description         # Episode description
    ├── <id> - <title>.webp                # Original thumbnail
    ├── <id> - <title>.bilingual.ass       # Auto-loading sidecar bilingual + role-colored speaker ASS
    ├── transcript.bilingual.md            # Participant roster + sentence-level bilingual Markdown
    ├── transcript.bilingual.csv           # Structured UTF-8-SIG CSV (Excel-ready)
    └── subtitles/
        ├── metadata.json                  # Canonical paper title, arXiv/URL, full authors, glossary
        ├── speakers.json                  # Cluster -> speaker_id, role (host|guest), confidence, evidence
        ├── contact-sheet.jpg              # 5x4 episode overview frames
        ├── visual-speakers.jpg            # Opening title slide + zoomed webcam columns
        ├── en.srt                         # Speaker-prefixed English SRT
        ├── zh-CN.srt                      # Speaker-prefixed Chinese SRT
        ├── bilingual.srt                  # Speaker-prefixed bilingual SRT
        ├── bilingual.ass                  # Master bilingual ASS
        └── work/                          # Internal pipeline state (asr_words, centroids, cues, batches, validation)
```
