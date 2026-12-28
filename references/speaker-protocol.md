# 4-Modal Speaker Identification & Diarization Protocol

## 1. Roles & Global Identity

- Every speaker has one globally unique `speaker_id` in `_channel/speakers_registry.json` (`spk_<firstname>_<lastname>`, lowercase snake_case).
- Every episode assigns each cluster a per-episode `role`: `"host"` or `"guest"`.
- If a recurring host appears as an interviewed paper author in a specific episode, keep their canonical `speaker_id` unchanged and set that episode's `role` to `"guest"`.

## 2. Calibrated Auto-$K$ Neural Diarization

1. Extract 16 kHz mono float32 audio and run `faster-whisper` (`large-v3-turbo` FP16) with `word_timestamps=True`, `vad_filter=True`, `condition_on_previous_text=False`, `temperature=(0.0, 0.2, 0.4)`, and a compact `<320`-char `initial_prompt`.
2. Build multi-scale speech windows (`1.8s` sliding with `0.45s` hop + tight short-turn windows) and extract L2-normalized 256-dim embeddings via `WeSpeaker ResNet293-LM` (`voxceleb_resnet293_LM.onnx`) using exact Kaldi 80-dim log-Mel Fbank (`25ms` Povey window, `10ms` shift, `20–8000 Hz`, natural log, utterance CMN).
3. Discover speaker count $K$ via `AgglomerativeClustering(metric="cosine", linkage="average", distance_threshold=0.60)` over locally consistent core windows (`>= 1.4s`), keeping major clusters with `>= max(35, 1.2% * N_core)` windows (bounded to `[2, 7]`), followed by 3 iterations of Trimmed Cosine vMF refinement and merging any centroids with cosine similarity `>= 0.68`.
4. Decode per-word speaker assignments via Viterbi DP with pause- and punctuation-aware switch penalties (`1.1` for pauses `>= 0.55s`, `2.5` at sentence punctuation or `>= 0.22s` pause, `5.4` mid-clause).
5. Group words into 100% single-speaker sentences and balanced display cues (`<= 92` chars / `<= 7.2s`).

## 3. 4-Modal Naming Decision Order

1. **Voiceprint Bank (`_channel/host_voiceprints.npz`)**: Cosine similarity `>= 0.72` locks recurring hosts automatically.
2. **Dialogue Anchors (`early_utterances` + `identity_clues`)**: Self-introductions and direct-address turn handoffs pin guest clusters.
3. **Visual Grounding (`visual-speakers.jpg` + `tile_motion_correlation`)**: Opening title slide author headshots + right-column webcam tile motion z-scores disambiguate co-authors.
4. **Web / arXiv Author Verification**: Search paper title or project URL whenever descriptions omit surnames or affiliations.
