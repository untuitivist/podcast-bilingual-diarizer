"""Core ASR, WeSpeaker diarization, sentence grouping, and bilingual rendering."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import numpy as np
from scipy.io import wavfile
from sklearn.cluster import AgglomerativeClustering, SpectralClustering

from .visual import correlate_clusters_with_webcam_tiles, extract_contact_and_speaker_sheets
from .wespeaker import (
    SAMPLE_RATE,
    WeSpeakerEmbedder,
    load_voiceprint_bank,
    update_voiceprint_bank,
)

WHISPER_MODEL_ID = "deepdml/faster-whisper-large-v3-turbo-ct2"
DEFAULT_FONT = "Microsoft YaHei UI"
TRANSLATION_BATCH_SIZE = 60
TRANSLATION_CONTEXT_SIZE = 3
ASS_WORD_JOINER = "\u2060"

_ABBREV_WORDS = frozenset(
    {"dr.", "mr.", "mrs.", "ms.", "prof.", "vs.", "etc.", "e.g.", "i.e.", "st.", "al."}
)


def find_source_mp4(ep_dir: Path) -> Path:
    """Locate the canonical source MP4 in an episode directory, preferring .hd.mp4 upgrades and ignoring derived burned outputs."""
    candidates = sorted(
        p
        for p in ep_dir.glob("*.mp4")
        if not p.name.startswith("双语字幕")
        and "bilingual" not in p.name.lower()
        and "speaker" not in p.name.lower()
    )
    if not candidates:
        raise FileNotFoundError(f"No source MP4 found in {ep_dir}")
    hd = [p for p in candidates if p.name.endswith(".hd.mp4")]
    if hd:
        return hd[0]
    non_master = [p for p in candidates if not p.name.endswith(".master.mp4")]
    return non_master[0] if non_master else candidates[0]


def probe_video(video_path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,codec_name:format=duration",
            "-of", "json", str(video_path),
        ],
        text=True,
    )
    data = json.loads(out)
    stream = (data.get("streams") or [{}])[0]
    duration = float((data.get("format") or {}).get("duration", 0.0))
    return {
        "width": int(stream.get("width") or 1920),
        "height": int(stream.get("height") or 1080),
        "codec": stream.get("codec_name") or "h264",
        "duration": duration,
    }


def extract_wav_16k(video_path: Path, wav_path: Path) -> np.ndarray:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-acodec", "pcm_s16le", str(wav_path),
        ],
        check=True,
    )
    sr, pcm = wavfile.read(wav_path)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"Expected {SAMPLE_RATE} Hz WAV, got {sr}")
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    return (pcm.astype(np.float32) / 32768.0).clip(-1.0, 1.0)


def build_whisper_prompts(metadata: dict[str, Any]) -> str:
    """Build a compact (<75 BPE tokens) Whisper initial_prompt so decoder token budget never overflows."""
    participants = [
        p["name"] for p in metadata.get("expected_participants", []) if p.get("name")
    ]
    authors = metadata.get("paper", {}).get("authors", [])[:6]
    glossary = metadata.get("glossary", [])[:18]

    seen: set[str] = set()
    ordered_terms: list[str] = []
    for item in [*participants, *authors, *glossary]:
        s = str(item).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            ordered_terms.append(s)

    paper_title = (metadata.get("paper", {}).get("title") or metadata.get("episode_title", ""))[:90]
    prompt = f"RoboPapers: {paper_title}. {', '.join(ordered_terms[:22])}."
    return prompt[:320]


def run_whisper_asr(
    audio: np.ndarray,
    metadata: dict[str, Any],
    cache_path: Path,
    force: bool = False,
) -> list[dict[str, Any]]:
    if cache_path.is_file() and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))["words"]

    from faster_whisper import WhisperModel

    initial_prompt = build_whisper_prompts(metadata)
    model = WhisperModel(WHISPER_MODEL_ID, device="cuda", compute_type="float16")
    segments_gen, info = model.transcribe(
        audio,
        language="en",
        beam_size=5,
        temperature=(0.0, 0.2, 0.4),
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 200},
        hallucination_silence_threshold=1.5,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
    )

    words: list[dict[str, Any]] = []
    for seg in segments_gen:
        if not seg.words:
            continue
        for w in seg.words:
            token = w.word.strip()
            if not token:
                continue
            start_s = round(float(w.start), 3)
            end_s = round(max(float(w.end), start_s + 0.04), 3)
            words.append(
                {
                    "word": token,
                    "start": start_s,
                    "end": end_s,
                    "prob": round(float(w.probability), 3),
                }
            )

    payload = {
        "model": WHISPER_MODEL_ID,
        "duration": round(float(info.duration), 3),
        "initial_prompt": initial_prompt,
        "word_count": len(words),
        "words": words,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return words


def _estimate_num_speakers_eigengap(affinity: np.ndarray, min_k: int = 2, max_k: int = 6) -> int:
    deg = affinity.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
    lap = np.eye(affinity.shape[0]) - (d_inv_sqrt[:, None] * affinity * d_inv_sqrt[None, :])
    eigvals = np.sort(np.real(np.linalg.eigvalsh(lap)))
    upper = min(max_k + 1, len(eigvals))
    if upper <= min_k:
        return min_k
    gaps = eigvals[min_k:upper] - eigvals[min_k - 1 : upper - 1]
    return int(min_k + int(np.argmax(gaps)))


def diarize_words_wespeaker(
    audio: np.ndarray,
    words: list[dict[str, Any]],
    num_speakers: int | None = None,
    embedder: WeSpeakerEmbedder | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Assign a speaker cluster to every ASR word via WeSpeaker ResNet293-LM + Spectral + Viterbi."""
    if not words:
        raise RuntimeError("Cannot diarize an empty word list")
    if embedder is None:
        embedder = WeSpeakerEmbedder(use_cuda=True)

    # 1. Merge words separated by <= 0.35s into contiguous speech runs.
    runs: list[tuple[float, float]] = []
    cur_s, cur_e = words[0]["start"], words[0]["end"]
    for w in words[1:]:
        if w["start"] - cur_e <= 0.35:
            cur_e = max(cur_e, w["end"])
        else:
            runs.append((cur_s, cur_e))
            cur_s, cur_e = w["start"], w["end"]
    runs.append((cur_s, cur_e))

    # 2. Build multi-scale embedding windows: sliding 1.8s (hop 0.45s) + tight short-run windows.
    win_len = 1.8
    win_hop = 0.45
    windows: list[tuple[float, float, bool]] = []  # (start, end, is_core_candidate)
    for r_s, r_e in runs:
        dur = r_e - r_s
        if dur < 0.36:
            mid = 0.5 * (r_s + r_e)
            windows.append((max(0.0, mid - 0.30), mid + 0.30, False))
        elif dur <= win_len:
            windows.append((r_s, r_e, dur >= 1.25))
        else:
            t = r_s
            while t + win_len <= r_e + 0.05:
                end_t = min(r_e, t + win_len)
                if end_t - t >= 1.0:
                    windows.append((t, end_t, (end_t - t) >= 1.4))
                t += win_hop
            if r_e - (t - win_hop) > 0.6 and (r_e - win_len) > r_s:
                windows.append((r_e - win_len, r_e, True))

    raw_intervals = [(s, e) for s, e, _ in windows]
    embs, valid_idx = embedder.embed_segments(audio, raw_intervals)
    if len(valid_idx) < 8:
        raise RuntimeError("Insufficient valid audio windows for speaker clustering")

    win_meta = [windows[i] for i in valid_idx]

    # 3. Filter core windows: >= 1.25s and high local consistency (rejects cross-talk transitions).
    core_indices: list[int] = []
    for idx, (s, e, is_core) in enumerate(win_meta):
        if not is_core:
            continue
        # Compare with immediate temporal neighbor if adjacent (< 0.8s gap).
        sims = []
        if idx > 0 and abs(s - win_meta[idx - 1][0]) < 1.0:
            sims.append(float(np.dot(embs[idx], embs[idx - 1])))
        if idx + 1 < len(win_meta) and abs(win_meta[idx + 1][0] - s) < 1.0:
            sims.append(float(np.dot(embs[idx], embs[idx + 1])))
        if not sims or max(sims) >= 0.50:
            core_indices.append(idx)

    if len(core_indices) < 12:
        core_indices = list(range(len(win_meta)))

    core_embs = embs[core_indices]
    if num_speakers and num_speakers >= 1:
        sim_matrix = np.clip(core_embs @ core_embs.T, 0.0, 1.0)
        thresh = np.percentile(sim_matrix, 75, axis=1, keepdims=True)
        pruned = np.where(sim_matrix >= thresh, sim_matrix ** 2, 0.0)
        affinity = 0.5 * (pruned + pruned.T)
        np.fill_diagonal(affinity, 1.0)
        k = min(num_speakers, len(core_indices))
        if k == 1:
            core_labels = np.zeros(len(core_indices), dtype=np.int32)
        else:
            sc = SpectralClustering(
                n_clusters=k,
                affinity="precomputed",
                assign_labels="kmeans",
                random_state=42,
                n_init=15,
            )
            core_labels = sc.fit_predict(affinity)
        centroids = np.zeros((k, 256), dtype=np.float32)
        for c in range(k):
            members = core_embs[core_labels == c]
            mean_v = members.mean(axis=0) if len(members) else core_embs[c]
            centroids[c] = mean_v / max(float(np.linalg.norm(mean_v)), 1e-8)
    else:
        # Calibrated WeSpeaker ResNet293-LM cosine agglomerative discovery:
        # Real speakers exceed >= max(35, 1.2% of core windows) while cross-talk/laugh micro-clusters stay <0.4%.
        agg = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=0.60,
        )
        agg_labels = agg.fit_predict(core_embs)
        min_major = max(35, int(0.012 * len(core_embs)))
        label_counts = sorted(
            ((int((agg_labels == lbl).sum()), int(lbl)) for lbl in set(agg_labels)),
            reverse=True,
        )
        major_labels = [lbl for cnt, lbl in label_counts if cnt >= min_major][:7]
        if len(major_labels) < 2 and len(label_counts) >= 2:
            major_labels = [lbl for _, lbl in label_counts[:2]]
        k = len(major_labels)
        centroids = np.zeros((k, 256), dtype=np.float32)
        for c, lbl in enumerate(major_labels):
            mean_v = core_embs[agg_labels == lbl].mean(axis=0)
            centroids[c] = mean_v / max(float(np.linalg.norm(mean_v)), 1e-8)

    for _ in range(3):
        scores = core_embs @ centroids.T
        assign = np.argmax(scores, axis=1)
        max_sc = scores[np.arange(len(core_embs)), assign]
        new_centroids = centroids.copy()
        for c in range(k):
            idx_c = np.where(assign == c)[0]
            if len(idx_c) >= 4:
                cutoff = np.percentile(max_sc[idx_c], 15)
                pure = idx_c[max_sc[idx_c] >= cutoff]
                v = core_embs[pure].mean(axis=0)
                new_centroids[c] = v / max(float(np.linalg.norm(v)), 1e-8)
        centroids = new_centroids

    # Merge any over-split centroids whose refined cosine similarity >= 0.68.
    merged_list: list[np.ndarray] = []
    for c in range(k):
        if not any(float(np.dot(centroids[c], m)) >= 0.68 for m in merged_list):
            merged_list.append(centroids[c])
    centroids = np.stack(merged_list, axis=0)
    k = centroids.shape[0]

    # Re-order cluster IDs deterministically by total core speaking time descending (0 = most active).
    final_core_assign = np.argmax(core_embs @ centroids.T, axis=1)
    counts = [(int((final_core_assign == c).sum()), c) for c in range(k)]
    counts.sort(reverse=True)
    perm = [old_c for _, old_c in counts]
    centroids = centroids[perm]

    # 5. Score every sliding window against centroids, then run Viterbi decoding across words.
    win_sims = embs @ centroids.T  # [N_win, K]
    win_starts = np.array([w[0] for w in win_meta], dtype=np.float64)
    win_ends = np.array([w[1] for w in win_meta], dtype=np.float64)
    win_mids = 0.5 * (win_starts + win_ends)

    n_words = len(words)
    word_obs = np.zeros((n_words, k), dtype=np.float64)
    kappa = 12.0  # Cosine concentration factor

    for i, w in enumerate(words):
        ws, we = w["start"], w["end"]
        overlap = np.minimum(we, win_ends) - np.maximum(ws, win_starts)
        hit = np.where(overlap > 0.0)[0]
        if len(hit) > 0:
            # Prefer tighter windows for short interjections so long neighbors don't drown 0.6s replies.
            win_durs = np.maximum(win_ends[hit] - win_starts[hit], 0.35)
            weights = overlap[hit] / win_durs
            avg_sim = (weights[:, None] * win_sims[hit]).sum(axis=0) / max(float(weights.sum()), 1e-8)
        else:
            nearest = int(np.argmin(np.abs(win_mids - 0.5 * (ws + we))))
            avg_sim = win_sims[nearest]
        word_obs[i] = kappa * avg_sim

    # Viterbi dynamic programming with punctuation- & pause-aware switch costs.
    dp = np.zeros((n_words, k), dtype=np.float64)
    back = np.zeros((n_words, k), dtype=np.int32)
    dp[0] = word_obs[0]

    for i in range(1, n_words):
        prev_word = words[i - 1]["word"]
        gap = words[i]["start"] - words[i - 1]["end"]
        has_end_punct = bool(prev_word) and prev_word[-1] in ".?!" and prev_word.lower() not in _ABBREV_WORDS

        if gap >= 0.55:
            switch_penalty = 1.1
        elif has_end_punct or gap >= 0.22:
            switch_penalty = 2.5
        else:
            switch_penalty = 5.4

        for c in range(k):
            costs = dp[i - 1] - switch_penalty
            costs[c] = dp[i - 1, c]
            best_prev = int(np.argmax(costs))
            dp[i, c] = costs[best_prev] + word_obs[i, c]
            back[i, c] = best_prev

    labels = np.zeros(n_words, dtype=np.int32)
    labels[-1] = int(np.argmax(dp[-1]))
    for i in range(n_words - 2, -1, -1):
        labels[i] = back[i + 1, labels[i + 1]]

    # Attach cluster & confidence margin to words.
    labeled_words: list[dict[str, Any]] = []
    for i, w in enumerate(words):
        c = int(labels[i])
        sims = word_obs[i] / kappa
        best_sim = float(sims[c])
        second_sim = float(np.partition(sims, -2)[-2]) if k > 1 else 0.0
        labeled_words.append(
            {
                **w,
                "cluster": c,
                "spk_sim": round(best_sim, 3),
                "spk_margin": round(best_sim - second_sim, 3),
            }
        )

    # Summarize clusters for inspection & voiceprint matching.
    cluster_stats = []
    for c in range(k):
        cw = [w for w in labeled_words if w["cluster"] == c]
        dur = sum(w["end"] - w["start"] for w in cw)
        cluster_stats.append(
            {
                "cluster": c,
                "word_count": len(cw),
                "speech_seconds": round(dur, 1),
                "mean_sim": round(float(np.mean([w["spk_sim"] for w in cw])) if cw else 0.0, 3),
            }
        )

    return labeled_words, centroids, {"num_speakers": k, "clusters": cluster_stats}


def _join_words(words: list[dict[str, Any]]) -> str:
    text = " ".join(w["word"] for w in words)
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    text = re.sub(r"(\w)\s+-\s*(\w)", r"\1-\2", text)
    return text.strip()


def build_sentences_and_cues(
    labeled_words: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group per-word diarization into 100% single-speaker sentences and display cues."""
    sentences: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []

    def flush_sentence() -> None:
        if not buf:
            return
        sid = len(sentences) + 1
        sentences.append(
            {
                "sentence_id": sid,
                "cluster": int(buf[0]["cluster"]),
                "start": buf[0]["start"],
                "end": buf[-1]["end"],
                "en": _join_words(buf),
                "words": list(buf),
            }
        )
        buf.clear()

    for idx, w in enumerate(labeled_words):
        if buf:
            prev = buf[-1]
            gap = w["start"] - prev["end"]
            dur = prev["end"] - buf[0]["start"]
            prev_tok = prev["word"]
            is_end_punct = (
                bool(prev_tok)
                and prev_tok[-1] in ".?!"
                and prev_tok.lower() not in _ABBREV_WORDS
            )
            speaker_changed = w["cluster"] != buf[0]["cluster"]
            long_pause = gap >= 1.15 and dur >= 1.2
            long_clause = (
                dur >= 12.0
                and len(_join_words(buf)) >= 150
                and (prev_tok.endswith((",", ";", ":")) or gap >= 0.35)
            )
            if speaker_changed or (is_end_punct and dur >= 1.1) or long_pause or long_clause:
                flush_sentence()
        buf.append(w)
    flush_sentence()

    # Derive display subtitle cues: 1:1 for short/medium sentences, balanced clause split for long ones.
    cues: list[dict[str, Any]] = []
    for sent in sentences:
        s_words = sent["words"]
        chunks = _split_words_into_cue_chunks(s_words, max_chars=92, max_sec=7.2)
        cue_ids: list[str] = []
        for ch in chunks:
            cid_num = len(cues) + 1
            cid = f"cue-{cid_num:06d}"
            cue_ids.append(cid)
            cues.append(
                {
                    "id": cid,
                    "position": cid_num,
                    "sentence_id": sent["sentence_id"],
                    "cluster": sent["cluster"],
                    "start_ms": int(round(ch[0]["start"] * 1000)),
                    "end_ms": max(int(round(ch[0]["start"] * 1000)) + 120, int(round(ch[-1]["end"] * 1000))),
                    "en": _join_words(ch),
                }
            )
        sent["cue_ids"] = cue_ids
        del sent["words"]

    # Ensure strictly non-overlapping monotonic cue end_ms.
    for cur, nxt in zip(cues, cues[1:]):
        if cur["end_ms"] > nxt["start_ms"]:
            cur["end_ms"] = max(cur["start_ms"] + 40, nxt["start_ms"])

    return sentences, cues


def _split_words_into_cue_chunks(
    words: list[dict[str, Any]],
    max_chars: int = 92,
    max_sec: float = 7.2,
) -> list[list[dict[str, Any]]]:
    text = _join_words(words)
    dur = words[-1]["end"] - words[0]["start"]
    if len(words) <= 3 or (len(text) <= max_chars and dur <= max_sec):
        return [words]

    # Find best natural midpoint split (prefer comma/semicolon or largest pause in middle 30%..70%).
    n = len(words)
    lo = max(1, int(n * 0.28))
    hi = min(n - 1, max(lo + 1, int(n * 0.72)))
    best_split = n // 2
    best_score = -1e9
    for split_i in range(lo, hi + 1):
        prev_w = words[split_i - 1]
        next_w = words[split_i]
        gap = next_w["start"] - prev_w["end"]
        punct_bonus = 2.0 if prev_w["word"].endswith((",", ";", ":", "—", "-")) else 0.0
        conj_bonus = 0.7 if next_w["word"].lower() in {"and", "but", "so", "because", "which", "where", "while", "or", "that"} else 0.0
        balance_penalty = 1.5 * abs((split_i / n) - 0.5)
        score = punct_bonus + conj_bonus + min(gap, 0.8) * 2.5 - balance_penalty
        if score > best_score:
            best_score = score
            best_split = split_i

    left = _split_words_into_cue_chunks(words[:best_split], max_chars=max_chars, max_sec=max_sec)
    right = _split_words_into_cue_chunks(words[best_split:], max_chars=max_chars, max_sec=max_sec)
    return left + right


def write_translation_batches(
    work_dir: Path,
    cues: list[dict[str, Any]],
    metadata: dict[str, Any],
    speakers_map: dict[int, dict[str, str]] | None = None,
) -> list[str]:
    in_dir = work_dir / "translation-input"
    out_dir = work_dir / "translation-output"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in in_dir.glob("batch-*.json"):
        old.unlink()

    def fmt_item(c: dict[str, Any]) -> dict[str, str]:
        spk = (
            speakers_map[c["cluster"]]["display_name"]
            if speakers_map and c["cluster"] in speakers_map
            else f"Cluster-{c['cluster']}"
        )
        return {"id": c["id"], "speaker": spk, "source": c["en"]}

    batch_paths: list[str] = []
    glossary = metadata.get("glossary", [])
    paper_title = metadata.get("paper", {}).get("title") or metadata.get("episode_title", "")

    for b_idx, start in enumerate(range(0, len(cues), TRANSLATION_BATCH_SIZE), start=1):
        chunk = cues[start : start + TRANSLATION_BATCH_SIZE]
        before = cues[max(0, start - TRANSLATION_CONTEXT_SIZE) : start]
        after = cues[start + len(chunk) : start + len(chunk) + TRANSLATION_CONTEXT_SIZE]
        payload = {
            "batch_index": b_idx,
            "target_language": "zh-CN",
            "paper_title": paper_title,
            "glossary": glossary,
            "context": {
                "before": [fmt_item(x) for x in before],
                "after": [fmt_item(x) for x in after],
            },
            "items": [fmt_item(x) for x in chunk],
        }
        p = in_dir / f"batch-{b_idx:04d}.json"
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        batch_paths.append(str(p))
    return batch_paths


def _srt_ts(ms: int) -> str:
    h, rem = divmod(max(0, ms), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, mil = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{mil:03d}"


def _ass_ts(ms: int, end: bool = False) -> str:
    cs = (max(0, ms) + 9) // 10 if end else max(0, ms) // 10
    h, rem = divmod(cs, 360_000)
    m, rem = divmod(rem, 6_000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def _hms(sec: float) -> str:
    total = max(0, int(round(sec)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _ass_escape(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch == "\\":
            out.append("\\" + ASS_WORD_JOINER)
        elif ch == "{":
            out.append(r"\{{}")
        elif ch == "\n":
            out.append(r"\N")
        else:
            out.append(ch)
    return "".join(out)


def _normalize_zh_caption(text: str) -> str:
    return re.sub(r"\s*[，。]+\s*", " ", text).strip()


def _wrap_text(text: str, max_cols: int) -> str:
    """Balanced display-width-aware line wrapper (CJK=2 cols, ASCII=1 col) avoiding 1-word orphans."""
    def width(s: str) -> int:
        return sum(2 if ord(c) > 0x2E80 else 1 for c in s)

    clean = re.sub(r"\s+", " ", text).strip()
    total_w = width(clean)
    if total_w <= max_cols:
        return clean

    num_lines = math.ceil(total_w / max_cols)
    # Target balanced line width with small slack so natural word/clause boundaries fit cleanly.
    target_cols = min(max_cols, math.ceil(total_w / num_lines) + 6)

    words: list[str] = []
    buf = ""
    for ch in clean:
        if ord(ch) > 0x2E80:
            if buf:
                words.append(buf)
                buf = ""
            words.append(ch)
        elif ch == " ":
            if buf:
                words.append(buf)
                buf = ""
            words.append(" ")
        else:
            buf += ch
    if buf:
        words.append(buf)

    lines: list[str] = []
    cur = ""
    for idx, tok in enumerate(words):
        if tok == " " and not cur:
            continue
        limit = target_cols if len(lines) < num_lines - 1 else max_cols
        if cur and width(cur + tok) > limit:
            lines.append(cur.strip())
            cur = "" if tok == " " else tok
        else:
            cur += tok
    if cur.strip():
        lines.append(cur.strip())
    return "\n".join(lines) if lines else clean


def transcribe_and_diarize(
    ep_dir: Path,
    registry_path: Path,
    voiceprint_bank_path: Path,
    num_speakers: int | None = None,
    force_asr: bool = False,
) -> dict[str, Any]:
    """Run Steps 1-3: video probe, visual sheets, Whisper word-level ASR, WeSpeaker ResNet293 clustering."""
    ep_dir = ep_dir.resolve()
    sub_dir = ep_dir / "subtitles"
    work_dir = sub_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    meta_path = sub_dir / "metadata.json"
    if not meta_path.is_file():
        from .metadata_enricher import enrich_episode_metadata

        metadata = enrich_episode_metadata(ep_dir)
    else:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    video_path = find_source_mp4(ep_dir)
    video_info = probe_video(video_path)
    visuals = extract_contact_and_speaker_sheets(video_path, video_info["duration"], sub_dir)

    # Initialize WeSpeaker ONNX session before CTranslate2 so Windows loads the full cuDNN 9 DLLs
    # rather than CTranslate2's stripped stub DLL of the same basename.
    embedder = WeSpeakerEmbedder(use_cuda=True)

    wav_path = work_dir / "_temp_16k.wav"
    try:
        audio = extract_wav_16k(video_path, wav_path)
    finally:
        if wav_path.exists():
            wav_path.unlink()

    words = run_whisper_asr(
        audio,
        metadata,
        cache_path=work_dir / "asr_words.json",
        force=force_asr,
    )

    labeled_words, centroids, cluster_info = diarize_words_wespeaker(
        audio, words, num_speakers=num_speakers, embedder=embedder
    )
    np.save(work_dir / "cluster_centroids.npy", centroids)

    sentences, cues = build_sentences_and_cues(labeled_words)
    (work_dir / "sentences.json").write_text(
        json.dumps(sentences, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (work_dir / "cues.json").write_text(
        json.dumps(cues, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (work_dir / "video_info.json").write_text(
        json.dumps({"source_mp4": video_path.name, **video_info}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Archive clean English SRT in work/source.original.srt.
    raw_srt_blocks = [
        f"{c['position']}\n{_srt_ts(c['start_ms'])} --> {_srt_ts(c['end_ms'])}\n{c['en']}"
        for c in cues
    ]
    (work_dir / "source.original.srt").write_text("\n\n".join(raw_srt_blocks) + "\n", encoding="utf-8")

    # Match cluster centroids against Host Voiceprint Bank + run visual tile motion correlation.
    bank = load_voiceprint_bank(voiceprint_bank_path)
    registry = (
        json.loads(registry_path.read_text(encoding="utf-8")).get("speakers", {})
        if registry_path.is_file()
        else {}
    )
    tile_corr = correlate_clusters_with_webcam_tiles(
        video_path,
        num_tiles=cluster_info["num_speakers"],
        words=labeled_words,
        num_clusters=cluster_info["num_speakers"],
    )

    id_kw_re = re.compile(
        r"\b(my name|i'm |i am |welcome|host|phd|professor|student|university|stanford|berkeley|cmu|mit|uw|work with)\b",
        re.I,
    )
    cluster_samples: list[dict[str, Any]] = []
    for stat in cluster_info["clusters"]:
        c = stat["cluster"]
        c_sents = [s for s in sentences if s["cluster"] == c]
        early_samples = [
            f"[{_hms(s['start'])}-{_hms(s['end'])}] {s['en']}"
            for s in c_sents[:8]
        ]
        identity_clues: list[str] = []
        for idx_s, s in enumerate(sentences):
            if s["cluster"] != c:
                continue
            if id_kw_re.search(s["en"]) and len(identity_clues) < 8:
                prev_ctx = (
                    f"(prev c{sentences[idx_s - 1]['cluster']}: {sentences[idx_s - 1]['en'][:90]}) -> "
                    if idx_s > 0
                    else ""
                )
                identity_clues.append(f"{prev_ctx}[{_hms(s['start'])}] {s['en']}")

        bank_matches = {}
        for spk_id, ref_vec in bank.items():
            sim = float(np.dot(centroids[c], ref_vec))
            disp = registry.get(spk_id, {}).get("display_name", spk_id)
            bank_matches[f"{spk_id} ({disp})"] = round(sim, 3)

        cluster_samples.append(
            {
                **stat,
                "voiceprint_bank_similarity": dict(
                    sorted(bank_matches.items(), key=lambda kv: kv[1], reverse=True)
                ),
                "early_utterances": early_samples,
                "identity_clues": identity_clues,
            }
        )

    summary = {
        "episode_dir": str(ep_dir),
        "source_mp4": video_path.name,
        "video": video_info,
        "visuals": visuals,
        "word_count": len(labeled_words),
        "sentence_count": len(sentences),
        "cue_count": len(cues),
        "tile_motion_correlation": tile_corr,
        "clusters": cluster_samples,
    }
    (work_dir / "clusters_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_translation_batches(work_dir, cues, metadata)
    return summary


def bind_episode_speakers(
    ep_dir: Path,
    registry_path: Path,
    voiceprint_bank_path: Path,
    cluster_bindings: list[dict[str, Any]],
    enroll_voiceprints: bool = True,
) -> dict[str, Any]:
    """Bind cluster_id -> canonical speaker_id & role, register new speakers, and optionally enroll voiceprints."""
    ep_dir = ep_dir.resolve()
    sub_dir = ep_dir / "subtitles"
    work_dir = sub_dir / "work"

    reg_data = json.loads(registry_path.read_text(encoding="utf-8"))
    speakers_reg = reg_data.setdefault("speakers", {})
    centroids = np.load(work_dir / "cluster_centroids.npy")

    ep_code = ep_dir.name.split(" - ")[0].strip()
    resolved_clusters: list[dict[str, Any]] = []
    to_enroll: dict[str, np.ndarray] = {}
    cluster_lookup: dict[int, dict[str, str]] = {}

    for item in cluster_bindings:
        cid = int(item["cluster"])
        spk_id = str(item["speaker_id"]).strip()
        role = str(item["role"]).strip()  # "host" or "guest"
        if role not in {"host", "guest"}:
            raise ValueError(f"Invalid role {role!r} for cluster {cid}; expected 'host' or 'guest'")

        if spk_id not in speakers_reg:
            disp_name = str(item.get("display_name") or spk_id).strip()
            speakers_reg[spk_id] = {
                "speaker_id": spk_id,
                "display_name": disp_name,
                "default_role": role,
                "aliases": item.get("aliases", []),
                "affiliation": item.get("affiliation", ""),
                "episodes": [ep_code],
            }
        else:
            eps = speakers_reg[spk_id].setdefault("episodes", [])
            if ep_code not in eps:
                eps.append(ep_code)

        disp = speakers_reg[spk_id]["display_name"]
        record = {
            "cluster": cid,
            "speaker_id": spk_id,
            "display_name": disp,
            "role": role,
            "confidence": item.get("confidence", "high"),
            "evidence": item.get("evidence", ""),
        }
        resolved_clusters.append(record)
        cluster_lookup[cid] = record

        if enroll_voiceprints and item.get("enroll", role == "host"):
            to_enroll[spk_id] = centroids[cid]

    registry_path.write_text(
        json.dumps(reg_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if to_enroll:
        update_voiceprint_bank(voiceprint_bank_path, to_enroll)

    speakers_doc = {
        "episode": ep_code,
        "clusters": sorted(resolved_clusters, key=lambda r: r["cluster"]),
    }
    (sub_dir / "speakers.json").write_text(
        json.dumps(speakers_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Refresh translation input batches so translators see real speaker names on every cue.
    cues = json.loads((work_dir / "cues.json").read_text(encoding="utf-8"))
    meta_path = sub_dir / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    write_translation_batches(work_dir, cues, metadata, speakers_map=cluster_lookup)
    return speakers_doc


def load_cue_translations(work_dir: Path, cues: list[dict[str, Any]]) -> dict[str, str]:
    out_dir = work_dir / "translation-output"
    files = sorted(out_dir.glob("batch-*.json"))
    if not files:
        raise RuntimeError(f"No translation output batches found in {out_dir}")

    expected = {c["id"] for c in cues}
    collected: dict[str, str] = {}
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        rows = data["translations"] if isinstance(data, dict) else data
        for row in rows:
            cid = row["id"]
            zh = str(row["translation"]).strip()
            if not zh:
                raise RuntimeError(f"Empty translation for {cid} in {f.name}")
            if cid in collected:
                raise RuntimeError(f"Duplicate translation for {cid} in {f.name}")
            collected[cid] = zh

    missing = sorted(expected - set(collected))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} cue translations (first: {missing[:5]})")
    return collected


def render_episode_deliverables(ep_dir: Path, registry_path: Path) -> dict[str, Any]:
    """Render subtitles/{en,zh-CN,bilingual}.srt, bilingual.ass, <stem>.bilingual.ass, and transcript.bilingual.{md,csv}."""
    ep_dir = ep_dir.resolve()
    sub_dir = ep_dir / "subtitles"
    work_dir = sub_dir / "work"

    registry = json.loads(registry_path.read_text(encoding="utf-8")).get("speakers", {})
    speakers_doc = json.loads((sub_dir / "speakers.json").read_text(encoding="utf-8"))
    metadata = (
        json.loads((sub_dir / "metadata.json").read_text(encoding="utf-8"))
        if (sub_dir / "metadata.json").is_file()
        else {}
    )
    video_info = json.loads((work_dir / "video_info.json").read_text(encoding="utf-8"))
    cues = json.loads((work_dir / "cues.json").read_text(encoding="utf-8"))
    sentences = json.loads((work_dir / "sentences.json").read_text(encoding="utf-8"))
    translations = load_cue_translations(work_dir, cues)

    # Resolve live display_name from global speakers_registry.json so name edits propagate instantaneously.
    cluster_map: dict[int, dict[str, str]] = {}
    for c_rec in speakers_doc["clusters"]:
        spk_id = c_rec["speaker_id"]
        reg_entry = registry.get(spk_id, {})
        disp_name = reg_entry.get("display_name") or c_rec.get("display_name") or spk_id
        cluster_map[int(c_rec["cluster"])] = {
            "speaker_id": spk_id,
            "display_name": disp_name,
            "role": c_rec["role"],
            "affiliation": reg_entry.get("affiliation", ""),
        }

    # Layout sizing derived from aspect ratio (PlayResY=1080).
    width = int(video_info.get("width") or 1920)
    height = int(video_info.get("height") or 1080)
    play_res_y = 1080
    play_res_x = max(320, round(play_res_y * width / height))
    pos_x = play_res_x // 2
    bottom_margin = 46
    pos_y = play_res_y - bottom_margin
    en_cols = 72
    zh_cols = 60

    en_srt_blocks: list[str] = []
    zh_srt_blocks: list[str] = []
    bi_srt_blocks: list[str] = []
    ass_events: list[str] = []

    for cue in cues:
        idx = cue["position"]
        spk = cluster_map[int(cue["cluster"])]
        spk_name = spk["display_name"]
        role = spk["role"]
        en_raw = cue["en"]
        zh_raw = _normalize_zh_caption(translations[cue["id"]])

        en_wrapped = _wrap_text(en_raw, en_cols)
        zh_wrapped = _wrap_text(zh_raw, zh_cols)
        t_line = f"{_srt_ts(cue['start_ms'])} --> {_srt_ts(cue['end_ms'])}"

        en_srt_blocks.append(f"{idx}\n{t_line}\n[{spk_name}] {en_wrapped}")
        zh_srt_blocks.append(f"{idx}\n{t_line}\n[{spk_name}] {zh_wrapped}")
        bi_srt_blocks.append(f"{idx}\n{t_line}\n[{spk_name}]\n{en_wrapped}\n{zh_wrapped}")

        # ASS role-colored speaker tag: Host = sky-cyan (&HFFCC44&), Guest = mint-emerald (&H78EE90&).
        badge_color = "&HFFCC44&" if role == "host" else "&H78EE90&"
        role_tag = "Host" if role == "host" else "Guest"
        esc_spk = _ass_escape(f"[{role_tag} · {spk_name}]")
        esc_en = _ass_escape(en_wrapped)
        esc_zh = _ass_escape(zh_wrapped)

        s_ass = _ass_ts(cue["start_ms"])
        e_ass = _ass_ts(cue["end_ms"], end=True)
        anchor = rf"{{\an2\pos({pos_x},{pos_y})\fs30}}"

        box_text = rf"{anchor}{esc_spk}\N{{\fs38}}{esc_en}\N{{\fs44}}{esc_zh}"
        fg_text = (
            rf"{anchor}{{\1c{badge_color}}}{esc_spk}"
            rf"\N{{\fs38\1c&HFFFFFF&}}{esc_en}"
            rf"\N{{\fs44\1c&H00FFFF&}}{esc_zh}"
        )
        ass_events.append(f"Dialogue: 0,{s_ass},{e_ass},BilingualBox,,0,0,0,,{box_text}")
        ass_events.append(f"Dialogue: 1,{s_ass},{e_ass},Bilingual,,0,0,0,,{fg_text}")

    ass_header = f"""[Script Info]
; Generated by RoboPapers SOTA Audio-Visual Speaker Pipeline
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Bilingual,{DEFAULT_FONT},44,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,2,1,2,80,80,{bottom_margin},1
Style: BilingualBox,{DEFAULT_FONT},44,&HFF000000,&HFF000000,&H78000000,&H78000000,-1,0,0,0,100,100,0,0,4,8,0,2,80,80,{bottom_margin},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ass_content = ass_header + "\n".join(ass_events) + "\n"

    (sub_dir / "en.srt").write_text("\n\n".join(en_srt_blocks) + "\n", encoding="utf-8")
    (sub_dir / "zh-CN.srt").write_text("\n\n".join(zh_srt_blocks) + "\n", encoding="utf-8")
    (sub_dir / "bilingual.srt").write_text("\n\n".join(bi_srt_blocks) + "\n", encoding="utf-8")
    (sub_dir / "bilingual.ass").write_text(ass_content, encoding="utf-8")

    # Write auto-loading sidecar ASS directly alongside the canonical source MP4.
    source_mp4 = ep_dir / video_info["source_mp4"]
    sidecar_ass = ep_dir / f"{source_mp4.stem}.bilingual.ass"
    sidecar_ass.write_text(ass_content, encoding="utf-8")

    # Build sentence-level bilingual speaker transcript (MD + UTF-8-SIG CSV).
    csv_rows: list[dict[str, Any]] = []
    spk_totals: dict[str, list[Any]] = {}

    for sent in sentences:
        spk = cluster_map[int(sent["cluster"])]
        zh_joined = " ".join(
            _normalize_zh_caption(translations[cid]) for cid in sent["cue_ids"]
        ).strip()
        row = {
            "sentence_id": sent["sentence_id"],
            "start": _hms(sent["start"]),
            "end": _hms(sent["end"]),
            "start_sec": round(float(sent["start"]), 3),
            "end_sec": round(float(sent["end"]), 3),
            "speaker_id": spk["speaker_id"],
            "speaker_name": spk["display_name"],
            "role": spk["role"],
            "zh": zh_joined,
            "en": sent["en"],
        }
        csv_rows.append(row)
        acc = spk_totals.setdefault(
            spk["speaker_id"], [spk["display_name"], spk["role"], spk["affiliation"], 0, 0.0]
        )
        acc[3] += 1
        acc[4] += max(0.0, sent["end"] - sent["start"])

    csv_path = ep_dir / "transcript.bilingual.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "sentence_id", "start", "end", "speaker_id",
                "speaker_name", "role", "zh", "en",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    ep_title = metadata.get("episode_title") or source_mp4.stem
    paper_info = metadata.get("paper", {})
    md_lines = [
        f"# {ep_title}",
        "",
    ]
    if paper_info.get("title"):
        paper_line = f"- **Paper**: *{paper_info['title']}*"
        if paper_info.get("url"):
            paper_line += f" ([{paper_info.get('arxiv_id') or 'Link'}]({paper_info['url']}))"
        md_lines.append(paper_line)
    if paper_info.get("authors"):
        md_lines.append(f"- **Paper Authors**: {', '.join(paper_info['authors'])}")
    md_lines.extend(
        [
            "",
            "## 说话人阵容（Participants）",
            "",
            "| 角色 (Role) | 姓名 (Name) | 全局 ID (`speaker_id`) | 机构 (Affiliation) | 句数 | 发言时长 |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for spk_id, (d_name, s_role, affil, s_cnt, s_dur) in sorted(
        spk_totals.items(), key=lambda kv: (0 if kv[1][1] == "host" else 1, -kv[1][4])
    ):
        role_zh = "主持人 (Host)" if s_role == "host" else "受邀嘉宾 (Guest)"
        md_lines.append(
            f"| {role_zh} | **{d_name}** | `{spk_id}` | {affil or '-'} | {s_cnt} | {_hms(s_dur)} |"
        )

    md_lines.extend(
        [
            "",
            "## 双语对照逐句稿（Bilingual Speaker Transcript）",
            "",
            "| 时间 | 角色 | 说话人 | 中文精译 | English |",
            "|---|---|---|---|---|",
        ]
    )
    for r in csv_rows:
        r_badge = "Host" if r["role"] == "host" else "Guest"
        zh_esc = r["zh"].replace("|", "\\|")
        en_esc = r["en"].replace("|", "\\|")
        md_lines.append(
            f"| `{r['start']}-{r['end']}` | {r_badge} | **{r['speaker_name']}** | {zh_esc} | {en_esc} |"
        )

    md_path = ep_dir / "transcript.bilingual.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    validation = {
        "ok": True,
        "cue_count": len(cues),
        "sentence_count": len(csv_rows),
        "speakers": list(spk_totals.keys()),
        "sidecar_ass": sidecar_ass.name,
        "transcript_md": md_path.name,
        "transcript_csv": csv_path.name,
    }
    (work_dir / "validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return validation
