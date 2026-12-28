"""Automated paper, author, and terminology metadata enrichment via local description, Substack/project URLs, and arXiv API."""

from __future__ import annotations

import html
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_STOP_TERMS = frozenset(
    {
        "The", "This", "That", "These", "Those", "With", "From", "Into", "Over",
        "Under", "Between", "Through", "During", "Before", "After", "Above", "Below",
        "We", "Our", "In", "On", "At", "For", "To", "Of", "And", "Or", "By", "Via",
        "Using", "Learning", "Towards", "Beyond", "Scaling", "General", "Robotic",
        "Robotics", "Robot", "Robots", "Policy", "Policies", "Model", "Models",
        "Manipulation", "Control", "System", "Systems", "Framework", "Paper",
        "Episode", "Geeking", "Follow", "Spotify", "YouTube", "Substack",
    }
)


def _http_get(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) RoboPapersIndexer/1.0"
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _clean_ep_title_to_paper_query(ep_title: str) -> str:
    # Strip leading "Ep#86:", "Episode #121:", "Ep 23 -", "with <Name>:"
    cleaned = re.sub(
        r"^\s*(?:Episode|Ep)\.?\s*#?\s*\d+\s*(?:with\s+[^:：\-]+)?\s*[:：\-]\s*",
        "",
        ep_title,
        flags=re.I,
    )
    # Strip trailing "with <Author Name>"
    cleaned = re.sub(r"\s+with\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\s*$", "", cleaned)
    return cleaned.replace("：", ":").strip()


def _parse_guest_names_from_text(text: str) -> list[str]:
    names: list[str] = []
    patterns = [
        r"(?:Geeking out with|With|Featuring|guests?)\s+([A-Z][A-Za-z\-']+(?:\s+[A-Z][A-Za-z\-']+){1,3}(?:\s*(?:,|&|and)\s*[A-Z][A-Za-z\-']+(?:\s+[A-Z][A-Za-z\-']+){1,3})*)",
        r"authors?\s+([A-Z][A-Za-z\-']+(?:\s+[A-Z][A-Za-z\-']+){1,3}(?:\s*(?:,|&|and)\s*[A-Z][A-Za-z\-']+(?:\s+[A-Z][A-Za-z\-']+){1,3})*)",
        r"Ep\.?#?\d+\s+with\s+([A-Z][A-Za-z\-']+(?:\s+[A-Z][A-Za-z\-']+){1,2})",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text):
            raw = m.group(1)
            for part in re.split(r"\s*(?:,|&|\band\b)\s*", raw):
                cand = part.strip(" .,;:!?\n\r")
                # Keep plausible 2..4 word person names.
                words = cand.split()
                if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w):
                    if cand not in {"Chris Paxton", "Michael Cho"} and cand not in names:
                        names.append(cand)
    return names


def _query_arxiv(paper_query: str, arxiv_id_hint: str | None = None) -> dict[str, Any]:
    try:
        if arxiv_id_hint:
            api_url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id_hint)}"
        else:
            q_words = re.findall(r"[A-Za-z0-9]+", paper_query)
            if len(q_words) < 2:
                return {}
            # Query exact title tokens in cs.RO / cs.AI / cs.LG / cs.CV
            ti_clause = " AND ".join(f"ti:{w}" for w in q_words[:8] if len(w) >= 2)
            api_url = (
                "https://export.arxiv.org/api/query?search_query="
                + urllib.parse.quote(ti_clause)
                + "&max_results=3"
            )
        xml_text = _http_get(api_url, timeout=10.0)
        root = ET.fromstring(xml_text)
        entries = root.findall("atom:entry", _ATOM_NS)
        if not entries:
            return {}

        # Pick best title token overlap entry
        target_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", paper_query) if len(w) >= 2}
        best_entry = None
        best_overlap = 0.0
        for entry in entries:
            t_el = entry.find("atom:title", _ATOM_NS)
            if t_el is None or not t_el.text:
                continue
            cand_title = re.sub(r"\s+", " ", t_el.text).strip()
            cand_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", cand_title) if len(w) >= 2}
            if not target_tokens:
                overlap = 1.0
            else:
                overlap = len(target_tokens & cand_tokens) / max(1, min(len(target_tokens), len(cand_tokens)))
            if overlap > best_overlap:
                best_overlap = overlap
                best_entry = entry

        if best_entry is None or (not arxiv_id_hint and best_overlap < 0.5):
            return {}

        title = re.sub(r"\s+", " ", best_entry.findtext("atom:title", "", _ATOM_NS)).strip()
        summary = re.sub(r"\s+", " ", best_entry.findtext("atom:summary", "", _ATOM_NS)).strip()
        id_url = best_entry.findtext("atom:id", "", _ATOM_NS).strip()
        m_id = re.search(r"(\d{4}\.\d{4,5})", id_url)
        arxiv_id = m_id.group(1) if m_id else ""
        authors = [
            re.sub(r"\s+", " ", a.findtext("atom:name", "", _ATOM_NS)).strip()
            for a in best_entry.findall("atom:author", _ATOM_NS)
            if a.findtext("atom:name", "", _ATOM_NS).strip()
        ]
        return {
            "title": title,
            "arxiv_id": arxiv_id,
            "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else id_url,
            "authors": authors,
            "abstract": summary,
        }
    except Exception:
        return {}


def _extract_glossary_terms(
    ep_title: str,
    paper_info: dict[str, Any],
    guest_hints: list[str],
    desc_text: str,
) -> list[str]:
    terms: list[str] = ["RoboPapers", "Chris Paxton", "Michael Cho", "Jiafei Duan"]
    for name in [*guest_hints, *paper_info.get("authors", [])[:10]]:
        if name and name not in terms:
            terms.append(name)

    # Extract acronyms, CamelCase model names, hyphenated model names from title & abstract.
    source_blob = " ".join(
        [
            _clean_ep_title_to_paper_query(ep_title),
            paper_info.get("title", ""),
            paper_info.get("abstract", ""),
            desc_text,
        ]
    )
    candidates = re.findall(
        r"\b(?:[A-Z][A-Za-z0-9]*[A-Z0-9][A-Za-z0-9\-]*(?:\s+\d+(?:\.\d+)?)?|[A-Z][a-z]+(?:-[A-Z0-9][A-Za-z0-9]+)+)\b",
        source_blob,
    )
    for cand in candidates:
        c = cand.strip(" -.,;:")
        if len(c) >= 2 and c not in _STOP_TERMS and c not in terms and not c.isdigit():
            terms.append(c)
        if len(terms) >= 36:
            break
    return terms


def enrich_episode_metadata(ep_dir: Path, force: bool = False) -> dict[str, Any]:
    """Build or load subtitles/metadata.json for an episode directory."""
    ep_dir = ep_dir.resolve()
    meta_path = ep_dir / "subtitles" / "metadata.json"
    if meta_path.is_file() and not force:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    parts = ep_dir.name.split(" - ", 1)
    ep_code = parts[0].strip()
    video_id = parts[1].strip() if len(parts) > 1 else ""

    info_data: dict[str, Any] = {}
    infos = sorted(ep_dir.glob("*.info.json"))
    if infos and infos[0].stat().st_size > 0:
        try:
            info_data = json.loads(infos[0].read_text(encoding="utf-8"))
        except Exception:
            info_data = {}

    descs = sorted(ep_dir.glob("*.description"))
    desc_text = (
        descs[0].read_text(encoding="utf-8", errors="replace").strip()
        if descs
        else str(info_data.get("description") or "")
    )

    ep_title = str(info_data.get("title") or "").strip()
    if not ep_title:
        mp4s = [p for p in ep_dir.glob("*.mp4") if not p.name.startswith("双语字幕")]
        if mp4s:
            ep_title = re.sub(r"^[A-Za-z0-9_-]{11}\s*-\s*", "", mp4s[0].stem).replace("：", ":")
        else:
            ep_title = ep_dir.name

    # Check if an arXiv ID or Substack page is directly linked in description.
    m_arxiv = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", desc_text, re.I)
    arxiv_hint = m_arxiv.group(1) if m_arxiv else None

    # If Substack link is present, scrape guest/arxiv hints from Substack HTML quickly.
    m_sub = re.search(r"https?://robopapers\.substack\.com/p/[^\s)>\"]+", desc_text)
    substack_text = ""
    if m_sub:
        try:
            sub_html = _http_get(m_sub.group(0), timeout=8.0)
            if not arxiv_hint:
                ma2 = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", sub_html, re.I)
                if ma2:
                    arxiv_hint = ma2.group(1)
            # Extract og:description
            m_og = re.search(r'<meta[^>]+property=["\']og:description["\'][^>]+content=["\']([^"\']+)', sub_html, re.I)
            if m_og:
                substack_text = html.unescape(m_og.group(1))
        except Exception:
            pass

    paper_query = _clean_ep_title_to_paper_query(ep_title)
    paper_info = _query_arxiv(paper_query, arxiv_id_hint=arxiv_hint)
    guest_hints = _parse_guest_names_from_text(f"{ep_title}\n{desc_text}\n{substack_text}")

    glossary = _extract_glossary_terms(ep_title, paper_info, guest_hints, f"{desc_text}\n{substack_text}")

    payload = {
        "episode": ep_code,
        "video_id": video_id,
        "episode_title": ep_title,
        "description": desc_text,
        "substack_summary": substack_text,
        "guest_hints": guest_hints,
        "paper": {
            "title": paper_info.get("title") or paper_query,
            "arxiv_id": paper_info.get("arxiv_id", ""),
            "url": paper_info.get("url", ""),
            "authors": paper_info.get("authors", []),
        },
        "glossary": glossary,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload
