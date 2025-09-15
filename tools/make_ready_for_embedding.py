#!/usr/bin/env python3
"""
make_ready_for_embedding.py

Scans tools/subtitles/<slug> for *.srt files, reads the adjacent
<basename>.info.json written by transcribe_videos.py, and emits
tools/ready_for_embedding_<slug>.jsonl with fields:
  chunk_id, chunk, title, source_url, transcription_date

Usage:
  python make_ready_for_embedding.py --pastor adeyemi --tools_dir tools \
    --max_words 350 --overlap_words 60
OR
  python -X utf8 make_ready_for_embedding.py --pastor adeyemi --tools_dir tools     --max_words 350 --overlap_words 60

"""
import os
import re
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

TS_RE = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3} --> ")

def read_srt_text(path: Path) -> str:
    """Very simple SRT to plain text: drop indices/timestamps, keep text lines."""
    lines = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip("\ufeff").strip()
        if not s:
            continue
        if s.isdigit():
            continue
        if TS_RE.match(s):
            continue
        lines.append(s)
    # join with spaces, but collapse duplicate spaces
    txt = " ".join(lines)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt

def load_info(info_path: Path) -> Dict:
    if info_path.exists():
        try:
            return json.loads(info_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}

def pick_source_url(info: Dict, fallback: Optional[str]) -> Optional[str]:
    return info.get("webpage_url") or info.get("original_url") or info.get("url") or fallback

def pick_title(info: Dict, fallback: str) -> str:
    return info.get("title") or info.get("fulltitle") or fallback

def pick_date(info: Dict, fspath: Path) -> Optional[str]:
    """
    Prefer upload_date (YYYYMMDD) from yt-dlp info; else file mtime (date).
    """
    up = info.get("upload_date")
    if up and isinstance(up, str) and len(up) == 8 and up.isdigit():
        return f"{up[0:4]}-{up[4:6]}-{up[6:8]}"
    try:
        return datetime.fromtimestamp(fspath.stat().st_mtime).date().isoformat()
    except Exception:
        return None

def chunk_words(text: str, max_words: int, overlap: int) -> List[str]:
    words = text.split()
    n = len(words)
    if n <= max_words:
        return [" ".join(words)]
    chunks = []
    i = 0
    step = max_words - overlap if max_words > overlap else max_words
    while i < n:
        j = min(i + max_words, n)
        chunks.append(" ".join(words[i:j]))
        if j == n:
            break
        i += step
    return chunks

def main():
    ap = argparse.ArgumentParser(description="Create ready_for_embedding_<slug>.jsonl from SRT + info.json.")
    ap.add_argument("--pastor", required=True, help="Pastor slug, e.g., adeyemi")
    ap.add_argument("--tools_dir", default="tools")
    ap.add_argument("--max_words", type=int, default=350)
    ap.add_argument("--overlap_words", type=int, default=60)
    args = ap.parse_args()

    subs_dir = Path(args.tools_dir) / "subtitles" / args.pastor
    out_path = Path(args.tools_dir) / f"ready_for_embedding_{args.pastor}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not subs_dir.exists():
        print(f"[ERR] Subtitles dir not found: {subs_dir}")
        return

    count_files = 0
    count_chunks = 0
    with out_path.open("w", encoding="utf-8") as outf:
        for srt in sorted(subs_dir.glob("*.srt")):
            base = srt.with_suffix("")  # drop .srt
            info = load_info(base.with_suffix(".info.json"))
            source_url = pick_source_url(info, None)
            title = pick_title(info, srt.stem)
            tdate = pick_date(info, srt)

            # plain text from SRT
            text = read_srt_text(srt)
            if not text:
                print(f"[INFO] Empty SRT text, skipping: {srt.name}")
                continue

            # chunk and write
            chunks = chunk_words(text, args.max_words, args.overlap_words)
            vid = info.get("id") or srt.stem
            platform = info.get("extractor_key") or info.get("ie_key") or "local"
            for idx, chunk in enumerate(chunks):
                # chunk_id must be stable/unique
                chunk_id = f"{args.pastor}:{platform}:{vid}:{idx:04d}"
                rec = {
                    "chunk_id": chunk_id,
                    "chunk": chunk,
                    "title": title,
                    "source_url": source_url,
                    "transcription_date": tdate,
                }
                outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count_chunks += 1

            count_files += 1

    print(f"[OK] Wrote {count_chunks} chunks from {count_files} SRTs → {out_path}")

if __name__ == "__main__":
    main()
