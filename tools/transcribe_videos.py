#!/usr/bin/env python3
# transcribe_videos.py — Two-stage pipeline:
#   1) download: batch fetch audio & .info.json only
#   2) transcribe: batch Whisper over local audio → SRT (+manifest)
#
# Examples:
#   python transcribe_videos.py --list tools/Adeboye_links.txt --mode download --pastor adeboye --cookies-from-browser chrome
#   python transcribe_videos.py --mode transcribe --pastor adeboye --model base --language auto

import os
import sys
import re
import json
import time
import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Dict, List, Set, Tuple
from urllib.parse import urlsplit, urlunsplit, parse_qs, urlencode

# ----------- Paths & constants -----------
AUDIO_DIR = Path("tools/audio")
SUBTITLE_DIR = Path("tools/subtitles")
LOG_DIR = Path("tools/logs")
MANIFESTS_DIR = Path("tools/manifests")
REGISTRY_PATH = Path("tools/pastors.json")  # optional

DEFAULT_MODEL = "base"
DEFAULT_LANG = "auto"  # let Whisper auto-detect

# --- YouTube quirks/workarounds (match the working CLI) ---
YTDLP_EXTRACTOR_ARGS = "youtube:player_client=web"
YTDLP_FORMAT = "bestaudio/best"
YTDLP_NO_PART = ["--no-part", "--no-keep-fragments"]
# Optional network tweak (uncomment if your ISP causes issues):
# YTDLP_FORCE_IPV4 = True

# ASCII-only log tags (Windows-safe)
TAG_INFO = "INFO"
TAG_OK = "OK"
TAG_SKIP = "SKIP"
TAG_ERR = "ERR"
TAG_DIR = "DIR"

for p in [AUDIO_DIR, SUBTITLE_DIR, LOG_DIR, MANIFESTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# ----------- Small helpers -----------
def run(cmd: List[str], capture: bool = True) -> str:
    """Run a command; return stdout ('' if not captured)."""
    print("»", " ".join(cmd))
    res = subprocess.run(
        cmd,
        check=True,
        capture_output=capture,
        text=True,
    )
    return res.stdout.strip() if capture else ""

def load_pastor_registry(path: Path = REGISTRY_PATH) -> Dict[str, Dict[str, str]]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}

def display_name_for(slug: str, cli_name: Optional[str], registry: Dict[str, Dict[str, str]]) -> str:
    if cli_name:
        return cli_name.strip()
    record = registry.get(slug.lower(), {})
    if record.get("name"):
        return record["name"]
    return slug.replace("-", " ").title()

def safe_filename(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in " ._-()" else "_" for ch in name).strip()

def manifest_path_for(pastor_display_name: str) -> Path:
    return MANIFESTS_DIR / f"{safe_filename(pastor_display_name)}.jsonl"

def load_processed(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    return {x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}

def mark_processed(path: Path, identifier: str, cache: Set[str]):
    with path.open("a", encoding="utf-8") as f:
        f.write(identifier + "\n")
    cache.add(identifier)

def append_manifest(path: Path, rec: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

# --- URL helpers ---
YTB_ID_RE = re.compile(r"(?:v=|/)([0-9A-Za-z_-]{11})(?:\?|&|/|$)")

def _clean_yt_url(url: str) -> str:
    """
    Normalize YouTube URLs without breaking /watch?v=... links.
    - For youtube.com/watch: keep only v (and optional t), drop others (e.g., si).
    - For youtu.be/<id>: drop si if present; keep everything else.
    - For other youtube paths (/shorts, /live, /embed): just drop si.
    - Non-YouTube URLs: return unchanged.
    """
    parts = urlsplit(url)
    host = parts.netloc.lower()
    path = parts.path

    # Only tweak YouTube-family URLs
    if "youtube.com" in host:
        # Classic watch page: video id is in the query string (v=...)
        if path == "/watch":
            q = parse_qs(parts.query, keep_blank_values=True)
            keep = {}
            if "v" in q and q["v"]:
                keep["v"] = q["v"][0]
            if "t" in q and q["t"]:
                keep["t"] = q["t"][0]
            new_query = urlencode(keep)
            return urlunsplit((parts.scheme, parts.netloc, path, new_query, ""))

        # Other youtube.com paths (shorts/live/embed/channel/etc.): just drop ?si=
        q = parse_qs(parts.query, keep_blank_values=True)
        q.pop("si", None)
        # collapse to first value per key to keep URLs tidy
        new_query = urlencode({k: v[0] for k, v in q.items() if v})
        return urlunsplit((parts.scheme, parts.netloc, path, new_query, ""))

    if "youtu.be" in host:
        # Short URL: id is in the path; just drop si
        q = parse_qs(parts.query, keep_blank_values=True)
        q.pop("si", None)
        new_query = urlencode({k: v[0] for k, v in q.items() if v})
        return urlunsplit((parts.scheme, parts.netloc, path, new_query, ""))

    # Non-YouTube
    return url

def guess_platform_and_id(url: str) -> Tuple[str, str]:
    if "youtu" in url:
        m = YTB_ID_RE.search(url)
        return ("YouTube", m.group(1) if m else "unknown")
    if "vimeo" in url:
        return ("Vimeo", "unknown")
    if "facebook" in url:
        return ("Facebook", "unknown")
    return ("unknown", "unknown")

# ----------- yt-dlp / whisper helpers -----------
def preflight_info(url: str, extra_args: List[str]) -> Dict:
    """yt-dlp --dump-json (no download) for basic metadata. Non-fatal."""
    url = _clean_yt_url(url)
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--dump-json",
        "--skip-download",
        "--extractor-args", YTDLP_EXTRACTOR_ARGS,
    ] + extra_args + [url]
    # if 'force ipv4' is needed often, uncomment:
    # if YTDLP_FORCE_IPV4: cmd.insert(1, "--force-ipv4")
    try:
        out = run(cmd, capture=True)
    except subprocess.CalledProcessError as e:
        print(f"[{TAG_INFO}] preflight failed ({e.returncode}); will try direct download.")
        return {}
    if not out:
        return {}
    # Pick the first JSON-looking line
    for ln in out.splitlines():
        ln = ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try:
                return json.loads(ln)
            except Exception:
                break
    try:
        return json.loads(out.splitlines()[0])
    except Exception:
        return {}

def find_by_id(directory: Path, vid: str, suffix: str) -> Optional[Path]:
    candidates = [p for p in directory.glob(f"*{vid}*{suffix}") if p.is_file()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]

def yt_dlp_download(url: str, outtmpl: str, extra_args: List[str], archive_file: Path) -> None:
    """Download bestaudio (mp3), write .info.json, use archive for dedupe."""
    url = _clean_yt_url(url)
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f", YTDLP_FORMAT,
        "--extract-audio", "--audio-format", "mp3",
        "--write-info-json",
        "--restrict-filenames",
        "--download-archive", str(archive_file),
        *YTDLP_NO_PART,
        "--extractor-args", YTDLP_EXTRACTOR_ARGS,
        "-o", outtmpl,
    ] + extra_args + [url]
    # if YTDLP_FORCE_IPV4: cmd.insert(1, "--force-ipv4")
    run(cmd, capture=False)

def transcribe_whisper(audio_path: Path, out_dir: Path, model: str, language: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["whisper", str(audio_path), "--model", model, "--output_format", "srt", "--output_dir", str(out_dir)]
    if language and language.lower() != "auto":
        cmd += ["--language", language]
    run(cmd, capture=False)

# ----------- Core processing -----------
def process_url(
    url: str,
    pastor_slug: str,
    pastor_display_name: str,
    manifest_path: Path,
    processed_log_path: Path,
    archive_file: Path,
    processed: Set[str],
    cookies: Optional[Path],
    cookies_from_browser: Optional[str],
    model: str,
    language: str,
    throttle_sec: float,
    do_transcribe: bool,
):
    # Per-pastor dirs
    pastor_audio_dir = AUDIO_DIR / pastor_slug
    pastor_audio_dir.mkdir(parents=True, exist_ok=True)
    pastor_sub_dir = SUBTITLE_DIR / pastor_slug
    pastor_sub_dir.mkdir(parents=True, exist_ok=True)

    # Cookies args
    extra: List[str] = []
    if cookies:
        extra += ["--cookies", str(cookies)]
    if cookies_from_browser:
        extra += ["--cookies-from-browser", cookies_from_browser]

    # 1) PREFLIGHT (best effort; if it fails, we still try downloading)
    info = preflight_info(url, extra)
    platform = info.get("extractor_key") or info.get("ie_key")
    vid = info.get("id")
    if not platform or not vid:
        pf, pid = guess_platform_and_id(url)
        platform = platform or pf or "unknown"
        vid = vid or pid or "unknown"
    identifier = f"{platform}:{vid}"

    # If we're in transcribe stage, skip items already done
    if do_transcribe and identifier in processed:
        print(f"[{TAG_SKIP}] Already processed ({identifier}) — skipping.")
        return

    # 2) DOWNLOAD (archive prevents re-fetch)
    outtmpl = str(pastor_audio_dir / "%(extractor_key)s_%(id)s_%(title).80s.%(ext)s")
    try:
        yt_dlp_download(url, outtmpl, extra, archive_file)
    except subprocess.CalledProcessError as e:
        print(f"[{TAG_ERR}] yt-dlp failed for {url}\n{e}")
        return

    info_json_path = find_by_id(pastor_audio_dir, vid, ".info.json") if vid != "unknown" else None
    audio_path = find_by_id(pastor_audio_dir, vid, ".mp3") if vid != "unknown" else None

    # Fallback: if id unknown, pick newest files created
    if info_json_path is None:
        infos = sorted(pastor_audio_dir.glob("*.info.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if infos:
            info_json_path = infos[0]
    if audio_path is None:
        mp3s = sorted(pastor_audio_dir.glob("*.mp3"), key=lambda p: p.stat().st_mtime, reverse=True)
        if mp3s:
            audio_path = mp3s[0]

    # Ensure we have an info.json even if yt-dlp didn't emit one here
    if info_json_path is None:
        if not info.get("webpage_url"):
            info["webpage_url"] = _clean_yt_url(url)
        tmp_platform = platform or "unknown"
        tmp_vid = vid or "unknown"
        info_json_path = pastor_audio_dir / f"{tmp_platform}_{tmp_vid}.info.json"
        info_json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # If "download-only" stage, stop here.
    if not do_transcribe:
        if throttle_sec > 0:
            time.sleep(throttle_sec)
        return

    # 3) TRANSCRIBE (only if we have audio)
    if audio_path is None:
        print(f"[{TAG_INFO}] No audio found to transcribe (maybe archived earlier): {identifier}")
        if throttle_sec > 0:
            time.sleep(throttle_sec)
        return

    before = set(pastor_sub_dir.glob("*.srt"))
    try:
        transcribe_whisper(audio_path, pastor_sub_dir, model, language)
    except subprocess.CalledProcessError as e:
        print(f"[{TAG_ERR}] whisper failed for {audio_path.name}\n{e}")
        return
    after = set(pastor_sub_dir.glob("*.srt"))
    new_srts = sorted(list(after - before), key=lambda p: p.stat().st_mtime, reverse=True)
    if not new_srts:
        print(f"[{TAG_ERR}] No SRT produced for {identifier}")
        return
    srt_path = new_srts[0]

    # Copy info.json next to SRT for downstream pipeline
    dest_info = srt_path.with_suffix(".info.json")
    try:
        shutil.copy2(info_json_path, dest_info)
    except Exception:
        dest_info.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4) MANIFEST + CLEANUP + MARK
    upload_date = info.get("upload_date")  # YYYYMMDD when present
    source_url = info.get("webpage_url") or info.get("original_url") or info.get("url") or _clean_yt_url(url)
    title = info.get("title") or info.get("fulltitle") or srt_path.stem

    manifest_rec = {
        "pastor_slug": pastor_slug,
        "pastor_name": pastor_display_name,
        "platform": platform or "unknown",
        "video_id": vid or "unknown",
        "title": title,
        "source_url": source_url,
        "upload_date": upload_date,
        "srt_path": str(srt_path),
        "info_json": str(dest_info),
    }
    append_manifest(manifest_path, manifest_rec)
    print(f"[{TAG_OK}] Transcribed → {srt_path.name}")

    # Optional: remove audio to save space
    try:
        audio_path.unlink(missing_ok=True)
    except Exception:
        pass

    # mark processed for the *transcription* stage
    mark_processed(processed_log_path, identifier, processed)

    if throttle_sec > 0:
        time.sleep(throttle_sec)

def process_local_audio(
    pastor_slug: str,
    pastor_display_name: str,
    manifest_path: Path,
    processed_log_path: Path,
    processed: Set[str],
    model: str,
    language: str,
    throttle_sec: float,
):
    """
    Transcribe any leftover local MP3s in tools/audio/<slug>/.
    We emit a minimal manifest record (platform='local').
    """
    print(f"[{TAG_DIR}] Checking local audio…")
    pastor_audio_dir = AUDIO_DIR / pastor_slug
    pastor_audio_dir.mkdir(parents=True, exist_ok=True)
    pastor_sub_dir = SUBTITLE_DIR / pastor_slug
    pastor_sub_dir.mkdir(parents=True, exist_ok=True)

    for mp3 in sorted(pastor_audio_dir.glob("*.mp3")):
        identifier = f"local:{mp3.stem}"
        if identifier in processed:
            print(f"[{TAG_SKIP}] Skipping local (processed): {mp3.name}")
            continue
        before = set(pastor_sub_dir.glob("*.srt"))
        try:
            transcribe_whisper(mp3, pastor_sub_dir, model, language)
        except subprocess.CalledProcessError as e:
            print(f"[{TAG_ERR}] whisper failed for {mp3.name}\n{e}")
            continue
        after = set(pastor_sub_dir.glob("*.srt"))
        new_srts = sorted(list(after - before), key=lambda p: p.stat().st_mtime, reverse=True)
        if not new_srts:
            print(f"[{TAG_ERR}] No SRT produced for local {mp3.name}")
            continue
        srt_path = new_srts[0]

        manifest_rec = {
            "pastor_slug": pastor_slug,
            "pastor_name": pastor_display_name,
            "platform": "local",
            "video_id": mp3.stem,
            "title": mp3.stem,
            "source_url": None,
            "upload_date": None,
            "srt_path": str(srt_path),
            "info_json": None,
        }
        append_manifest(manifest_path, manifest_rec)
        print(f"[{TAG_OK}] Transcribed (local) → {srt_path.name}")

        mark_processed(processed_log_path, identifier, processed)

        try:
            mp3.unlink(missing_ok=True)
        except Exception:
            pass

        if throttle_sec > 0:
            time.sleep(throttle_sec)

# ----------- CLI -----------
def main():
    ap = argparse.ArgumentParser(description="Download &/or transcribe videos to SRT with source metadata.")
    ap.add_argument("--list", default="tools/links.txt", help="File with URLs (YouTube, Facebook, Vimeo, …)")
    ap.add_argument(
        "--mode",
        choices=["download", "transcribe", "both", "remote", "local"],  # remote/local kept as aliases
        default="both",
        help="'download' (old 'remote'): fetch audio only; 'transcribe' (old 'local'): Whisper over local MP3s; 'both': download then transcribe."
    )
    ap.add_argument("--pastor", required=True, help="Pastor slug, e.g., oyedepo | adeboye | adefarasin | ibiyeomie")
    ap.add_argument("--pastor-name", default=None, help="Display name override (else registry or Title Case)")
    ap.add_argument("--model", default=os.getenv("WHISPER_MODEL", DEFAULT_MODEL))
    ap.add_argument("--language", default=os.getenv("WHISPER_LANG", DEFAULT_LANG))
    ap.add_argument("--cookies", type=Path, default=None, help="Path to cookies.txt for yt-dlp")
    ap.add_argument("--cookies-from-browser", default=None, help="e.g., chrome, firefox")
    ap.add_argument("--throttle", type=float, default=1.5, help="Seconds to sleep between jobs")
    args = ap.parse_args()

    # Normalize legacy aliases
    mode = args.mode
    if mode == "remote":
        mode = "download"
    elif mode == "local":
        mode = "transcribe"

    # Resolve display name & per-pastor paths
    registry = load_pastor_registry()
    pastor_display = display_name_for(args.pastor, args.pastor_name, registry)
    manifest_file = manifest_path_for(pastor_display)
    processed_log = LOG_DIR / f"processed_{args.pastor}.log"
    archive_file = LOG_DIR / f"yt_archive_{args.pastor}.txt"

    processed = load_processed(processed_log)
    print(f"[{TAG_INFO}] Pastor: {pastor_display} | Manifest: {manifest_file}")
    print(f"[{TAG_INFO}] Processed log: {processed_log} | Archive: {archive_file}")
    print(f"[{TAG_INFO}] Mode: {mode}")

    if mode in ("download", "both"):
        urls = []
        list_path = Path(args.list)
        if list_path.exists():
            urls = [x.strip() for x in list_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        else:
            print(f"[{TAG_INFO}] URL list not found: {list_path} — skipping download stage.")
        for url in urls:
            try:
                process_url(
                    url=url,
                    pastor_slug=args.pastor,
                    pastor_display_name=pastor_display,
                    manifest_path=manifest_file,
                    processed_log_path=processed_log,
                    archive_file=archive_file,
                    processed=processed,
                    cookies=args.cookies,
                    cookies_from_browser=args.cookies_from_browser,
                    model=args.model,
                    language=args.language,
                    throttle_sec=args.throttle,
                    do_transcribe=(mode == "both"),  # if 'both', download then immediately transcribe
                )
            except subprocess.CalledProcessError as e:
                print(f"[{TAG_ERR}] yt-dlp/whisper failed for {url}\n{e}")
            except Exception as e:
                print(f"[{TAG_ERR}] Error for {url}\n{e}")

    if mode in ("transcribe",):
        try:
            process_local_audio(
                pastor_slug=args.pastor,
                pastor_display_name=pastor_display,
                manifest_path=manifest_file,
                processed_log_path=processed_log,
                processed=processed,
                model=args.model,
                language=args.language,
                throttle_sec=args.throttle,
            )
        except Exception as e:
            print(f"[{TAG_ERR}] Local processing error\n{e}")

if __name__ == "__main__":
    # Make stdout/stderr UTF-8 if possible (helps when reading/writing JSON with non-ASCII)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
