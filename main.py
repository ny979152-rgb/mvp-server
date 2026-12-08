from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "media"
EXPORTS = ROOT / "exports"
MEDIA.mkdir(exist_ok=True)
EXPORTS.mkdir(exist_ok=True)
MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "2048"))

app = FastAPI(title="OpenClip Editor", version="3.0.0")
app.mount("/static", StaticFiles(directory=str(ROOT / "app" / "static")), name="static")

# In-memory job state is sufficient for this single-user local starter app.
state: dict[str, Any] = {"source": None, "transcript": [], "moments": [], "video_id": None}


class Moment(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    title: str = "Short clip"
    caption_text: str | None = None


class ExportRequest(BaseModel):
    moments: list[Moment]
    add_sound: bool = True
    caption_size: int = Field(default=58, ge=28, le=90)


def run(cmd: list[str], timeout: int = 7200) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "Command failed")[-3500:]
        raise HTTPException(status_code=500, detail=detail)
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Processing timed out. Try a shorter source video.")


def ffprobe_duration(path: Path) -> float:
    p = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)])
    try:
        return float(p.stdout.strip())
    except ValueError:
        raise HTTPException(status_code=400, detail="Could not read the video duration.")


def safe_name(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-")
    return value[:48] or "short"


def download_youtube(url: str, target: Path) -> Path:
    if not re.match(r"^https?://(www\.)?(youtube\.com|youtu\.be)/", url.strip()):
        raise HTTPException(status_code=400, detail="Please enter a valid YouTube video URL.")
    out = target / "source.%(ext)s"
    run(["yt-dlp", "--no-playlist", "--restrict-filenames", "-f", "bv*[height<=1080]+ba/b[height<=1080]/b", "--merge-output-format", "mp4", "-o", str(out), url], timeout=7200)
    candidates = sorted(target.glob("source.*"), key=lambda p: p.stat().st_size, reverse=True)
    candidates = [p for p in candidates if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
    if not candidates:
        raise HTTPException(status_code=500, detail="The source could not be downloaded. It may be private, restricted, or unavailable.")
    return candidates[0]


def transcribe(path: Path) -> list[dict[str, Any]]:
    try:
        from faster_whisper import WhisperModel
    except Exception:
        raise HTTPException(status_code=500, detail="Speech recognition is not installed. Rebuild the app with Docker or install requirements.txt.")
    try:
        model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
        segments, _info = model.transcribe(str(path), vad_filter=True, word_timestamps=False)
        rows = []
        for seg in segments:
            text = (seg.text or "").strip()
            if text:
                rows.append({"start": float(seg.start), "end": float(seg.end), "text": text})
        return rows
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}")


HOOK_WORDS = {
    "secret": 4, "shocking": 4, "never": 2, "truth": 3, "because": 2,
    "mistake": 3, "why": 2, "how": 1, "imagine": 2, "nobody": 3,
    "everyone": 2, "wait": 2, "actually": 2, "problem": 2, "danger": 2,
    "finally": 2, "but": 1, "until": 2, "revealed": 4, "impossible": 3,
}


def score_moments(transcript: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    if not transcript:
        return []
    # Score sliding groups of transcript segments. Prefer 22-48 second windows.
    candidates: list[dict[str, Any]] = []
    for i, seg in enumerate(transcript):
        start = max(0.0, seg["start"] - 1.0)
        for target_len in (28, 36, 44):
            end = min(duration, start + target_len)
            if end - start < 14:
                continue
            chosen = [s for s in transcript if s["start"] < end and s["end"] > start]
            if not chosen:
                continue
            text = " ".join(s["text"] for s in chosen)
            words = re.findall(r"[a-zA-Z']+", text.lower())
            if len(words) < 22:
                continue
            hook_score = sum(HOOK_WORDS.get(w, 0) for w in words)
            question_score = text.count("?") * 2
            exclaim_score = text.count("!")
            density = min(len(words) / max(end - start, 1), 3.0)
            # Slight preference for a strong opening phrase and a complete-ish ending.
            opening = " ".join(s["text"] for s in chosen[:2]).lower()
            opening_score = sum(HOOK_WORDS.get(w, 0) for w in re.findall(r"[a-z']+", opening))
            score = hook_score + question_score + exclaim_score + density * 5 + opening_score
            candidates.append({"start": round(start, 2), "end": round(end, 2), "score": round(score, 2), "title": text[:100] + ("…" if len(text) > 100 else ""), "caption_text": text})
    candidates.sort(key=lambda x: x["score"], reverse=True)
    picked: list[dict[str, Any]] = []
    for item in candidates:
        # Keep suggestions distinct so the five picks do not repeat the same passage.
        if all(item["end"] <= p["start"] + 5 or item["start"] >= p["end"] - 5 for p in picked):
            picked.append(item)
        if len(picked) == 12:
            break
    return picked


def ass_time(seconds: float) -> str:
    cs = int(round(seconds * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, centi = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{centi:02d}"


def escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", " ")


def make_ass(segments: list[dict[str, Any]], clip_start: float, clip_end: float, output: Path, font_size: int) -> None:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{font_size},&H00FFFFFF,&H0000FFFF,&H00101010,&H99000000,1,0,0,0,100,100,0,0,1,5,2,2,90,90,300,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for seg in segments:
        start = max(seg["start"], clip_start)
        end = min(seg["end"], clip_end)
        if end <= start:
            continue
        # Short, readable chunks; split long recognized segments into ~6-word captions.
        words = (seg["text"] or "").split()
        if not words:
            continue
        chunks = [words[i:i+6] for i in range(0, len(words), 6)]
        span = (end - start) / len(chunks)
        for idx, chunk in enumerate(chunks):
            a = start + idx * span - clip_start
            b = start + (idx + 1) * span - clip_start
            caption = escape_ass(" ".join(chunk).upper())
            lines.append(f"Dialogue: 0,{ass_time(a)},{ass_time(max(a+0.15,b))},Default,,0,0,0,,{caption}\n")
    output.write_text("".join(lines), encoding="utf-8")


def make_whoosh(path: Path) -> None:
    # Small original synthetic transition sound, generated locally (no stock audio dependency).
    run(["ffmpeg", "-y", "-f", "lavfi", "-i", "anoisesrc=color=pink:duration=0.65:amplitude=0.18", "-af", "highpass=f=500,lowpass=f=5000,afade=t=in:st=0:d=0.08,afade=t=out:st=0.25:d=0.4,volume=0.35", "-ac", "2", str(path)])


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status():
    return {"ready": bool(state.get("source")), "source": state.get("source"), "moments": state.get("moments", [])}


@app.post("/api/import-url")
def import_url(url: str = Form(...)):
    job = uuid.uuid4().hex[:10]
    folder = MEDIA / job
    folder.mkdir(parents=True, exist_ok=True)
    path = download_youtube(url.strip(), folder)
    duration = ffprobe_duration(path)
    state.update({"source": str(path), "transcript": [], "moments": [], "video_id": job, "duration": duration})
    return {"ok": True, "duration": duration, "filename": path.name, "message": "Video imported. Run analysis to find highlights."}


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(status_code=400, detail="Upload an MP4, MOV, MKV, or WebM video.")
    job = uuid.uuid4().hex[:10]
    folder = MEDIA / job
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"source{suffix}"
    size = 0
    with path.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"Upload exceeds {MAX_UPLOAD_MB} MB.")
            out.write(chunk)
    duration = ffprobe_duration(path)
    state.update({"source": str(path), "transcript": [], "moments": [], "video_id": job, "duration": duration})
    return {"ok": True, "duration": duration, "filename": path.name, "message": "Video uploaded. Run analysis to find highlights."}


@app.post("/api/analyze")
def analyze():
    if not state.get("source") or not Path(state["source"]).exists():
        raise HTTPException(status_code=400, detail="Import or upload a video first.")
    transcript = transcribe(Path(state["source"]))
    moments = score_moments(transcript, float(state.get("duration") or ffprobe_duration(Path(state["source"]))))
    state["transcript"] = transcript
    state["moments"] = moments
    return {"ok": True, "transcript_segments": len(transcript), "moments": moments, "message": "Analysis complete. Review and select up to five moments."}


@app.post("/api/export")
def export_clips(payload: ExportRequest):
    source = Path(state.get("source") or "")
    if not source.exists():
        raise HTTPException(status_code=400, detail="Import a video and analyze it first.")
    if not payload.moments or len(payload.moments) > 5:
        raise HTTPException(status_code=400, detail="Choose between one and five clips.")
    duration = ffprobe_duration(source)
    folder = EXPORTS / (state.get("video_id") or uuid.uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=True)
    whoosh = folder / "intro-whoosh.wav"
    if payload.add_sound:
        make_whoosh(whoosh)
    results = []
    for index, moment in enumerate(payload.moments, 1):
        start = max(0.0, min(moment.start, duration - 1))
        end = max(start + 1.0, min(moment.end, duration))
        if end - start > 90:
            raise HTTPException(status_code=400, detail="Keep each Short at 90 seconds or less.")
        ass = folder / f"captions-{index}.ass"
        make_ass(state.get("transcript", []), start, end, ass, payload.caption_size)
        output = folder / f"short-{index:02d}.mp4"
        # Center-crop to vertical 9:16, scale to 1080x1920, burn captions.
        ass_path = ass.as_posix().replace(":", "\\:")
        video_filter = f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,ass={ass_path}"
        if payload.add_sound:
            probe = run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", str(source)])
            if probe.stdout.strip():
                audio_chain = "[0:a]aresample=async=1[a0];[a0][1:a]amix=inputs=2:duration=first:dropout_transition=0.2[a]"
            else:
                audio_chain = f"[1:a]apad,atrim=duration={end-start}[a]"
            cmd = ["ffmpeg", "-y", "-ss", str(start), "-i", str(source), "-i", str(whoosh), "-t", str(end-start), "-filter_complex", f"[0:v]{video_filter}[v];{audio_chain}", "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(output)]
        else:
            cmd = ["ffmpeg", "-y", "-ss", str(start), "-i", str(source), "-t", str(end-start), "-vf", video_filter, "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(output)]
        run(cmd, timeout=3600)
        results.append({"number": index, "title": moment.title or f"Short {index}", "start": start, "end": end, "url": f"/exports/{folder.name}/{output.name}"})
    return {"ok": True, "clips": results}


@app.get("/exports/{folder}/{filename}")
def get_export(folder: str, filename: str):
    path = (EXPORTS / folder / filename).resolve()
    if EXPORTS.resolve() not in path.parents or not path.exists() or path.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Export not found.")
    return FileResponse(path, media_type="video/mp4", filename=path.name)
