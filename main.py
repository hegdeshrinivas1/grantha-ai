"""grantha-ai — FastAPI backend powered by Sarvam AI.

Integrates three Sarvam AI products:
1. Chat Completions (`sarvam-105b-conversations`) for 1-click micro-chapters,
   5-bullet summaries, active-recall flashcards, MCQ quizzes, and chapter chat.
2. Translate (`mayura:v1`) for 10 Indian languages + English with style modes.
3. Text-to-Speech (`bulbul:v3`) for commute-friendly spoken chapters, summaries, & cards.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader
from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

load_dotenv(BASE_DIR / ".env")

CHAT_MODEL = "sarvam-105b-conversations"
TRANSLATE_MODEL = "mayura:v1"
TTS_MODEL = "bulbul:v3"
STT_MODEL = "saaras:v4"

MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_AUDIO_BYTES = 6 * 1024 * 1024  # 6 MB (plenty for 28s REST audio)
MAX_ANALYSIS_CHARS = 16000
MAX_CHAT_CONTEXT_CHARS = 14000
MAX_TRANSLATE_CHUNK = 900  # mayura:v1 limit is 1000 chars
MAX_TRANSLATE_READING_CHARS = 4500  # keep full-chapter translation crisp & fast
MAX_TTS_CHUNK = 2200  # bulbul:v3 REST limit is 2500 chars

LANGUAGES: dict[str, dict[str, str]] = {
    "en-IN": {"name": "English", "native": "English", "short": "EN"},
    "hi-IN": {"name": "Hindi", "native": "हिन्दी", "short": "HI"},
    "kn-IN": {"name": "Kannada", "native": "ಕನ್ನಡ", "short": "KN"},
    "ta-IN": {"name": "Tamil", "native": "தமிழ்", "short": "TA"},
    "te-IN": {"name": "Telugu", "native": "తెలుగు", "short": "TE"},
    "ml-IN": {"name": "Malayalam", "native": "മലയാളം", "short": "ML"},
    "bn-IN": {"name": "Bengali", "native": "বাংলা", "short": "BN"},
    "mr-IN": {"name": "Marathi", "native": "मराठी", "short": "MR"},
    "gu-IN": {"name": "Gujarati", "native": "ગુજરાતી", "short": "GU"},
    "pa-IN": {"name": "Punjabi", "native": "ਪੰਜਾਬੀ", "short": "PA"},
    "od-IN": {"name": "Odia", "native": "ଓଡ଼ିଆ", "short": "OD"},
}

SPEAKERS: list[dict[str, str]] = [
    {"id": "shubh", "label": "Shubh (Warm)"},
    {"id": "ritu", "label": "Ritu (Clear)"},
    {"id": "priya", "label": "Priya (Calm)"},
    {"id": "aditya", "label": "Aditya (Deep)"},
    {"id": "kavya", "label": "Kavya (Bright)"},
    {"id": "roopa", "label": "Roopa (Story)"},
    {"id": "rahul", "label": "Rahul (Steady)"},
    {"id": "pooja", "label": "Pooja (Gentle)"},
]
VALID_SPEAKER_IDS = {s["id"] for s in SPEAKERS}
SPEAKER_NAMES = {s["id"]: s["id"].capitalize() for s in SPEAKERS}
PODCAST_SAMPLE_RATE = 22050

app = FastAPI(
    title="grantha-ai",
    description="Multilingual AI reading & active-recall companion powered by Sarvam AI",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_client: SarvamAI | None = None
_client_key_fingerprint: str | None = None


def get_sarvam_client() -> SarvamAI:
    """Return a cached SarvamAI client initialized from SARVAM_API_KEY."""
    global _client, _client_key_fingerprint
    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="SARVAM_API_KEY is not configured on the server. Add it to your .env file or environment variables.",
        )
    fingerprint = f"{len(api_key)}:{hash(api_key)}"
    if _client is None or _client_key_fingerprint != fingerprint:
        _client = SarvamAI(api_subscription_key=api_key, timeout=60.0)
        _client_key_fingerprint = fingerprint
    return _client


def handle_sarvam_error(exc: Exception, action: str) -> HTTPException:
    """Convert Sarvam SDK or unexpected errors into safe, actionable HTTP errors."""
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, ApiError):
        status = getattr(exc, "status_code", None)
        body = getattr(exc, "body", None)
        message = ""
        if isinstance(body, dict):
            err_obj = body.get("error")
            if isinstance(err_obj, dict):
                message = str(err_obj.get("message") or "")
            else:
                message = str(body.get("message") or body.get("detail") or "")
        elif isinstance(body, str):
            message = body[:240]
        if status == 401:
            return HTTPException(status_code=401, detail="Sarvam API authentication failed. Check SARVAM_API_KEY.")
        if status == 429:
            return HTTPException(status_code=429, detail="Sarvam API rate limit reached. Please wait a moment and retry.")
        safe_msg = message.strip() or f"Upstream Sarvam API error while trying to {action}."
        return HTTPException(status_code=502, detail=safe_msg)
    return HTTPException(status_code=502, detail=f"Failed to {action}. Please try again.")


def estimate_read_minutes(text: str) -> int:
    """Estimate reading duration in minutes at ~190 wpm (minimum 1 min)."""
    words = len((text or "").split())
    return max(1, math.ceil(words / 190))


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split text into chunks at most max_chars long, preferring paragraph/sentence breaks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    paragraphs = re.split(r"\n+", cleaned)
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        candidate = f"{current}\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue

        flush()
        if len(para) <= max_chars:
            current = para
            continue

        sentences = re.split(r"(?<=[.!?।॥])\s+", para)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            cand_s = f"{current} {sent}".strip() if current else sent
            if len(cand_s) <= max_chars:
                current = cand_s
                continue
            flush()
            if len(sent) <= max_chars:
                current = sent
            else:
                words = sent.split()
                for word in words:
                    if len(word) > max_chars:
                        flush()
                        for i in range(0, len(word), max_chars):
                            chunks.append(word[i : i + max_chars])
                        continue
                    cand_w = f"{current} {word}".strip() if current else word
                    if len(cand_w) <= max_chars:
                        current = cand_w
                    else:
                        flush()
                        current = word
    flush()
    return chunks


def extract_json_object(raw: str) -> dict:
    """Parse a JSON object from LLM text, tolerating markdown code fences."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty response from model.")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Model response did not contain valid JSON.")
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from model.")
    return data


def clean_for_speech(text: str) -> str:
    """Remove markdown symbols so Bulbul reads prose cleanly."""
    cleaned = re.sub(r"[*_`#>]+", "", text)
    cleaned = re.sub(r"^\s*[-•]\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n+", ". ", cleaned)
    cleaned = re.sub(r"\.\s*\.", ".", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def extract_pdf_text(file_bytes: bytes) -> tuple[str, int]:
    """Extract plain text and page count from uploaded PDF bytes."""
    if not file_bytes:
        raise HTTPException(status_code=400, detail="The uploaded PDF file is empty.")
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this PDF file. It may be corrupted or invalid.")

    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
            if unlocked == 0:
                raise HTTPException(status_code=400, detail="This PDF is password-protected. Please upload an unlocked PDF.")
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(status_code=400, detail="This PDF is password-protected. Please upload an unlocked PDF.")

    pages_text: list[str] = []
    for page in reader.pages:
        try:
            content = page.extract_text() or ""
        except Exception:
            content = ""
        if content.strip():
            pages_text.append(content.strip())

    combined = "\n\n".join(pages_text).strip()
    if not combined:
        raise HTTPException(
            status_code=400,
            detail="No selectable text was found in this PDF. It may be scanned images — please paste text instead.",
        )
    return combined, len(reader.pages)


def translate_single(
    client: SarvamAI,
    text: str,
    source_language_code: str,
    target_language_code: str,
    mode: str,
) -> str:
    """Translate a single string via mayura:v1, chunking safely if >900 chars."""
    stripped = (text or "").strip()
    if not stripped:
        return ""
    if source_language_code == target_language_code:
        return stripped
    # Preserve paragraph breaks for multi-paragraph readings.
    if "\n\n" in stripped:
        paragraphs = [p.strip() for p in stripped.split("\n\n") if p.strip()]
        translated_paras: list[str] = []
        for para in paragraphs:
            parts = []
            for chunk in chunk_text(para, MAX_TRANSLATE_CHUNK):
                res = client.text.translate(
                    input=chunk,
                    source_language_code=source_language_code,
                    target_language_code=target_language_code,
                    model=TRANSLATE_MODEL,
                    mode=mode,
                )
                parts.append(res.translated_text.strip())
            translated_paras.append(" ".join(parts))
        return "\n\n".join(translated_paras)

    chunks = chunk_text(stripped, MAX_TRANSLATE_CHUNK)
    translated_parts: list[str] = []
    for part in chunks:
        res = client.text.translate(
            input=part,
            source_language_code=source_language_code,
            target_language_code=target_language_code,
            model=TRANSLATE_MODEL,
            mode=mode,
        )
        translated_parts.append(res.translated_text.strip())
    return " ".join(translated_parts)


def parse_flashcards(raw_cards: object) -> list[Flashcard]:
    flashcards: list[Flashcard] = []
    if not isinstance(raw_cards, list):
        return flashcards
    for item in raw_cards:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question") or "").strip()
        a = str(item.get("answer") or "").strip()
        h = str(item.get("hint") or "").strip()
        if q and a:
            flashcards.append(Flashcard(question=q, answer=a, hint=h))
        if len(flashcards) == 5:
            break
    return flashcards


def parse_next_reads(raw_reads: object) -> list[NextRead]:
    out: list[NextRead] = []
    if not isinstance(raw_reads, list):
        return out
    for item in raw_reads:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        hook = str(item.get("hook") or "").strip()
        if title:
            out.append(NextRead(title=title[:120], hook=hook[:140]))
        if len(out) == 3:
            break
    return out


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------


class Flashcard(BaseModel):
    question: str
    answer: str
    hint: str = ""


class NextRead(BaseModel):
    title: str
    hook: str = ""


class AnalyzeRequest(BaseModel):
    title: str = Field(default="", max_length=200)
    text: str = Field(..., min_length=40, max_length=120000)


class AnalyzeResponse(BaseModel):
    title: str
    author_or_context: str = ""
    key_concept: str
    golden_quote: str
    summary: list[str]
    flashcards: list[Flashcard]
    next_reads: list[NextRead] = Field(default_factory=list)
    read_time_minutes: int = 1
    truncated: bool
    original_char_count: int
    used_char_count: int


class DiscoverRequest(BaseModel):
    book_title: str = Field(..., min_length=2, max_length=180)
    focus_topic: str = Field(default="", max_length=160)


class DiscoverResponse(BaseModel):
    title: str
    author_or_context: str
    reading_text: str
    key_concept: str
    golden_quote: str
    summary: list[str]
    flashcards: list[Flashcard]
    next_reads: list[NextRead] = Field(default_factory=list)
    read_time_minutes: int = 3


class QuizQuestion(BaseModel):
    question: str
    options: list[str]
    correct_index: int
    explanation: str


class QuizRequest(BaseModel):
    title: str = Field(default="", max_length=200)
    text: str = Field(..., min_length=40, max_length=120000)
    language_code: str = Field(default="en-IN")


class QuizResponse(BaseModel):
    questions: list[QuizQuestion]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    title: str = Field(default="", max_length=200)
    text: str = Field(..., min_length=10, max_length=120000)
    summary: list[str] = Field(default_factory=list)
    messages: list[ChatMessage] = Field(..., min_length=1)
    language_code: str = Field(default="en-IN")


class ChatResponse(BaseModel):
    reply: str


class TranslateRequest(BaseModel):
    target_language_code: str
    source_language_code: str = "auto"
    mode: Literal["formal", "modern-colloquial", "classic-colloquial", "code-mixed"] = "formal"
    title: str = ""
    key_concept: str = ""
    golden_quote: str = ""
    reading_text: str = ""
    summary: list[str] = Field(default_factory=list)
    flashcards: list[Flashcard] = Field(default_factory=list)


class TranslateResponse(BaseModel):
    language_code: str
    mode: str
    title: str
    key_concept: str
    golden_quote: str
    reading_text: str
    summary: list[str]
    flashcards: list[Flashcard]


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    language_code: str = Field(default="en-IN")
    speaker: str = Field(default="shubh")
    pace: float = Field(default=1.0, ge=0.5, le=2.0)


class PodcastRequest(BaseModel):
    title: str = Field(default="", max_length=200)
    text: str = Field(..., min_length=40, max_length=120000)
    summary: list[str] = Field(default_factory=list)
    language_code: str = Field(default="en-IN")
    host_a_speaker: str = Field(default="shubh")
    host_b_speaker: str = Field(default="priya")
    pace: float = Field(default=1.0, ge=0.75, le=1.5)


class PodcastHost(BaseModel):
    id: str
    name: str
    role: str


class PodcastTurn(BaseModel):
    index: int
    host: Literal["A", "B"]
    name: str
    speaker_id: str
    text: str
    audio_base64: str


class PodcastResponse(BaseModel):
    episode_title: str
    tagline: str
    language_code: str
    host_a: PodcastHost
    host_b: PodcastHost
    turns: list[PodcastTurn]


class FeynmanRequest(BaseModel):
    title: str = Field(default="", max_length=200)
    text: str = Field(..., min_length=40, max_length=120000)
    summary: list[str] = Field(default_factory=list)
    explanation: str = Field(..., min_length=8, max_length=4000)
    language_code: str = Field(default="en-IN")


class FeynmanResponse(BaseModel):
    score: int
    verdict: str
    nailed: list[str]
    missed: list[str]
    followup_question: str
    simple_version: str
    language_code: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend file static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "app": "grantha-ai",
        "api_key_configured": bool(os.getenv("SARVAM_API_KEY", "").strip()),
        "models": {
            "chat": CHAT_MODEL,
            "translate": TRANSLATE_MODEL,
            "tts": TTS_MODEL,
            "stt": STT_MODEL,
        },
        "languages": [
            {"code": code, **meta} for code, meta in LANGUAGES.items()
        ],
        "speakers": SPEAKERS,
    }


@app.post("/api/extract-pdf")
async def extract_pdf(file: UploadFile = File(...)) -> dict:
    filename = file.filename or "Uploaded Chapter.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")

    content = await file.read()
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF file exceeds the 10 MB limit.")

    extracted, pages = extract_pdf_text(content)
    truncated = len(extracted) > MAX_ANALYSIS_CHARS
    suggested_title = Path(filename).stem.replace("_", " ").replace("-", " ").strip()[:120] or "Uploaded Chapter"

    return {
        "title": suggested_title,
        "text": extracted,
        "pages": pages,
        "char_count": len(extracted),
        "read_time_minutes": estimate_read_minutes(extracted),
        "truncated": truncated,
        "max_analysis_chars": MAX_ANALYSIS_CHARS,
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze_chapter(payload: AnalyzeRequest) -> AnalyzeResponse:
    client = get_sarvam_client()
    raw_text = payload.text.strip()
    original_len = len(raw_text)
    if original_len < 40:
        raise HTTPException(status_code=400, detail="Please provide at least a short paragraph (40+ characters).")

    truncated = original_len > MAX_ANALYSIS_CHARS
    passage = raw_text[:MAX_ANALYSIS_CHARS]
    title_hint = payload.title.strip()

    system_prompt = (
        "You are grantha-ai, a warm, brilliant reading mentor who makes people fall in love with books. "
        "Analyze the reader's passage and respond with STRICT JSON ONLY (no markdown, no commentary) "
        "matching this exact schema:\n"
        "{\n"
        '  "title": "Concise 3-7 word chapter title (keep user title if provided)",\n'
        '  "key_concept": "One crisp memorable sentence capturing the central thesis or mental model.",\n'
        '  "golden_quote": "One vivid, highlight-worthy sentence grounded in the passage (under 24 words).",\n'
        '  "summary": ["Bullet 1", "Bullet 2", "Bullet 3", "Bullet 4", "Bullet 5"],\n'
        '  "flashcards": [\n'
        '    {"question": "Active-recall question testing understanding or application", "answer": "Clear, concise answer grounded in the text (1-2 sentences)", "hint": "Brief 3-7 word memory cue"}\n'
        "  ],\n"
        '  "next_reads": [\n'
        '    {"title": "Related well-known book title", "hook": "One short line (under 12 words) on why to read it next"}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Generate EXACTLY 5 sharp, memorable summary bullets (each under 28 words).\n"
        "- Generate EXACTLY 5 active-recall flashcards testing comprehension, cause-effect, or application.\n"
        "- Generate 3 real, well-known follow-up book recommendations in next_reads.\n"
        "- Ground thesis, golden_quote, summary, and flashcards strictly in the provided passage.\n"
        "- Write in clear, natural English so translation into Indian languages works cleanly."
    )

    user_prompt = (
        f"Chapter title (if given): {title_hint or 'Infer a crisp title'}\n\n"
        f"Passage:\n\"\"\"\n{passage}\n\"\"\""
    )

    try:
        response = client.chat.completions(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.35,
            max_tokens=1900,
        )
        content = response.choices[0].message.content or ""
        data = extract_json_object(content)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"The model returned an unexpected format ({exc}). Please try again.",
        )
    except Exception as exc:
        raise handle_sarvam_error(exc, "analyze the chapter")

    summary = [str(item).strip() for item in (data.get("summary") or []) if str(item).strip()][:5]
    flashcards = parse_flashcards(data.get("flashcards"))
    if not summary or not flashcards:
        raise HTTPException(
            status_code=502,
            detail="Could not extract a complete summary and flashcards. Please try again with a clearer passage.",
        )

    final_title = title_hint or str(data.get("title") or "Untitled Chapter").strip()
    key_concept = str(data.get("key_concept") or summary[0]).strip()
    golden_quote = str(data.get("golden_quote") or key_concept).strip().strip('"“”')

    return AnalyzeResponse(
        title=final_title[:160],
        author_or_context="From your reading",
        key_concept=key_concept,
        golden_quote=golden_quote,
        summary=summary,
        flashcards=flashcards,
        next_reads=parse_next_reads(data.get("next_reads")),
        read_time_minutes=estimate_read_minutes(raw_text),
        truncated=truncated,
        original_char_count=original_len,
        used_char_count=len(passage),
    )


@app.post("/api/discover", response_model=DiscoverResponse)
def discover_book(payload: DiscoverRequest) -> DiscoverResponse:
    """Create a joyful, original 2-3 minute micro-chapter for any book or topic."""
    client = get_sarvam_client()
    book_title = payload.book_title.strip()
    focus = payload.focus_topic.strip()

    system_prompt = (
        "You are grantha-ai, an inspiring literary guide that makes reading feel effortless and addictive. "
        "Write an ORIGINAL, vivid, deeply engaging 2-3 minute micro-chapter explaining the core ideas of the "
        "requested book or topic in your own words (never reproduce copyrighted passages verbatim). "
        "Respond with STRICT JSON ONLY (no markdown, no commentary) matching this exact schema:\n"
        "{\n"
        '  "title": "Exact Book Title — Memorable Subtitle",\n'
        '  "author_or_context": "Author Name (or Topic domain)",\n'
        '  "reading_text": "4 crisp, warm, story-driven paragraphs separated by \\n\\n (~320-400 words total). Make it a joy to read with concrete examples and a memorable closing line.",\n'
        '  "key_concept": "One crisp memorable sentence capturing the central thesis.",\n'
        '  "golden_quote": "One original, highlight-worthy takeaway line (under 22 words).",\n'
        '  "summary": ["Bullet 1", "Bullet 2", "Bullet 3", "Bullet 4", "Bullet 5"],\n'
        '  "flashcards": [\n'
        '    {"question": "Active-recall question", "answer": "Concise 1-2 sentence answer", "hint": "Brief 3-7 word cue"}\n'
        "  ],\n"
        '  "next_reads": [\n'
        '    {"title": "Real related book title", "hook": "Under 12 words on why to read it next"}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Make reading_text genuinely captivating, clear, and accessible.\n"
        "- Generate EXACTLY 5 summary bullets, EXACTLY 5 flashcards, and 3 next_reads.\n"
        "- Use clear English so translation into 10 Indian languages stays crisp and accurate."
    )

    user_prompt = f"Book or topic: {book_title}" + (f"\nFocus angle: {focus}" if focus else "")

    try:
        response = client.chat.completions(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.5,
            max_tokens=2600,
        )
        content = response.choices[0].message.content or ""
        data = extract_json_object(content)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"The model returned an unexpected format ({exc}). Please try again.",
        )
    except Exception as exc:
        raise handle_sarvam_error(exc, "generate this micro-chapter")

    reading_text = str(data.get("reading_text") or "").strip()
    summary = [str(item).strip() for item in (data.get("summary") or []) if str(item).strip()][:5]
    flashcards = parse_flashcards(data.get("flashcards"))

    if not reading_text or not summary or not flashcards:
        raise HTTPException(
            status_code=502,
            detail="Could not generate a complete micro-chapter. Please try another book title or retry.",
        )

    final_title = str(data.get("title") or book_title).strip()
    author_ctx = str(data.get("author_or_context") or "Curated Micro-Chapter").strip()
    key_concept = str(data.get("key_concept") or summary[0]).strip()
    golden_quote = str(data.get("golden_quote") or key_concept).strip().strip('"“”')

    return DiscoverResponse(
        title=final_title[:160],
        author_or_context=author_ctx[:100],
        reading_text=reading_text,
        key_concept=key_concept,
        golden_quote=golden_quote,
        summary=summary,
        flashcards=flashcards,
        next_reads=parse_next_reads(data.get("next_reads")),
        read_time_minutes=estimate_read_minutes(reading_text),
    )


@app.post("/api/quiz", response_model=QuizResponse)
def generate_quiz(payload: QuizRequest) -> QuizResponse:
    """Generate a crisp 4-question multiple-choice recall quiz grounded in the chapter."""
    client = get_sarvam_client()
    lang_code = payload.language_code if payload.language_code in LANGUAGES else "en-IN"
    lang_name = LANGUAGES[lang_code]["name"]
    passage = payload.text.strip()[:MAX_CHAT_CONTEXT_CHARS]

    lang_rule = (
        f"Write every question, option, and explanation in natural {lang_name} ({lang_code})."
        if lang_code != "en-IN"
        else "Write every question, option, and explanation in crisp, clear English."
    )

    system_prompt = (
        "You are grantha-ai, creating a fun, rewarding reading quiz to lock ideas into memory. "
        "Respond with STRICT JSON ONLY matching this schema:\n"
        "{\n"
        '  "questions": [\n'
        '    {"question": "Thoughtful question", "options": ["A", "B", "C", "D"], "correct_index": 0, "explanation": "Short friendly explanation (1 sentence)"}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Generate EXACTLY 4 multiple-choice questions strictly grounded in the text.\n"
        "- Each question must have EXACTLY 4 plausible, distinct options.\n"
        "- Vary correct_index across 0, 1, 2, 3.\n"
        f"- {lang_rule}"
    )

    try:
        response = client.chat.completions(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Chapter: {payload.title}\n\nText:\n\"\"\"\n{passage}\n\"\"\""},
            ],
            response_format={"type": "json_object"},
            temperature=0.4,
            max_tokens=1400,
        )
        data = extract_json_object(response.choices[0].message.content or "")
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not parse quiz ({exc}). Please retry.")
    except Exception as exc:
        raise handle_sarvam_error(exc, "generate the quiz")

    questions: list[QuizQuestion] = []
    for item in (data.get("questions") or []):
        if not isinstance(item, dict):
            continue
        q = str(item.get("question") or "").strip()
        opts = [str(o).strip() for o in (item.get("options") or []) if str(o).strip()][:4]
        try:
            cidx = int(item.get("correct_index", 0))
        except (TypeError, ValueError):
            cidx = 0
        exp = str(item.get("explanation") or "").strip()
        if q and len(opts) == 4 and 0 <= cidx < 4:
            questions.append(QuizQuestion(question=q, options=opts, correct_index=cidx, explanation=exp))
        if len(questions) == 4:
            break

    if not questions:
        raise HTTPException(status_code=502, detail="Could not generate quiz questions. Please try again.")

    return QuizResponse(questions=questions)


@app.post("/api/chat", response_model=ChatResponse)
def chat_with_chapter(payload: ChatRequest) -> ChatResponse:
    client = get_sarvam_client()
    lang_code = payload.language_code if payload.language_code in LANGUAGES else "en-IN"
    lang_name = LANGUAGES[lang_code]["name"]

    passage = payload.text.strip()[:MAX_CHAT_CONTEXT_CHARS]
    summary_block = "\n".join(f"- {b}" for b in payload.summary[:5])

    lang_instruction = (
        f"Respond in clear, natural {lang_name} ({lang_code}) unless the user explicitly asks for another language."
        if lang_code != "en-IN"
        else "Respond in clear, concise English (or match the language the user writes in)."
    )

    system_prompt = (
        "You are grantha-ai, a warm and insightful reading companion helping the user deeply understand and enjoy a chapter. "
        "Answer questions strictly grounded in the chapter text below. "
        "If something is not covered in the passage, say so honestly and briefly connect back to what the passage does discuss. "
        "Keep answers concise (2-5 sentences or tight bullets), vivid, and memorable. "
        f"{lang_instruction}\n\n"
        f"Chapter Title: {payload.title.strip() or 'Untitled Chapter'}\n"
        + (f"Key Takeaways:\n{summary_block}\n\n" if summary_block else "\n")
        + f"Passage:\n\"\"\"\n{passage}\n\"\"\""
    )

    recent_messages = payload.messages[-12:]
    api_messages = [{"role": "system", "content": system_prompt}] + [
        {"role": m.role, "content": m.content.strip()} for m in recent_messages
    ]

    try:
        response = client.chat.completions(
            model=CHAT_MODEL,
            messages=api_messages,
            temperature=0.5,
            max_tokens=700,
        )
        reply = (response.choices[0].message.content or "").strip()
        if not reply:
            raise HTTPException(status_code=502, detail="The model returned an empty reply. Please try again.")
        return ChatResponse(reply=reply)
    except Exception as exc:
        raise handle_sarvam_error(exc, "answer your question")


@app.post("/api/translate", response_model=TranslateResponse)
def translate_study_pack(payload: TranslateRequest) -> TranslateResponse:
    target = payload.target_language_code
    if target not in LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unsupported target language code: {target}")

    source = payload.source_language_code
    if source != "auto" and source not in LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unsupported source language code: {source}")

    if source == target:
        return TranslateResponse(
            language_code=target,
            mode=payload.mode,
            title=payload.title,
            key_concept=payload.key_concept,
            golden_quote=payload.golden_quote,
            reading_text=payload.reading_text,
            summary=payload.summary,
            flashcards=payload.flashcards,
        )

    client = get_sarvam_client()

    jobs: list[tuple[str, str]] = []
    if payload.title.strip():
        jobs.append(("title", payload.title))
    if payload.key_concept.strip():
        jobs.append(("key_concept", payload.key_concept))
    if payload.golden_quote.strip():
        jobs.append(("golden_quote", payload.golden_quote))
    if payload.reading_text.strip() and len(payload.reading_text) <= MAX_TRANSLATE_READING_CHARS:
        jobs.append(("reading_text", payload.reading_text))
    for i, bullet in enumerate(payload.summary):
        jobs.append((f"summary:{i}", bullet))
    for i, card in enumerate(payload.flashcards):
        jobs.append((f"card_q:{i}", card.question))
        jobs.append((f"card_a:{i}", card.answer))
        if card.hint.strip():
            jobs.append((f"card_h:{i}", card.hint))

    if not jobs:
        return TranslateResponse(
            language_code=target,
            mode=payload.mode,
            title=payload.title,
            key_concept=payload.key_concept,
            golden_quote=payload.golden_quote,
            reading_text=payload.reading_text,
            summary=[],
            flashcards=[],
        )

    results: dict[str, str] = {}
    try:
        with ThreadPoolExecutor(max_workers=5) as executor:
            future_map = {
                key: executor.submit(translate_single, client, val, source, target, payload.mode)
                for key, val in jobs
            }
            for key, fut in future_map.items():
                results[key] = fut.result()
    except Exception as exc:
        raise handle_sarvam_error(exc, "translate content")

    translated_summary = [
        results.get(f"summary:{i}", bullet) for i, bullet in enumerate(payload.summary)
    ]
    translated_cards = [
        Flashcard(
            question=results.get(f"card_q:{i}", card.question),
            answer=results.get(f"card_a:{i}", card.answer),
            hint=results.get(f"card_h:{i}", card.hint) if card.hint.strip() else "",
        )
        for i, card in enumerate(payload.flashcards)
    ]

    return TranslateResponse(
        language_code=target,
        mode=payload.mode,
        title=results.get("title", payload.title),
        key_concept=results.get("key_concept", payload.key_concept),
        golden_quote=results.get("golden_quote", payload.golden_quote),
        reading_text=results.get("reading_text", payload.reading_text),
        summary=translated_summary,
        flashcards=translated_cards,
    )


@app.post("/api/tts")
def synthesize_speech(payload: TTSRequest) -> Response:
    client = get_sarvam_client()
    lang_code = payload.language_code if payload.language_code in LANGUAGES else "en-IN"
    speaker = payload.speaker if payload.speaker in VALID_SPEAKER_IDS else "shubh"
    pace = max(0.5, min(2.0, float(payload.pace)))

    speech_text = clean_for_speech(payload.text)
    if not speech_text:
        raise HTTPException(status_code=400, detail="No readable text provided for audio synthesis.")

    chunks = chunk_text(speech_text, MAX_TTS_CHUNK)
    audio_segments: list[bytes] = []

    try:
        for chunk in chunks:
            tts_resp = client.text_to_speech.convert(
                text=chunk,
                language_code=lang_code,
                speaker=speaker,
                pace=pace,
                model=TTS_MODEL,
                output_audio_codec="mp3",
            )
            if not tts_resp.audios:
                raise HTTPException(status_code=502, detail="Sarvam TTS returned no audio data.")
            audio_segments.append(base64.b64decode(tts_resp.audios[0]))
    except Exception as exc:
        raise handle_sarvam_error(exc, "generate audio")

    return Response(
        content=b"".join(audio_segments),
        media_type="audio/mpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Sarvam-Model": TTS_MODEL,
            "X-Sarvam-Language": lang_code,
            "X-Sarvam-Speaker": speaker,
        },
    )


def synthesize_turn_audio(
    client: SarvamAI,
    text: str,
    language_code: str,
    speaker_id: str,
    pace: float,
) -> str:
    """Synthesize a single podcast turn to base64 MP3 with consistent sample rate."""
    cleaned = clean_for_speech(text)[:MAX_TTS_CHUNK]
    tts_resp = client.text_to_speech.convert(
        text=cleaned,
        language_code=language_code,
        speaker=speaker_id,
        pace=pace,
        speech_sample_rate=PODCAST_SAMPLE_RATE,
        model=TTS_MODEL,
        output_audio_codec="mp3",
    )
    if not tts_resp.audios:
        raise RuntimeError(f"Empty TTS audio for speaker {speaker_id}")
    return tts_resp.audios[0]


@app.post("/api/podcast", response_model=PodcastResponse)
def generate_mini_podcast(payload: PodcastRequest) -> PodcastResponse:
    """Generate a lively 6-8 turn 2-voice Mini Book Podcast via 105B + Bulbul v3."""
    client = get_sarvam_client()
    lang_code = payload.language_code if payload.language_code in LANGUAGES else "en-IN"
    lang_name = LANGUAGES[lang_code]["name"]

    host_a_id = payload.host_a_speaker if payload.host_a_speaker in VALID_SPEAKER_IDS else "shubh"
    host_b_id = payload.host_b_speaker if payload.host_b_speaker in VALID_SPEAKER_IDS else "priya"
    if host_b_id == host_a_id:
        host_b_id = "priya" if host_a_id != "priya" else "shubh"

    host_a_name = SPEAKER_NAMES[host_a_id]
    host_b_name = SPEAKER_NAMES[host_b_id]
    pace = max(0.75, min(1.5, float(payload.pace)))

    passage = payload.text.strip()[:MAX_CHAT_CONTEXT_CHARS]
    summary_block = "\n".join(f"- {b}" for b in payload.summary[:5])

    lang_instruction = (
        f"Write the episode_title, tagline, and EVERY spoken turn naturally in {lang_name} ({lang_code}) "
        f"using native {lang_name} script (conversational, warm, easy to speak aloud — like a popular Indian podcast)."
        if lang_code != "en-IN"
        else "Write the episode_title, tagline, and every spoken turn in crisp, warm, natural conversational English."
    )

    system_prompt = (
        f"You are a brilliant podcast producer for grantha-ai. Write a punchy, joyful 60-to-90-second "
        f"two-host mini podcast discussing the book/chapter below.\n"
        f"- Host A ({host_a_name}): curious, energetic, asks sharp questions & reacts naturally.\n"
        f"- Host B ({host_b_name}): insightful storyteller, gives vivid analogies & practical takeaways.\n"
        "Respond with STRICT JSON ONLY matching this exact schema:\n"
        "{\n"
        '  "episode_title": "Catchy 4-7 word episode title",\n'
        '  "tagline": "One short teaser sentence (under 14 words)",\n'
        '  "turns": [\n'
        '    {"host": "A", "text": "Spoken line (1-2 crisp sentences, max 32 words)"},\n'
        '    {"host": "B", "text": "Spoken line (1-2 crisp sentences, max 35 words)"}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Write EXACTLY 8 alternating turns starting with A (A, B, A, B, A, B, A, B).\n"
        "- Keep it natural and human — no markdown, no stage directions like [laughs] or *pauses*, no speaker prefixes inside text.\n"
        "- Ground every idea faithfully in the chapter. End turn 8 with one memorable takeaway line.\n"
        f"- {lang_instruction}"
    )

    user_prompt = (
        f"Chapter Title: {payload.title.strip() or 'Untitled Chapter'}\n"
        + (f"Key Takeaways:\n{summary_block}\n\n" if summary_block else "\n")
        + f"Passage:\n\"\"\"\n{passage}\n\"\"\""
    )

    try:
        response = client.chat.completions(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.65,
            max_tokens=1600,
        )
        data = extract_json_object(response.choices[0].message.content or "")
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not generate podcast script ({exc}). Please retry.")
    except Exception as exc:
        raise handle_sarvam_error(exc, "write the podcast script")

    raw_turns = data.get("turns") or []
    cleaned_turns: list[tuple[Literal["A", "B"], str]] = []
    for item in raw_turns:
        if not isinstance(item, dict):
            continue
        raw_host = str(item.get("host") or "").strip().upper()
        host: Literal["A", "B"] = "B" if raw_host == "B" else "A"
        line = re.sub(r"\[[^\]]*\]", "", str(item.get("text") or "")).strip()
        line = re.sub(rf"^({re.escape(host_a_name)}|{re.escape(host_b_name)}|Host\s*[AB])\s*:\s*", "", line, flags=re.IGNORECASE).strip()
        if line:
            cleaned_turns.append((host, line[:380]))
        if len(cleaned_turns) == 8:
            break

    if len(cleaned_turns) < 2:
        raise HTTPException(status_code=502, detail="Podcast script came back incomplete. Please try again.")

    # Synthesize all turns concurrently using distinct Bulbul voices.
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(
                    synthesize_turn_audio,
                    client,
                    line,
                    lang_code,
                    host_a_id if host == "A" else host_b_id,
                    pace,
                )
                for host, line in cleaned_turns
            ]
            audio_list = [fut.result() for fut in futures]
    except Exception as exc:
        raise handle_sarvam_error(exc, "synthesize podcast audio")

    turns = [
        PodcastTurn(
            index=i,
            host=host,
            name=host_a_name if host == "A" else host_b_name,
            speaker_id=host_a_id if host == "A" else host_b_id,
            text=line,
            audio_base64=audio_b64,
        )
        for i, ((host, line), audio_b64) in enumerate(zip(cleaned_turns, audio_list))
    ]

    episode_title = str(data.get("episode_title") or payload.title or "grantha-ai Podcast").strip()[:140]
    tagline = str(data.get("tagline") or "Two voices unpack this chapter in 60 seconds.").strip()[:160]

    return PodcastResponse(
        episode_title=episode_title,
        tagline=tagline,
        language_code=lang_code,
        host_a=PodcastHost(id=host_a_id, name=host_a_name, role="Curiosity Host"),
        host_b=PodcastHost(id=host_b_id, name=host_b_name, role="Insight Guide"),
        turns=turns,
    )


ALLOWED_AUDIO_EXTS = {".webm", ".ogg", ".wav", ".mp3", ".m4a", ".mp4", ".opus", ".flac", ".aac"}
VALID_STT_MODES = {"transcribe", "translate", "verbatim", "translit", "codemix"}


@app.post("/api/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language_code: str = Form("unknown"),
    mode: str = Form("codemix"),
) -> dict:
    """Transcribe short voice clips (<=30s) via Sarvam Saaras v4 STT."""
    client = get_sarvam_client()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="The audio recording is empty. Please speak and try again.")
    if len(raw_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio clip exceeds the 6 MB limit. Keep recordings under 28 seconds.")

    filename = file.filename or "recording.webm"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        # Fallback cleanly if browser sent a blob without extension
        ct_base = (file.content_type or "audio/webm").split(";")[0].strip().lower()
        ext_map = {
            "audio/webm": ".webm",
            "audio/mp4": ".mp4",
            "audio/ogg": ".ogg",
            "audio/wav": ".wav",
            "audio/mpeg": ".mp3",
            "audio/aac": ".aac",
        }
        ext = ext_map.get(ct_base, ".webm")
        filename = f"recording{ext}"

    clean_mime = (file.content_type or "").split(";")[0].strip().lower()
    if not clean_mime or not clean_mime.startswith("audio/"):
        mime_map = {
            ".webm": "audio/webm",
            ".ogg": "audio/ogg",
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
            ".mp4": "audio/mp4",
            ".opus": "audio/ogg",
            ".flac": "audio/flac",
            ".aac": "audio/aac",
        }
        clean_mime = mime_map.get(ext, "audio/webm")

    safe_lang = language_code if (language_code == "unknown" or language_code in LANGUAGES) else "unknown"
    safe_mode = mode if mode in VALID_STT_MODES else "codemix"

    try:
        resp = client.speech_to_text.transcribe(
            file=(filename, raw_bytes, clean_mime),
            model=STT_MODEL,
            mode=safe_mode,
            language_code=safe_lang,
        )
        transcript = (resp.transcript or "").strip()
        if not transcript:
            raise HTTPException(status_code=400, detail="Couldn't catch any clear speech. Please try speaking closer to the mic.")
        return {
            "transcript": transcript,
            "language_code": getattr(resp, "language_code", None) or safe_lang,
            "model": STT_MODEL,
        }
    except Exception as exc:
        raise handle_sarvam_error(exc, "transcribe your voice")


@app.post("/api/feynman", response_model=FeynmanResponse)
def evaluate_feynman(payload: FeynmanRequest) -> FeynmanResponse:
    """Evaluate a reader's teach-back explanation using the Feynman Technique."""
    client = get_sarvam_client()
    lang_code = payload.language_code if payload.language_code in LANGUAGES else "en-IN"
    lang_name = LANGUAGES[lang_code]["name"]
    passage = payload.text.strip()[:MAX_CHAT_CONTEXT_CHARS]
    summary_block = "\n".join(f"- {b}" for b in payload.summary[:5])

    lang_instruction = (
        f"Write verdict, nailed bullets, missed bullets, followup_question, and simple_version in natural {lang_name} ({lang_code})."
        if lang_code != "en-IN"
        else "Write verdict, nailed bullets, missed bullets, followup_question, and simple_version in crisp, encouraging English."
    )

    system_prompt = (
        "You are grantha-ai's Feynman Coach — warm, encouraging, and razor-sharp. "
        "The reader just tried to explain the chapter below in their own words (typed or spoken via voice, "
        "possibly code-mixed across Indian languages and English). Grade understanding fairly, never nitpick grammar, "
        "and celebrate clarity. Respond with STRICT JSON ONLY matching this exact schema:\n"
        "{\n"
        '  "score": 82,\n'
        '  "verdict": "2-3 word encouraging verdict (e.g. Crystal Clear!, Strong Recall, Almost There, Great First Try)",\n'
        '  "nailed": ["1 short bullet on an idea they explained accurately", "2nd short bullet"],\n'
        '  "missed": ["1 short bullet on an important nuance or blind spot they skipped"],\n'
        '  "followup_question": "One friendly Socratic question that nudges them to connect the missing piece",\n'
        '  "simple_version": "A vivid 2-sentence explanation as if teaching a curious 14-year-old"\n'
        "}\n"
        "Rules:\n"
        "- score must be an integer 0 to 100 based strictly on conceptual fidelity to the passage.\n"
        "- Keep every bullet under 20 words.\n"
        "- Generate 1-3 nailed items and 1-2 missed items (if score >= 92, missed can be a gentle stretch insight).\n"
        f"- {lang_instruction}"
    )

    user_prompt = (
        f"Chapter Title: {payload.title.strip() or 'Untitled Chapter'}\n"
        + (f"Key Takeaways:\n{summary_block}\n\n" if summary_block else "\n")
        + f"Source Passage:\n\"\"\"\n{passage}\n\"\"\"\n\n"
        + f"Reader's Explanation:\n\"\"\"\n{payload.explanation.strip()}\n\"\"\""
    )

    try:
        response = client.chat.completions(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.35,
            max_tokens=1100,
        )
        data = extract_json_object(response.choices[0].message.content or "")
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not evaluate explanation ({exc}). Please retry.")
    except Exception as exc:
        raise handle_sarvam_error(exc, "evaluate your explanation")

    try:
        score = max(0, min(100, int(round(float(data.get("score", 60))))))
    except (TypeError, ValueError):
        score = 60

    nailed = [str(x).strip() for x in (data.get("nailed") or []) if str(x).strip()][:3]
    missed = [str(x).strip() for x in (data.get("missed") or []) if str(x).strip()][:2]
    verdict = str(data.get("verdict") or ("Strong Recall" if score >= 75 else "Good Start")).strip()[:60]
    followup = str(data.get("followup_question") or "How would you apply one idea from this chapter today?").strip()
    simple_ver = str(data.get("simple_version") or "").strip()

    if not nailed:
        nailed = ["You put the core thought into your own words — that builds real memory!"]

    return FeynmanResponse(
        score=score,
        verdict=verdict,
        nailed=nailed,
        missed=missed,
        followup_question=followup,
        simple_version=simple_ver,
        language_code=lang_code,
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
