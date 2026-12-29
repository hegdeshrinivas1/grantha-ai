# grantha-ai (ग्रन्थ)

> **Make reading your favorite daily habit — in English and 10 Indian languages.**

- **Live Demo:** https://grantha-ai.onrender.com
- **Track:** Resolution 01 — Read More Books
- **Author:** Shrinivas Hegde

---

## Why grantha-ai?

Most people *want* to read more, yet quit because getting started feels heavy and most of what they read fades within a week. **grantha-ai** (from Sanskrit *grantha*, meaning book/text) removes every barrier between curiosity and lasting memory:

1. **Zero manual friction** — Tap any book on the starter shelf or type *any* title (e.g., *Ikigai*, *Sapiens*, *Wings of Fire*) to read a captivating 2–3 minute micro-chapter immediately. You can also paste text or drop a `.pdf`.
2. **Active recall that sticks** — Every chapter unlocks a core thesis, golden quote, 5 crisp takeaways, 5 interactive 3D flip flashcards, a 4-question MCQ quiz, and a grounded Q&A tutor.
3. **Truly multilingual Bharat-first experience** — Read, quiz, chat, and listen aloud across **English + 10 Indian languages**.
4. **Built to become a daily habit** — Streaks, XP & Reader Levels, Daily Reading Goal, Quote Vault, 3 cozy reading themes (*Ivory Paper*, *Warm Sepia*, *Night*), optional rain ambience, confetti milestones, and *"Read this next"* suggestions.

---

## Sarvam AI Depth (4 Products Integrated)

| Product | Model | How grantha-ai Uses It |
| --- | --- | --- |
| **Chat Completions** | `sarvam-105b-conversations` | Generates strict-JSON 1-click micro-chapters (`/api/discover`), chapter analyses (`/api/analyze`), 5 flashcards, 4-question MCQ quizzes (`/api/quiz`), Feynman coaching (`/api/feynman`), podcast scripts (`/api/podcast`), next-read picks, and grounded multilingual chapter Q&A (`/api/chat`) |
| **Translate (Mayura)** | `mayura:v1` | Translates full micro-chapters, titles, golden quotes, summaries, and flashcards concurrently across 10 Indian languages + English with `formal`, `modern-colloquial`, and `code-mixed` modes (`/api/translate`) |
| **Text-to-Speech (Bulbul)** | `bulbul:v3` | Converts chapters, summaries, flashcards, coach feedback, and 2-voice mini podcasts into playable MP3 audio across 8 voices (`0.85x–1.3x`) (`/api/tts`, `/api/podcast`) |
| **Speech-to-Text (Saaras)** | `saaras:v4` | Powers the **Voice Feynman Challenge** and voice-to-ask mic inside **Chat**, transcribing English, 10 Indian languages & code-mixed speech (Hinglish/Kanglish/Tanglish) (`/api/transcribe`) |

### Architecture

```text
Browser (static/index.html)
  │  Tailwind CDN · Paper/Sepia/Night Themes · 3D Flashcards · Web Audio Rain
  │  Persistence: localStorage (Shelf, Quotes Vault, Streaks, XP, Caches)
  ▼
FastAPI Backend (main.py)
  ├── POST /api/discover     ──► sarvam-105b-conversations (micro-chapter + study pack)
  ├── POST /api/extract-pdf  ──► pypdf (in-memory text extraction, ≤10 MB)
  ├── POST /api/analyze      ──► sarvam-105b-conversations (summary, quote, cards, next reads)
  ├── POST /api/quiz         ──► sarvam-105b-conversations (4-question MCQ recall quiz)
  ├── POST /api/chat         ──► sarvam-105b-conversations (grounded multilingual Q&A)
  ├── POST /api/transcribe   ──► saaras:v4 (voice input & code-mix STT, ≤28s)
  ├── POST /api/feynman      ──► sarvam-105b-conversations (Feynman teach-back grading)
  ├── POST /api/podcast      ──► sarvam-105b-conversations + bulbul:v3 (2-voice mini podcast)
  ├── POST /api/translate    ──► mayura:v1 (parallel chunked translation, 11 languages)
  └── POST /api/tts          ──► bulbul:v3 (chunked MP3 synthesis, 8 speakers)
```

---

## Supported Languages (11)

| Language | Native Script | Code |
| --- | --- | --- |
| English | English | `en-IN` |
| Hindi | हिन्दी | `hi-IN` |
| Kannada | ಕನ್ನಡ | `kn-IN` |
| Tamil | தமிழ் | `ta-IN` |
| Telugu | తెలుగు | `te-IN` |
| Malayalam | മലയാളം | `ml-IN` |
| Bengali | বাংলা | `bn-IN` |
| Marathi | मराठी | `mr-IN` |
| Gujarati | ગુજરાતી | `gu-IN` |
| Punjabi | ਪੰਜਾਬੀ | `pa-IN` |
| Odia | ଓଡ଼ିଆ | `od-IN` |

---

## Key Features

- **1-Click Book Discovery & Daily Pick:** Start reading instantly without pasting anything.
- **Mood-Based 1-Click Discovery:** Tap how you feel (*Need Focus*, *Want Calm*, *Feeling Stuck*, *Inspire Me*, *Big Ideas*) to instantly launch a matching 3-minute micro-chapter.
- **Spaced-Repetition Daily Review (`1d → 3d → 7d → 14d → 30d`):** Flashcards automatically schedule future reviews across your entire shelf, surfacing a **Daily Review** banner with 3D flip review, audio read-aloud, XP, and confetti when cleared.
- **Starter Shelf + "Surprise Me":** *Atomic Habits*, *The Psychology of Money*, *Deep Work*, and *Wings of Fire* ready to open in one click.
- **PDF Upload & Text Input:** Drag-and-drop selectable `.pdf` chapters (up to 10 MB) with optional auto-analysis, or paste any article/book excerpt.
- **Immersive Read Mode:** Serif typography with drop caps, `A−`/`A+` sizing, scroll progress bar, 3 themes (*Paper / Sepia / Night*), gentle Web Audio rain ambience, and Golden Quote saving.
- **Active Recall Suite:** 5-bullet takeaways, 3D flip flashcards (`Space` / `←` / `→` shortcuts, hints, Deck & Grid views), 4-question MCQ quiz with explanations, and grounded chapter chat.
- **Voice Feynman Challenge ("Teach Back"):** Tap the mic and explain any chapter aloud in English, 10 Indian languages, or code-mixed speech (`saaras:v4`). Get an instant recall score (`0–100`), what you nailed, blind spots, a Socratic follow-up, ultra-simple version, and spoken feedback via `bulbul:v3`.
- **2-Voice Mini Book Podcast:** One click turns any chapter into a lively 8-turn conversation between two Bulbul hosts (`shubh`, `priya`, `ritu`, `aditya`, etc.) in English or any of the 10 Indian languages — complete with live synced transcript, click-any-line playback, and full MP3 download.
- **Listen Hands-Free:** Audio playback for full micro-chapters, summaries, and individual flashcards in English or the selected Indian language.
- **Shareable Golden Quote Cards (PNG):** Turn any Golden Line or saved quote (in English or any of the 10 Indian languages) into a crisp `1080×1080` PNG card in 4 editorial themes (*Royal Espresso*, *Midnight Indigo*, *Warm Parchment*, *Forest Sage*) ready for X, LinkedIn, Instagram, or WhatsApp.
- **Habit Loop:** Daily streak tracker, XP & Levels (*Page Starter* → *Grantha Master*), customizable daily reading goal (`1–3 chapters/day`), Quote Vault, and local chapter shelf.

---

## Project Structure

```text
grantha-ai/
├── main.py              # FastAPI backend + Sarvam AI integration + static file serving
├── static/
│   └── index.html       # Single-file responsive frontend (Tailwind CDN + vanilla JS)
├── test_sarvam.py       # Minimal Sarvam API smoke test (reads key from env)
├── requirements.txt     # Python dependencies
├── Procfile             # Single-URL production start command
├── .env.example         # Template showing required env variable (no real keys)
├── .gitignore           # Blocks .env, .venv/, and __pycache__/ from git
└── README.md
```

---

## Local Setup & Quickstart

### Prerequisites
- Python 3.10+
- A Sarvam AI API key from [dashboard.sarvam.ai](https://dashboard.sarvam.ai/)

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/grantha-ai.git
cd grantha-ai
```

### 2. Create a virtual environment & install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and paste your own API key:

```powershell
Copy-Item .env.example .env
```
*(macOS/Linux: `cp .env.example .env`)*

Then edit `.env`:
```env
SARVAM_API_KEY=your_sarvam_api_key_here
```

### 4. Verify your API connection (optional)
```bash
python test_sarvam.py
```

### 5. Run the app locally
```bash
uvicorn main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000), tap any book card (or type your own title), and start reading!

---

## Deployment (Render — Single Live URL)

1. Push this repo to GitHub (confirm `.env` is **not** committed).
2. On [render.com](https://render.com), create a **New Web Service** connected to `grantha-ai`.
3. Configure:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT` *(also in `Procfile`)*
   - **Environment Variables:** add `SARVAM_API_KEY` with your real key
4. Deploy — FastAPI serves both the API endpoints and frontend from one live URL.

---

## Security & Privacy

- `SARVAM_API_KEY` is read **strictly** from environment variables via `python-dotenv` — never hardcoded, logged, or returned by any endpoint.
- `.env` and `.venv/` are excluded via `.gitignore`. Only `.env.example` (with a placeholder value) is tracked.
- Uploaded PDFs are processed in memory and never saved to disk.
- Saved chapters, streaks, XP, cached translations, and quotes stay privately in your browser's `localStorage` (no external database).

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the frontend UI |
| `GET` | `/api/health` | Health check, active models, languages, and voices |
| `POST` | `/api/discover` | Generates a 1-click micro-chapter + full study pack |
| `POST` | `/api/extract-pdf` | Extracts selectable text from `.pdf` uploads (≤10 MB) |
| `POST` | `/api/analyze` | Summarizes pasted/PDF text into thesis, quote, 5 bullets & 5 cards |
| `POST` | `/api/quiz` | Generates 4 grounded multiple-choice questions |
| `POST` | `/api/chat` | Grounded Q&A tutor for the current chapter |
| `POST` | `/api/transcribe` | Transcribes voice clips (≤28s) via `saaras:v4` (supports `codemix`) |
| `POST` | `/api/feynman` | Evaluates a reader's teach-back explanation with score & Socratic question |
| `POST` | `/api/podcast` | Generates an 8-turn 2-voice Mini Book Podcast (script + parallel MP3 turns) |
| `POST` | `/api/translate` | Translates study pack & micro-chapter via `mayura:v1` |
| `POST` | `/api/tts` | Synthesizes MP3 speech via `bulbul:v3` |

---

## Roadmap

- [x] Voice input (Sarvam STT / `saaras:v4`) for Voice Feynman Challenge & chapter chat
- [x] Spaced-repetition "Due for Review" queue based on card mastery dates (`1d → 3d → 7d → 14d → 30d`) + Mood-Based Discovery
- [x] Shareable styled Golden Quote PNG export (`1080×1080`) for X / Instagram / LinkedIn / WhatsApp

## License

MIT License — © 2026 Shrinivas Hegde. See [LICENSE](LICENSE).

---

