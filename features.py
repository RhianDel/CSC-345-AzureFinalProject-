"""LectureAI Track 1 features: summary, flashcards, self-check quiz, due-date reminders, SQLite store.

Privacy (per product brief): audio and the full transcript are NOT stored. Only the
extracted notes (summary, key terms, flashcards, reminders) are saved.
"""
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone


# ----------------------------------------------------------------- storage
def db_path():
    if os.environ.get("DB_PATH"):
        return os.environ["DB_PATH"]
    # On App Service only /home persists across restarts.
    if os.environ.get("WEBSITE_SITE_NAME") and os.path.isdir("/home"):
        return "/home/lectureai.db"
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "lectureai.db")


@contextmanager
def db():
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS lectures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            title TEXT,
            language TEXT,
            duration_seconds REAL,
            confidence REAL,
            sentiment TEXT,
            summary TEXT,
            key_terms TEXT,
            user_id TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS flashcards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lecture_id INTEGER NOT NULL REFERENCES lectures(id),
            term TEXT NOT NULL,
            definition TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lecture_id INTEGER NOT NULL REFERENCES lectures(id),
            text TEXT NOT NULL,
            due_text TEXT,
            due_date TEXT,
            done INTEGER NOT NULL DEFAULT 0
        );
        """)
        # Migrate existing databases without assigning old notes to strangers.
        columns = {row["name"] for row in c.execute("PRAGMA table_info(lectures)")}
        if "user_id" not in columns:
            c.execute("ALTER TABLE lectures ADD COLUMN user_id TEXT")
        c.execute("CREATE INDEX IF NOT EXISTS lectures_user_id ON lectures(user_id)")


def save_lecture(title, stt, lang, notes, user_id):
    with db() as c:
        cur = c.execute(
            "INSERT INTO lectures (created_at, title, language, duration_seconds, confidence,"
            " sentiment, summary, key_terms, user_id) VALUES (?,?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), title, stt["language"],
             stt["duration_seconds"], stt["confidence"], lang["sentiment"]["label"],
             notes["summary"]["text"], json.dumps(lang["key_phrases"]), user_id))
        lecture_id = cur.lastrowid
        for f in notes["flashcards"]:
            if not c.execute("SELECT 1 FROM flashcards f JOIN lectures l ON l.id = f.lecture_id "
                             "WHERE l.user_id = ? AND f.term = ? AND f.definition = ?",
                             (user_id, f["term"], f["definition"])).fetchone():
                c.execute("INSERT INTO flashcards (lecture_id, term, definition) VALUES (?,?,?)",
                          (lecture_id, f["term"], f["definition"]))
        for r in notes["reminders"]:
            if not c.execute("SELECT 1 FROM reminders r JOIN lectures l ON l.id = r.lecture_id "
                             "WHERE l.user_id = ? AND r.text = ? AND COALESCE(r.due_date, '') = COALESCE(?, '')",
                             (user_id, r["text"], r["due_date"])).fetchone():
                c.execute("INSERT INTO reminders (lecture_id, text, due_text, due_date) VALUES (?,?,?,?)",
                          (lecture_id, r["text"], r["due_text"], r["due_date"]))
    return lecture_id


def list_lectures(user_id):
    with db() as c:
        rows = c.execute("SELECT id, created_at, title, language, duration_seconds, sentiment, summary"
                         " FROM lectures WHERE user_id = ? ORDER BY id DESC", (user_id,)).fetchall()
    return [dict(r) for r in rows]


def get_lecture(lecture_id, user_id):
    with db() as c:
        row = c.execute("SELECT * FROM lectures WHERE id = ? AND user_id = ?", (lecture_id, user_id)).fetchone()
        if row is None:
            return None
        lecture = dict(row)
        lecture.pop("user_id", None)
        lecture["key_terms"] = json.loads(lecture["key_terms"] or "[]")
        lecture["flashcards"] = [dict(r) for r in c.execute(
            "SELECT id, term, definition FROM flashcards WHERE lecture_id = ?", (lecture_id,))]
        lecture["reminders"] = [dict(r) for r in c.execute(
            "SELECT id, text, due_text, due_date, done FROM reminders WHERE lecture_id = ?", (lecture_id,))]
    return lecture


def list_flashcards(user_id, lecture_id=None):
    sql = ("SELECT f.id, f.lecture_id, f.term, f.definition FROM flashcards f "
           "JOIN lectures l ON l.id = f.lecture_id WHERE l.user_id = ?")
    args = (user_id,)
    if lecture_id is not None:
        sql += " AND f.lecture_id = ?"
        args += (lecture_id,)
    with db() as c:
        return [dict(r) for r in c.execute(sql + " ORDER BY f.id DESC", args)]


def list_reminders(user_id, include_done=False):
    sql = ("SELECT r.id, r.lecture_id, r.text, r.due_text, r.due_date, r.done FROM reminders r "
           "JOIN lectures l ON l.id = r.lecture_id WHERE l.user_id = ?")
    if not include_done:
        sql += " AND r.done = 0"
    # Dated reminders first (soonest first), undated last.
    sql += " ORDER BY r.due_date IS NULL, r.due_date, r.id"
    with db() as c:
        return [dict(r) for r in c.execute(sql, (user_id,))]


def mark_reminder_done(reminder_id, user_id):
    with db() as c:
        cur = c.execute("UPDATE reminders SET done = 1 WHERE id = ? AND lecture_id IN "
                        "(SELECT id FROM lectures WHERE user_id = ?)", (reminder_id, user_id))
        return cur.rowcount > 0


# ----------------------------------------------------------------- text helpers
def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def summarize(client, text, key_phrases, lang=None, max_sentences=5):
    """Azure AI Language extractive summarization, with a key-phrase fallback."""
    note = None
    try:
        kwargs = {"language": lang} if lang else {}
        poller = client.begin_extract_summary([text[:100000]], max_sentence_count=max_sentences, **kwargs)
        for doc in poller.result():
            if doc.is_error:
                raise RuntimeError(f"{doc.error.code}: {doc.error.message}")
            summary = " ".join(s.text for s in doc.sentences).strip()
            if summary:
                return {"text": summary, "source": "azure_language_summarization"}
        note = "Summarization returned no sentences."
    except Exception as exc:  # the resource, tier or region may not support it
        note = str(getattr(exc, "message", exc))[:200]

    sentences = split_sentences(text)
    lowered = [p.lower() for p in key_phrases]
    scored = sorted(range(len(sentences)),
                    key=lambda i: -sum(1 for p in lowered if p in sentences[i].lower()))
    keep = sorted(scored[:max_sentences])
    return {"text": " ".join(sentences[i] for i in keep),
            "source": "fallback_keyphrase_ranking", "note": note}


# Course-logistics language: never turned into flashcards or quiz questions.
ADMIN = re.compile(
    r"\b(due|deadline|assignment|homework|exam|quiz|midterm|submit|turn in|lab report|"
    r"syllabus|office hours|grades?|extra credit)\b", re.I)


def term_pattern(term):
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.I)


def is_admin_sentence(sentence):
    """Assignment/exam talk or a scheduling date ('Friday', 'tomorrow', 'Dec 11')."""
    return bool(ADMIN.search(sentence)) or parse_due_date(sentence) is not None


def build_flashcards(sentences, key_phrases, limit=10):
    """Term on the front; a lecture sentence that uses it on the back.

    One card per term and one card per sentence (no duplicates), and nothing
    about assignments, exams or due dates.
    """
    usable = [s for s in sentences if 25 <= len(s) <= 300 and not is_admin_sentence(s)]
    cards, used_terms, used_sentences = [], set(), set()
    for term in key_phrases:
        if len(cards) >= limit:
            break
        key = term.lower().strip()
        if len(key) < 3 or key in used_terms or ADMIN.search(term):
            continue
        pattern = term_pattern(term)
        for s in usable:
            if s not in used_sentences and pattern.search(s):
                cards.append({"term": term, "definition": s})
                used_terms.add(key)
                used_sentences.add(s)
                break
    return cards


def build_quiz(cards, n=3):
    """Fill-in-the-blank questions made from the flashcards."""
    quiz = []
    for card in cards:
        question = term_pattern(card["term"]).sub("_____", card["definition"], count=1)
        if "_____" in question:
            quiz.append({"question": "Fill in the blank: " + question, "answer": card["term"]})
        if len(quiz) >= n:
            break
    return quiz


# ----------------------------------------------------------------- due dates
KEYWORDS = re.compile(
    r"\b(due|deadline|assignment|homework|exam|quiz|midterm|final|project|paper|essay|"
    r"submit|turn in|test|lab report|presentation)\b", re.I)
MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def parse_due_date(text, today=None):
    today = today or date.today()
    t = text.lower()
    try:
        if "tomorrow" in t:
            return today + timedelta(days=1)
        if re.search(r"\b(today|tonight)\b", t):
            return today
        m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})\b", t)
        if m:
            d = date(today.year, MONTHS[m.group(1)], int(m.group(2)))
            return d if d >= today else date(today.year + 1, d.month, d.day)
        m = re.search(r"\b(\d{1,2})/(\d{1,2})\b", t)
        if m:
            d = date(today.year, int(m.group(1)), int(m.group(2)))
            return d if d >= today else date(today.year + 1, d.month, d.day)
        for i, name in enumerate(WEEKDAYS):
            if re.search(r"\b" + name + r"\b", t):
                return today + timedelta(days=(i - today.weekday()) % 7 or 7)
        if "next week" in t:
            return today + timedelta(days=7)
    except ValueError:
        return None
    return None


def find_reminders(sentences, entities):
    """Sentences that mention an assignment/exam keyword AND a date."""
    dates = [e["text"] for e in entities
             if e["category"] == "DateTime" and e.get("subcategory") != "Duration"]
    reminders = []
    for s in sentences:
        if not KEYWORDS.search(s):
            continue
        due_text = ", ".join(d for d in dates if d.lower() in s.lower())
        parsed = parse_due_date(due_text or s)
        if due_text or parsed:
            reminders.append({"text": s, "due_text": due_text or None,
                              "due_date": parsed.isoformat() if parsed else None})
    return reminders


def generate_notes(client, text, lang_result, lang_hint=None):
    sentences = split_sentences(text)
    cards = build_flashcards(sentences, lang_result["key_phrases"])
    return {
        "summary": summarize(client, text, lang_result["key_phrases"], lang_hint),
        "flashcards": cards,
        "quiz": build_quiz(cards),
        "reminders": find_reminders(sentences, lang_result["entities"]),
    }
