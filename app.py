# ruff: noqa: E402
# app.py - Application Insights MUST be initialised before Flask or any Azure SDK import.

from collections import defaultdict
import statistics
from dotenv import load_dotenv

load_dotenv()

from telemetry import init_telemetry

init_telemetry()

import base64
import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import wave
from collections import Counter
from contextlib import contextmanager

import azure.cognitiveservices.speech as speechsdk
from azure.ai.textanalytics import TextAnalyticsClient
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
from flask import Flask, jsonify, request, send_from_directory, abort
from opentelemetry import metrics, trace
from werkzeug.exceptions import RequestEntityTooLarge

import features


def require_env(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Environment variable {name} is not set (see .env.example).")
    return value


SPEECH_KEY = require_env("AZURE_SPEECH_KEY")
SPEECH_REGION = os.environ.get("AZURE_SPEECH_REGION", "eastus")

CANDIDATE_LANGUAGES = ["en-US", "es-ES", "fr-FR", "de-DE"]
VOICES = {
    "en-US-JennyNeural": "Jenny - friendly, casual",
    "en-US-GuyNeural": "Guy - formal, clear",
    "en-US-AriaNeural": "Aria - energetic, upbeat",
}
DEFAULT_VOICE = "en-US-JennyNeural"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
CONVERT_EXTENSIONS = {".mp3", ".ogg", ".opus", ".webm", ".m4a", ".aac"}
ALLOWED_EXTENSIONS = {".wav"} | CONVERT_EXTENSIONS
RECOGNITION_TIMEOUT_SECONDS = 900
CHUNK_CHARS = 5000  # Language sync APIs allow 5,120 characters per document

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
features.init_db()


def get_current_user():
    # Trust this header only behind Azure App Service built-in authentication.
    user_id = request.headers.get("X-MS-CLIENT-PRINCIPAL-ID")
    if not user_id:
        abort(401)
    return user_id


@app.before_request
def require_authenticated_user():
    get_current_user()


@app.get("/user")
def current_user():
    return jsonify({"user_id": get_current_user(),
                    "name": request.headers.get("X-MS-CLIENT-PRINCIPAL-NAME")})

# ----------------------------------------------------------------- telemetry (G3-G5)
tracer = trace.get_tracer("memo-analyzer")
meter = metrics.get_meter("memo-analyzer")

stt_confidence_gauge = meter.create_gauge("stt_confidence")
stt_duration_gauge = meter.create_gauge("stt_duration_seconds")
stt_word_count_gauge = meter.create_gauge("stt_word_count")
entity_count_gauge = meter.create_gauge("language_entity_count")
keyphrase_count_gauge = meter.create_gauge("language_keyphrase_count")
sentiment_gauge = meter.create_gauge("language_sentiment")
tts_char_count_gauge = meter.create_gauge("tts_char_count")
key_terms_per_minute_gauge = meter.create_gauge("key_terms_per_minute")  # domain metric
flashcard_count_gauge = meter.create_gauge("flashcard_count")
reminder_count_gauge = meter.create_gauge("reminder_count")
stage_stt_hist = meter.create_histogram("stage_stt_ms")
stage_language_hist = meter.create_histogram("stage_language_ms")
stage_tts_hist = meter.create_histogram("stage_tts_ms")
stage_notes_hist = meter.create_histogram("stage_notes_ms")

SENTIMENT_MAP = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
session_log = []


@contextmanager
def stage_span(span_name, timing_key, state):
    """Child span for one pipeline stage; records duration in state['timings']."""
    state["stage"] = span_name
    with tracer.start_as_current_span(span_name) as span:
        t0 = time.perf_counter()
        try:
            yield span
        finally:
            ms = (time.perf_counter() - t0) * 1000
            span.set_attribute("duration_ms", ms)
            state["timings"][timing_key] = ms


def emit_pipeline_metrics(stt, lang, tts, timings, audio_format, key_terms_per_min, notes):
    attrs = {"audio_format": audio_format, "language": stt["language"] or "unknown"}
    if stt["confidence"] is not None:
        stt_confidence_gauge.set(stt["confidence"], attrs)
    if stt["duration_seconds"] is not None:
        stt_duration_gauge.set(stt["duration_seconds"], attrs)
    stt_word_count_gauge.set(len(stt["transcript"].split()), attrs)
    entity_count_gauge.set(len(lang["entities"]), attrs)
    keyphrase_count_gauge.set(len(lang["key_phrases"]), attrs)
    sentiment_gauge.set(SENTIMENT_MAP.get(lang["sentiment"]["label"], 0.0), attrs)
    tts_char_count_gauge.set(tts["char_count"], attrs)
    if key_terms_per_min is not None:
        key_terms_per_minute_gauge.set(key_terms_per_min, attrs)
    stage_stt_hist.record(timings["stt_ms"], attrs)
    stage_language_hist.record(timings["language_ms"], attrs)
    stage_tts_hist.record(timings["tts_ms"], attrs)
    flashcard_count_gauge.set(len(notes["flashcards"]), attrs)
    reminder_count_gauge.set(len(notes["reminders"]), attrs)
    stage_notes_hist.record(timings["notes_ms"], attrs)


def emit_pipeline_event(stt, lang, audio_format, success=True, error_stage=None, error_msg=None):
    """Recorded as attributes on the current (request) span -> customDimensions."""
    span = trace.get_current_span()
    if success:
        span.set_attribute("event.name", "pipeline_completed")
        if stt["confidence"] is not None:
            span.set_attribute("stt.confidence", stt["confidence"])
        span.set_attribute("stt.language", stt["language"] or "unknown")
        span.set_attribute("entities.count", len(lang["entities"]))
        span.set_attribute("sentiment", lang["sentiment"]["label"])
        span.set_attribute("audio.format", audio_format)
    else:
        span.set_attribute("event.name", "pipeline_error")
        span.set_attribute("error.stage", error_stage or "unknown")
        span.set_attribute("error.message", error_msg or "")
        span.record_exception(Exception(error_msg or "pipeline error"))


def log_pipeline_call(stt, lang, timings, key_terms_per_min):
    session_log.append({
        "user_id": get_current_user(),
        "confidence": stt["confidence"],
        "language": stt["language"],
        "entity_count": len(lang["entities"]),
        "sentiment": lang["sentiment"]["label"],
        "key_terms_per_minute": key_terms_per_min,
        "stt_ms": timings["stt_ms"],
        "language_ms": timings["language_ms"],
        "tts_ms": timings["tts_ms"],
    })


# ----------------------------------------------------------------- audio helpers
class FfmpegUnavailable(RuntimeError):
    pass


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def convert_to_wav(src_path):
    """16 kHz, 16-bit, mono PCM WAV - what the Speech SDK wants."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise FfmpegUnavailable(
            "ffmpeg is not available on this server, so this audio format cannot be "
            "converted. Upload a 16 kHz mono PCM WAV instead."
        )
    dst_path = src_path + ".converted.wav"
    subprocess.run(
        [ffmpeg, "-y", "-i", src_path, "-vn", "-ar", "16000", "-ac", "1",
         "-c:a", "pcm_s16le", "-f", "wav", dst_path],
        check=True, capture_output=True,
    )
    return dst_path


def wav_duration_seconds(path):
    try:
        with wave.open(path, "rb") as wf:
            return wf.getnframes() / float(wf.getframerate())
    except (wave.Error, EOFError):
        return None


def prepare_audio(upload, ext, temp_paths):
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        upload.save(tmp)
        temp_paths.append(tmp.name)
    audio_path = temp_paths[0]
    if ext in CONVERT_EXTENSIONS or find_ffmpeg() is not None:
        audio_path = convert_to_wav(audio_path)
        temp_paths.append(audio_path)
    return audio_path


def cleanup(temp_paths):
    for path in temp_paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


# ----------------------------------------------------------------- Part B: speech to text
def transcribe_file(wav_path):
    cfg = speechsdk.SpeechConfig(subscription=SPEECH_KEY, region=SPEECH_REGION)
    cfg.output_format = speechsdk.OutputFormat.Detailed
    cfg.request_word_level_timestamps()
    auto_lang = speechsdk.languageconfig.AutoDetectSourceLanguageConfig(
        languages=CANDIDATE_LANGUAGES)
    audio_config = speechsdk.audio.AudioConfig(filename=wav_path)
    recognizer = speechsdk.SpeechRecognizer(
        speech_config=cfg, audio_config=audio_config,
        auto_detect_source_language_config=auto_lang)

    segments, words, languages, seg_conf, errors = [], [], [], [], []
    done = threading.Event()

    def on_recognized(evt):
        result = evt.result
        if result.reason != speechsdk.ResultReason.RecognizedSpeech:
            return
        segments.append(result.text)
        lang = speechsdk.AutoDetectSourceLanguageResult(result).language
        if lang:
            languages.append(lang)
        raw = result.properties.get(speechsdk.PropertyId.SpeechServiceResponse_JsonResult)
        if raw:
            nbest = json.loads(raw).get("NBest", [])
            if nbest:
                if nbest[0].get("Confidence") is not None:
                    seg_conf.append(nbest[0]["Confidence"])
                for w in nbest[0].get("Words", []):
                    words.append({
                        "word": w.get("Word"),
                        "offset": round(w.get("Offset", 0) / 10_000_000, 2),
                        "duration": round(w.get("Duration", 0) / 10_000_000, 2),
                        "confidence": w.get("Confidence"),
                    })

    def on_canceled(evt):
        d = evt.cancellation_details
        if d.reason == speechsdk.CancellationReason.Error:
            errors.append(f"{d.error_code}: {d.error_details}")
        done.set()

    recognizer.recognized.connect(on_recognized)
    recognizer.canceled.connect(on_canceled)
    recognizer.session_stopped.connect(lambda evt: done.set())

    recognizer.start_continuous_recognition_async().get()
    finished = done.wait(timeout=RECOGNITION_TIMEOUT_SECONDS)
    recognizer.stop_continuous_recognition_async().get()

    if errors:
        raise RuntimeError(errors[0])
    if not finished:
        raise TimeoutError("Recognition timed out.")

    language = Counter(languages).most_common(1)[0][0] if languages else None
    if seg_conf:
        confidence = sum(seg_conf) / len(seg_conf)
    else:
        scores = [w["confidence"] for w in words if w["confidence"] is not None]
        confidence = sum(scores) / len(scores) if scores else None
    duration = wav_duration_seconds(wav_path)
    if duration is None and words:
        duration = words[-1]["offset"] + words[-1]["duration"]

    return {
        "transcript": " ".join(segments).strip(),
        "language": language,
        "duration_seconds": round(duration, 1) if duration is not None else None,
        "confidence": round(confidence, 2) if confidence is not None else None,
        "words": words,
    }


# ----------------------------------------------------------------- Part C: language analysis
def get_language_client():
    return TextAnalyticsClient(
        endpoint=require_env("AZURE_LANGUAGE_ENDPOINT"),
        credential=AzureKeyCredential(require_env("AZURE_LANGUAGE_KEY")))


def check_doc(doc):
    if doc.is_error:
        raise RuntimeError(f"{doc.error.code}: {doc.error.message}")
    return doc


def split_text(text, limit=CHUNK_CHARS):
    chunks = []
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        chunks.append(text)
    return chunks


def shape_entities(doc):
    return [{
        "text": e.text,
        "category": e.category,
        "subcategory": e.subcategory,
        "confidence": round(e.confidence_score, 2),
    } for e in doc.entities]


def shape_sentiment(docs):
    n = len(docs)
    scores = {
        "positive": sum(d.confidence_scores.positive for d in docs) / n,
        "neutral": sum(d.confidence_scores.neutral for d in docs) / n,
        "negative": sum(d.confidence_scores.negative for d in docs) / n,
    }
    label = docs[0].sentiment if n == 1 else max(scores, key=scores.get)
    return {
        "label": label,
        "confidence": round(max(scores.values()), 2),
        "scores": {k: round(v, 2) for k, v in scores.items()},
        "sentences": [{
            "text": s.text,
            "sentiment": s.sentiment,
            "confidence": round(max(s.confidence_scores.positive,
                                    s.confidence_scores.neutral,
                                    s.confidence_scores.negative), 2),
        } for d in docs for s in d.sentences],
    }


def analyze_text(text, lang):
    """Key phrases + entities + sentiment. Long text is analysed in chunks."""
    client = get_language_client()
    kwargs = {"language": lang} if lang else {}
    phrases, entities, sent_docs = [], [], []
    chunks = split_text(text)
    for chunk in chunks:
        phrases.extend(check_doc(client.extract_key_phrases([chunk], **kwargs)[0]).key_phrases)
        entities.extend(shape_entities(check_doc(client.recognize_entities([chunk], **kwargs)[0])))
        sent_docs.append(check_doc(client.analyze_sentiment([chunk], **kwargs)[0]))
    return client, {
        "key_phrases": list(dict.fromkeys(phrases)),
        "entities": entities,
        "sentiment": shape_sentiment(sent_docs),
        "analysis_chunks": len(chunks),
    }


def linked_entities_for(client, text, lang):
    """Optional: new Language resources may reject Entity Linking."""
    kwargs = {"language": lang} if lang else {}
    try:
        doc = check_doc(client.recognize_linked_entities([text[:CHUNK_CHARS]], **kwargs)[0])
        return {"available": True, "items": [{
            "name": le.name, "url": le.url, "data_source": le.data_source,
            "matches": [{"text": m.text, "confidence": round(m.confidence_score, 2)}
                        for m in le.matches],
        } for le in doc.entities]}
    except (HttpResponseError, RuntimeError) as e:
        return {"available": False, "items": [],
                "note": "Entity Linking skipped: the Language resource rejected the call. "
                        f"Details: {getattr(e, 'message', str(e))}"}


# ----------------------------------------------------------------- Part D: summary + TTS
ENTITY_NAMES = {
    "Person": ("person", "people"), "Organization": ("organization", "organizations"),
    "Location": ("place", "places"), "DateTime": ("date", "dates"),
    "Quantity": ("quantity", "quantities"), "Event": ("event", "events"),
    "Product": ("product", "products"),
}


def join_list(items):
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def build_summary(lang_result):
    phrases = lang_result["key_phrases"]
    n = len(phrases)
    if n == 0:
        topics = "I did not find any key topics in your memo."
    elif n <= 5:
        topics = f"Your memo mentions {n} key topic{'s' if n != 1 else ''}: {join_list(phrases)}."
    else:
        topics = f"Your memo mentions {n} key topics, including {join_list(phrases[:5])}."
    tone = f"The overall tone is {lang_result['sentiment']['label']}."
    counts = Counter(e["category"] for e in lang_result["entities"])
    if counts:
        parts = []
        for cat, c in counts.most_common():
            singular, plural = ENTITY_NAMES.get(cat, (cat.lower(), cat.lower() + "s"))
            parts.append(f"{c} {singular if c == 1 else plural}")
        entities = "I detected " + join_list(parts) + "."
    else:
        entities = "I did not detect any named entities."
    return f"{topics} {tone} {entities}"


def synthesize(text, voice):
    cfg = speechsdk.SpeechConfig(subscription=SPEECH_KEY, region=SPEECH_REGION)
    cfg.speech_synthesis_voice_name = voice
    cfg.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Audio16Khz32KBitRateMonoMp3)
    synth = speechsdk.SpeechSynthesizer(speech_config=cfg, audio_config=None)
    result = synth.speak_text_async(text).get()
    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return {
            "summary_text": text,
            "audio_base64": base64.b64encode(result.audio_data).decode("ascii"),
            "audio_mime_type": "audio/mp3",
            "voice": voice,
            "char_count": len(text),
        }
    d = result.cancellation_details
    raise RuntimeError(f"Speech synthesis failed: {d.reason} {d.error_details}")


# ----------------------------------------------------------------- routes
@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(error="File too large. Maximum size is 25 MB."), 413


def validate_upload():
    upload = request.files.get("audio") or request.files.get("file")
    if upload is None or upload.filename == "":
        return None, None, (jsonify(error="Send a multipart form field named 'audio'."), 400)
    ext = os.path.splitext(upload.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return None, None, (jsonify(
            error="Unsupported format. Use one of: " + ", ".join(sorted(ALLOWED_EXTENSIONS))), 415)
    return upload, ext, None


def error_response(e):
    msg = str(e)
    if isinstance(e, FfmpegUnavailable):
        return jsonify(error=msg), 501
    if isinstance(e, subprocess.CalledProcessError):
        return jsonify(error="Unsupported or corrupt audio: ffmpeg could not decode the file."), 415
    if isinstance(e, RuntimeError) and ("INVALID_HEADER" in msg or "0xa" in msg):
        return jsonify(error="Unsupported audio format: the Speech SDK could not read "
                             "the file header. Upload a WAV or MP3."), 415
    if isinstance(e, TimeoutError):
        return jsonify(error=msg), 504
    if isinstance(e, HttpResponseError):
        return jsonify(error=f"Azure request failed: {e.message}"), 502
    if isinstance(e, ValueError):
        return jsonify(error=msg), 422
    return jsonify(error=msg), 500


@app.get("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/voices")
def voices():
    return jsonify(VOICES)


@app.post("/transcribe")
def transcribe():
    upload, ext, err = validate_upload()
    if err:
        return err
    temp_paths = []
    try:
        return jsonify(transcribe_file(prepare_audio(upload, ext, temp_paths))), 200
    except Exception as e:
        return error_response(e)
    finally:
        cleanup(temp_paths)


@app.post("/analyze")
def analyze():
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or body.get("transcript") or "").strip()
    if not text:
        return jsonify(error='Send JSON like {"text": "your transcript"}.'), 400
    lang = (body.get("language") or "").split("-")[0] or None
    try:
        client, result = analyze_text(text, lang)
        result["language"] = lang
        result["linked_entities"] = linked_entities_for(client, text, lang)
        return jsonify(result), 200
    except Exception as e:
        return error_response(e)


def run_pipeline(upload, ext, voice, temp_paths, state):
    with stage_span("stage.audio_convert", "convert_ms", state):
        audio_path = prepare_audio(upload, ext, temp_paths)

    with stage_span("stage.speech_to_text", "stt_ms", state) as span:
        stt = transcribe_file(audio_path)
        if not stt["transcript"]:
            raise ValueError("No speech was recognised in the audio.")
        if stt["confidence"] is not None:
            span.set_attribute("stt.confidence", stt["confidence"])
        span.set_attribute("stt.word_count", len(stt["transcript"].split()))

    lang_hint = (stt["language"] or "").split("-")[0] or None
    with stage_span("stage.language_analysis", "language_ms", state) as span:
        client, lang = analyze_text(stt["transcript"], lang_hint)
        span.set_attribute("entity_count", len(lang["entities"]))
        span.set_attribute("sentiment", lang["sentiment"]["label"])

    with stage_span("stage.notes_generation", "notes_ms", state) as span:
        notes = features.generate_notes(client, stt["transcript"], lang, lang_hint)
        span.set_attribute("flashcard_count", len(notes["flashcards"]))
        span.set_attribute("reminder_count", len(notes["reminders"]))
        span.set_attribute("summary.source", notes["summary"]["source"])

    with stage_span("stage.text_to_speech", "tts_ms", state) as span:
        tts = synthesize(build_summary(lang), voice)
        span.set_attribute("char_count", tts["char_count"])

    return stt, lang, tts, notes


@app.post("/process")
def process():
    upload, ext, err = validate_upload()
    if err:
        return err
    voice = request.form.get("voice", DEFAULT_VOICE)
    if voice not in VOICES:
        voice = DEFAULT_VOICE
    audio_format = ext.lstrip(".")
    state = {"stage": None, "timings": {}}
    temp_paths = []
    try:
        with tracer.start_as_current_span("pipeline.process") as root:
            root.set_attribute("audio.format", audio_format)
            stt, lang, tts, notes = run_pipeline(upload, ext, voice, temp_paths, state)

        duration = stt["duration_seconds"]
        kt_per_min = round(len(lang["key_phrases"]) / (duration / 60.0), 2) if duration else None
        timings = state["timings"]
        title = request.form.get("title") or os.path.splitext(upload.filename)[0]
        notes["lecture_id"] = features.save_lecture(title, stt, lang, notes, get_current_user())
        emit_pipeline_metrics(stt, lang, tts, timings, audio_format, kt_per_min, notes)
        emit_pipeline_event(stt, lang, audio_format)  # current span = the request span
        log_pipeline_call(stt, lang, timings, kt_per_min)
        return jsonify({**stt, **lang, **tts, "key_terms_per_minute": kt_per_min, "notes": notes,
                        "stage_timings_ms": {k: round(v, 1) for k, v in timings.items()}}), 200
    except Exception as e:
        emit_pipeline_event(None, None, audio_format, success=False,
                            error_stage=state["stage"], error_msg=str(e))
        return error_response(e)
    finally:
        cleanup(temp_paths)


# ----------------------------------------------------------------- Track 1: stored notes
@app.get("/notes")
def notes_list():
    return jsonify(features.list_lectures(get_current_user()))


@app.get("/notes/<int:lecture_id>")
def notes_detail(lecture_id):
    lecture = features.get_lecture(lecture_id, get_current_user())
    if lecture is None:
        return jsonify(error="Lecture not found."), 404
    return jsonify(lecture)


@app.get("/flashcards")
def flashcards_list():
    return jsonify(features.list_flashcards(get_current_user(), request.args.get("lecture_id", type=int)))


@app.get("/reminders")
def reminders_list():
    return jsonify(features.list_reminders(get_current_user(), include_done=request.args.get("all") == "1"))


@app.post("/reminders/<int:reminder_id>/done")
def reminder_done(reminder_id):
    if not features.mark_reminder_done(reminder_id, get_current_user()):
        return jsonify(error="Reminder not found."), 404
    return jsonify(ok=True)


# ----------------------------------------------------------------- G8
def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct) - 1))]


@app.get("/telemetry-summary")
def telemetry_summary():
    user_id = get_current_user()
    user_calls = [{k: v for k, v in entry.items() if k != "user_id"}
                  for entry in session_log if entry.get("user_id") == user_id]
    if not user_calls:
        return jsonify({"message": "No calls yet"})
    confs = [e["confidence"] for e in user_calls if e["confidence"] is not None]
    ktpm = [e["key_terms_per_minute"] for e in user_calls if e["key_terms_per_minute"] is not None]
    return jsonify({
        "total_calls": len(user_calls),
        "avg_confidence": round(statistics.mean(confs), 3) if confs else None,
        "min_confidence": round(min(confs), 3) if confs else None,
        "avg_key_terms_per_minute": round(statistics.mean(ktpm), 2) if ktpm else None,
        "p95_stt_ms": round(percentile([e["stt_ms"] for e in user_calls], 0.95), 1),
        "p95_language_ms": round(percentile([e["language_ms"] for e in user_calls], 0.95), 1),
        "p95_tts_ms": round(percentile([e["tts_ms"] for e in user_calls], 0.95), 1),
        "sentiment_breakdown": {
            s: sum(1 for e in user_calls if e["sentiment"] == s)
            for s in ["positive", "neutral", "negative", "mixed"]},
        "calls": user_calls[-10:],
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
