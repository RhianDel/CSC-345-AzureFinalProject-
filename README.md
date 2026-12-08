# CSC-345-AzureFinalProject-
Final Project for CSC-345 class creating a Lecture Assistant using Azure Speech AO
# LectureAI

LectureAI turns a recorded lecture or voice memo into study material. Upload an audio file and the app returns a transcript, key topics, sentiment, a summary, flashcards, a quiz, and deadline reminders. It also reads the summary back to you in a natural-sounding voice.

Built for CS 345 using Microsoft Azure AI services and deployed on Azure App Service.

**Live app:** https://cs345-lectureai-rdelgado.azurewebsites.net

## Features

- **Speech to text**: transcribes uploaded audio (any common format; converted automatically).
- **Language analysis**: detects entities (people, events, dates, locations), key phrases, sentiment, and language.
- **Study notes**: generates a summary, flashcards, and fill-in-the-blank quiz questions from the transcript.
- **Reminders**: finds deadlines such as "due Friday, December 11th" and saves them with a due date. Duplicate reminders and flashcards are removed on save.
- **Text to speech**: reads the summary aloud with an Azure neural voice.
- **Telemetry**: tracks confidence, latency, and usage for every call and reports it through Application Insights and `/telemetry-summary`.

## Architecture

The browser front end (`static/index.html`) or any HTTP client uploads an audio file to the Flask app running on Azure App Service. The app processes it in a fixed pipeline:

1. **Convert**: the audio is converted to WAV so the Speech service can read it.
2. **Speech-to-text**: Azure AI Speech transcribes the audio and returns word-level confidence.
3. **Language analysis**: Azure AI Language extracts entities, key phrases, sentiment, and the language.
4. **Notes generation**: `features.py` builds a summary, flashcards, a quiz, and
