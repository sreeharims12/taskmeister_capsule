"""
speech_input.py
---------------
Production-grade Speech-to-Text module for TaskMeister.
Uses local OpenAI Whisper model (free, offline).
Records from microphone → transcribes → returns text + detected language.

Pipeline:
    Microphone → .wav file → Whisper → Transcribed Text → Main Pipeline
"""

import os
import logging
import tempfile
import whisper
import sounddevice as sd
import scipy.io.wavfile as wav
import numpy as np
import os
os.environ["PATH"] += r";C:\ffmpeg\ffmpeg-master-latest-win64-gpl-shared\bin"

# ── Logging ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
SAMPLE_RATE    = 16000   # Whisper requires 16kHz
CHANNELS       = 1       # Mono
WHISPER_MODEL  = "large-v3" # Options: tiny, base, small, medium, large-v3
RECORD_SECONDS = 10      # Max recording duration

# ── Load Whisper Model (once at module level) ─────────────────
logger.info(f"Loading Whisper model: {WHISPER_MODEL}...")
model = whisper.load_model(WHISPER_MODEL)
logger.info("Whisper model loaded successfully.")


def record_audio(duration: int = RECORD_SECONDS) -> np.ndarray:
    """
    Record audio from the microphone.

    Args:
        duration: Recording duration in seconds.

    Returns:
        NumPy array of audio samples.
    """
    logger.info(f"Recording for {duration} seconds... Speak now!")
    print(f"\n🎙️  Recording for {duration} seconds... Speak now!")

    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32"
    )
    sd.wait()  # Wait until recording is done
    logger.info("Recording complete.")
    print("⏹️  Recording stopped.")
    return audio


def save_audio(audio: np.ndarray) -> str:
    """
    Save recorded audio to a temporary .wav file.

    Args:
        audio: NumPy array of audio samples.

    Returns:
        Path to the saved .wav file.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav.write(tmp.name, SAMPLE_RATE, audio)
    logger.info(f"Audio saved to temp file: {tmp.name}")
    return tmp.name


def transcribe_audio(audio_path: str) -> dict:
    """
    Transcribe audio file using local Whisper model.
    Auto-detects language (EN, DE, and all other languages).

    Args:
        audio_path: Path to the .wav audio file.

    Returns:
        Dict with:
          - text: Transcribed text
          - language: Detected language code (e.g. 'en', 'de')
          - confidence: Avg log probability as confidence indicator
    """
    logger.info("Transcribing audio with Whisper...")
    print("🤖 Transcribing...")

    result = model.transcribe(
        audio_path,
        task="transcribe",    # 'transcribe' keeps original language
        fp16=False,           # CPU safe (no GPU needed)
        verbose=False
    )

    text       = result["text"].strip()
    language   = result.get("language", "unknown")
    confidence = round(float(np.exp(result.get("avg_logprob", -1))), 4) \
                 if "segments" not in result or not result["segments"] \
                 else round(float(np.mean([s["avg_logprob"] for s in result["segments"]])), 4)

    logger.info(f"Transcription complete | Language: {language} | Text: {text}")
    return {
        "text"      : text,
        "language"  : language,
        "confidence": confidence
    }


def cleanup_audio(audio_path: str):
    """Delete the temporary audio file after use."""
    try:
        os.remove(audio_path)
        logger.info(f"Temp audio file deleted: {audio_path}")
    except Exception as e:
        logger.warning(f"Could not delete temp file: {e}")


def speech_to_text(duration: int = RECORD_SECONDS) -> dict:
    """
    Full speech-to-text pipeline:
    Microphone → Record → Save → Transcribe → Cleanup → Return result.

    Args:
        duration: How many seconds to record.

    Returns:
        Dict with text, language, confidence.
        Returns None if transcription fails or audio is silent.
    """
    audio_path = None
    try:
        # Step 1: Record
        audio = record_audio(duration)

        # Step 2: Check if audio is not silent
        if np.max(np.abs(audio)) < 0.01:
            logger.warning("Silent audio detected. No speech found.")
            print("⚠️  No speech detected. Please try again.")
            return None

        # Step 3: Save to temp file
        audio_path = save_audio(audio)

        # Step 4: Transcribe
        result = transcribe_audio(audio_path)

        # Step 5: Validate result
        if not result["text"]:
            logger.warning("Empty transcription result.")
            print("⚠️  Could not transcribe. Please speak clearly and try again.")
            return None

        return result

    except Exception as e:
        logger.error(f"Speech-to-text error: {e}")
        print(f"❌ Speech input error: {e}")
        return None

    finally:
        # Step 6: Always cleanup temp file
        if audio_path:
            cleanup_audio(audio_path)


# ── Standalone test ───────────────────────────────────────────
if __name__ == "__main__":
    import time

    print("\n🎙️  TaskMeister — Speech Input Test")
    print("=" * 40)

    # Start total timer
    total_start = time.time()

    # Record timer
    record_start = time.time()
    result = speech_to_text(duration=8)
    record_end = time.time()

    if result:
        # Stop total timer
        total_end = time.time()

        print(f"\n✅ Transcription Result:")
        print(f"   Text           : {result['text']}")
        print(f"   Language       : {result['language']}")
        print(f"   Confidence     : {result['confidence']}")
        print(f"\n⏱️  Time Breakdown:")
        print(f"   Recording      : 8.0s (fixed)")
        print(f"   Processing     : {round((total_end - record_end), 2)}s")
        print(f"   Total time     : {round((total_end - total_start), 2)}s")
    else:
        print("❌ Transcription failed.")