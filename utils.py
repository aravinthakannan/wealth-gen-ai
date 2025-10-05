import os
import base64
import streamlit as st
from gtts import gTTS
from faster_whisper import WhisperModel


# --- Speech to Text (STT) ---
def speech_to_text(audio_data):
    """
    Convert recorded audio bytes into text using faster-whisper.
    """
    temp_file = "temp_audio_input.webm"
    with open(temp_file, "wb") as f:
        f.write(audio_data)

    # Load Whisper model (you can use "tiny", "base", "small", "medium", "large")
    model = WhisperModel("base", device="cpu", compute_type="int8")

    segments, _ = model.transcribe(temp_file)
    transcript = " ".join([seg.text for seg in segments])

    if os.path.exists(temp_file):
        os.remove(temp_file)

    return transcript.strip()


# --- Text to Speech (TTS) ---
def text_to_speech(input_text):
    """
    Convert text into speech using gTTS and return the path to saved audio file.
    """
    tts = gTTS(input_text, lang="en")
    audio_file_path = "temp_audio_play.mp3"
    tts.save(audio_file_path)
    return audio_file_path


# --- Autoplay Audio in Streamlit ---
def autoplay_audio(file_path: str):
    with open(file_path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode("utf-8")
    md = f"""
    <audio autoplay>
    <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
    </audio>
    """
    st.markdown(md, unsafe_allow_html=True)