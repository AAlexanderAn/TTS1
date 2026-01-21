# tts_utils.py
from pathlib import Path
from TTS.api import TTS

def load_tts_model(model_dir=None, gpu=False):
    if model_dir:
        model_dir = Path(model_dir)

        # ВАЖНО: model_path = ПАПКА
        return TTS(
            model_path=str(model_dir),
            config_path=str(model_dir / "config.json"),
            gpu=gpu,
            progress_bar=False,
        )

    return TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", gpu=gpu)

def synthesize_text_to_speech(tts, text, speaker_wav=None, speed=1.0, temperature=1.0, lang="ru", output_path="output.wav"):
    tts.tts_to_file(
        text=text,
        speaker_wav=speaker_wav,
        speed=speed,
        temperature=temperature,
        language=lang,
        file_path=output_path
    )
    return output_path

import re

def preprocess_text_with_tags(text: str) -> str:
    """
    Преобразует специальные синтаксические метки в текст, понятный TTS.
    """

    # [pause] или <break time="1s"/>
    text = re.sub(r"\[pause\]|\<break.*?\/\>", "...", text)

    # [emphasis]текст[/emphasis] → КАПС
    text = re.sub(r"\[emphasis\](.*?)\[/emphasis\]", lambda m: m.group(1).upper(), text)

    # [soft]текст[/soft] → добавим смягчающую интонацию (можно расширить)
    text = re.sub(r"\[soft\](.*?)\[/soft\]", r"\1...", text)

    # [laugh], [breathe], etc.
    text = re.sub(r"\[laugh\]", "*ха-ха*", text)
    text = re.sub(r"\[breathe\]", "*вдох*", text)

    return text.strip()




import time
import soundfile as sf
import streamlit as st
import numpy as np


def play_with_approx_sync(text, audio_path="output.wav"):
    """
    Приблизительная синхронизация текста с аудио (для моделей без alignments).
    """
    # Считаем длительность аудио
    audio_data, sr = sf.read(audio_path)
    duration_sec = len(audio_data) / sr

    # Разбиваем текст на слова
    words = text.strip().split()
    n = len(words)
    if n == 0:
        st.warning("Пустой текст.")
        return

    time_per_word = duration_sec / n

    # Показываем аудио
    st.audio(audio_path, format="audio/wav", autoplay=True)

    # Запуск подсветки
    placeholder = st.empty()

    for i in range(n):
        highlighted = ""
        for j, word in enumerate(words):
            if j == i:
                highlighted += f"**🟡 {word}** "
            else:
                highlighted += word + " "
        placeholder.markdown(highlighted.strip())
        time.sleep(time_per_word)

    st.success("Озвучка завершена!")



import soundfile as sf


def blend_speaker_wavs(wav1_path, wav2_path, blend_factor, output_path="blended_voice.wav"):
    """
    Смешивание двух wav-файлов по blend_factor (0.0 – 1.0)
    """
    audio1, sr1 = sf.read(wav1_path)
    audio2, sr2 = sf.read(wav2_path)

    if sr1 != sr2:
        raise ValueError("Sampling rates do not match")

    min_len = min(len(audio1), len(audio2))
    audio1 = audio1[:min_len]
    audio2 = audio2[:min_len]

    # Микшируем
    blended_audio = (1 - blend_factor) * audio1 + blend_factor * audio2
    sf.write(output_path, blended_audio, sr1)
    return output_path
