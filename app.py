# main.py
import os
import streamlit as st
import torch
import zipfile
import logging
from tts_utils import load_tts_model, synthesize_text_to_speech
from tts_utils import preprocess_text_with_tags
import pandas as pd
from datetime import datetime
from audio_record import audio_record_ui

from tts_utils import play_with_approx_sync

# Импортируем модуль cli из web под именем stcli
from streamlit.web import cli as stcli
# Импортируем модуль sys
import sys
# Из модуля streamlit импортируем модуль runtime
from streamlit import runtime

# Проверяем существование runtime
runtime.exists()

def main():
    if "history" not in st.session_state:
        st.session_state.history = []


    # --- Обход weights_only ошибки ---
    orig_torch_load = torch.load
    def torch_wrapper(*args, **kwargs):
        kwargs['weights_only'] = False
        return orig_torch_load(*args, **kwargs)
    torch.load = torch_wrapper

    st.set_page_config(page_title="🗣️ Русский TTS", layout="centered")

    # --- Модель ---
    from pathlib import Path

    @st.cache_resource
    def get_tts():
        base = Path(__file__).resolve().parent
        local_dir = base / "tts_models--multilingual--multi-dataset--xtts_v2"
        return load_tts_model(model_dir=str(local_dir), gpu=torch.cuda.is_available())

    tts = get_tts()

    # --- Интерфейс ---
    tab_main, tab_batch, tab_history, tab_dialogue, tab_bulk = st.tabs([
        "📝 Генерация текста", "📄 Озвучка файла", "📚 История", "🎭 Режим диалога", "📦 Пакетная генерация"
    ])




    # --- Первая вкладка ---
    with tab_main:
        st.title("🗣️ Синтез речи на русском")

        text_input = st.text_area("Введите текст:", "Привет! Как твои дела?", height=150)

        speed = st.slider("Скорость речи", 0.5, 2.0, 1.0, step=0.1)
        temperature = st.slider("Температура (выразительность)", 0.2, 1.5, 0.7, step=0.1)

        st.markdown("### 🎙️ Выбор голоса из папки `speakers/`")
        preset_speakers_dir = "speakers"
        preset_speakers = [f for f in os.listdir(preset_speakers_dir) if f.endswith(".wav")]
        selected_preset = st.selectbox("Выберите голос", preset_speakers) if preset_speakers else None
        preset_speaker_path = os.path.join(preset_speakers_dir, selected_preset) if selected_preset else None


        st.markdown("### 🧬 Клонирование своего голоса")
        uploaded_clone = st.file_uploader("Загрузите свой .wav", type=["wav"])
        if uploaded_clone:
            with open("clone.wav", "wb") as f:
                f.write(uploaded_clone.read())
            speaker_wav = "clone.wav"
        else:
            speaker_wav = preset_speaker_path

        with st.expander("🎤 Записать свой голос и сохранить"):
            audio_value = st.audio_input("Запишите голосовое сообщение, рекомендуется 40-60 секунд")

            if audio_value is not None:
                voice_name = st.text_input("Введите название для вашего голоса:")
                if voice_name:
                    if st.button("Сохранить голос"):
                        save_path = f"speakers/{voice_name}.wav"
                        with open(save_path, "wb") as f:
                            f.write(audio_value.getbuffer())
                        st.success(f"Ваш голос сохранен как {voice_name}.wav!")


        highlight_enabled = st.checkbox("🔁 Подсветка речи во время воспроизведения")



        if st.button("🔊 Синтезировать"):
            if not speaker_wav:
                st.warning("Пожалуйста, выберите или загрузите голос.")
            else:
                with st.spinner("Генерация..."):
                    if highlight_enabled:
                        output_path = "output.wav"
                        tts.tts_to_file(
                            text=text_input,
                            speaker_wav=speaker_wav,
                            file_path=output_path,
                            speed=speed,
                            temperature=temperature,
                            language="ru"
                        )
                        play_with_approx_sync(text_input, audio_path=output_path)
                    else:
                        out_path = synthesize_text_to_speech(tts, text_input, speaker_wav, speed, temperature)
                        st.audio(open(out_path, "rb").read(), format="audio/wav")
                        # Сохраняем в историю
                        st.session_state.history.append({
                            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "text": text_input[:100] + "..." if len(text_input) > 100 else text_input,
                            "voice": os.path.basename(speaker_wav),
                            "file": out_path,
                        })

    # --- Вторая вкладка ---
    with tab_batch:
        st.title("📄 Озвучка из текстового файла")

        uploaded_txt = st.file_uploader("Загрузите .txt файл", type=["txt"])
        speed = st.slider("Скорость речи", 0.5, 2.0, 1.0, step=0.1, key="batch_speed")
        temperature = st.slider("Температура", 0.2, 1.5, 0.7, step=0.1, key="batch_temp")

        selected_voice = st.selectbox("Голос", preset_speakers, key="batch_voice") if preset_speakers else None
        speaker_wav = os.path.join(preset_speakers_dir, selected_voice) if selected_voice else None

        if st.button("🎬 Озвучить файл"):
            if uploaded_txt is None:
                st.warning("Загрузите .txt файл.")
            elif not speaker_wav:
                st.warning("Выберите голос.")
            else:
                text = uploaded_txt.read().decode("utf-8")
                paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

                st.info(f"Найдено {len(paragraphs)} абзацев. Начинаем синтез...")

                audio_paths = []
                progress = st.progress(0, text="⏳ Начинаем озвучку...")

                for i, paragraph in enumerate(paragraphs):
                    out_name = f"output_part_{i+1}.wav"
                    synthesize_text_to_speech(
                        tts, paragraph, speaker_wav, speed, temperature, output_path=out_name
                    )
                    audio_paths.append(out_name)
                    progress.progress((i + 1) / len(paragraphs), text=f"✅ Озвучено {i+1} из {len(paragraphs)}")

                st.success("Озвучка завершена!")

                from pydub import AudioSegment

                final_audio = AudioSegment.empty()
                for path in audio_paths:
                    segment = AudioSegment.from_wav(path)
                    final_audio += segment

                final_output_path = "final_output.wav"
                final_audio.export(final_output_path, format="wav")

                st.audio(open(final_output_path, "rb").read(), format="audio/wav")

                st.download_button("📥 Скачать итоговый файл", data=open(final_output_path, "rb"),
                                   file_name="tts_output.wav")

                st.session_state.history.append({
                    "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "text": f"[TXT-файл: {uploaded_txt.name}] {paragraphs[0][:50]}...",
                    "voice": os.path.basename(speaker_wav),
                    "file": final_output_path,
                })

    with tab_history:
        st.title("📚 История синтеза")

        if not st.session_state.history:
            st.info("История пока пуста.")
        else:
            history_df = pd.DataFrame(st.session_state.history)
            st.dataframe(history_df[["datetime", "text", "voice"]], use_container_width=True)

            for i, row in enumerate(st.session_state.history):
                with st.expander(f"{row['datetime']} | {row['voice']}"):
                    # text_area с уникальным ключом
                    st.text_area(
                        "Текст запроса",
                        row["text"],
                        height=100,
                        disabled=True,
                        key=f"text_query_{i}"  # Уникальный ключ на основе индекса
                    )
                    st.audio(open(row["file"], "rb").read(), format="audio/wav")

                    # download_button с уникальным ключом
                    st.download_button(
                        f"📥 Скачать результат {i + 1}",
                        data=open(row["file"], "rb"),
                        file_name=f"tts_result_{i + 1}.wav",
                        key=f"download_{i}"  # Уникальный ключ для кнопки
                    )

    with tab_dialogue:
        st.title("🎭 Режим диалога")

        dialogue_input = st.text_area("Введите диалог:", value=
            "Анна: Привет! Как дела?\nБорис: Всё отлично. А у тебя?\nАнна: Тоже хорошо!", height=200)

        # Парсим диалог
        dialogue_lines = [line.strip() for line in dialogue_input.split("\n") if ":" in line]
        parsed_dialogue = []
        characters = set()

        for line in dialogue_lines:
            try:
                name, text = line.split(":", 1)
                name = name.strip()
                text = text.strip()
                parsed_dialogue.append((name, text))
                characters.add(name)
            except ValueError:
                continue

        if not parsed_dialogue:
            st.warning("Не удалось разобрать диалог. Убедитесь в формате: Имя: реплика")
        else:
            st.markdown("### 🎤 Выбор голосов для персонажей")
            character_voices = {}
            for char in sorted(characters):
                character_voices[char] = st.selectbox(
                    f"Голос для {char}", preset_speakers, key=f"voice_{char}"
                )

            speed = st.slider("Скорость речи", 0.5, 2.0, 1.0, step=0.1, key="dialogue_speed")
            temperature = st.slider("Температура", 0.2, 1.5, 0.7, step=0.1, key="dialogue_temp")

            if st.button("🎬 Озвучить диалог"):
                progress = st.progress(0, text="Генерация реплик...")
                audio_segments = []
                from pydub import AudioSegment

                for i, (char, phrase) in enumerate(parsed_dialogue):
                    voice_path = os.path.join(preset_speakers_dir, character_voices[char])
                    out_name = f"dialogue_part_{i+1}.wav"
                    synthesize_text_to_speech(
                        tts, phrase, speaker_wav=voice_path, speed=speed,
                        temperature=temperature, output_path=out_name
                    )
                    audio_segments.append(AudioSegment.from_wav(out_name))
                    progress.progress((i + 1) / len(parsed_dialogue), text=f"Озвучено {i+1} из {len(parsed_dialogue)}")

                final_dialogue = sum(audio_segments[1:], audio_segments[0]) if audio_segments else None

                if final_dialogue:
                    final_path = "dialogue_output.wav"
                    final_dialogue.export(final_path, format="wav")

                    st.success("Диалог готов!")
                    st.audio(open(final_path, "rb").read(), format="audio/wav")
                    st.download_button("📥 Скачать диалог", data=open(final_path, "rb"), file_name="dialogue.wav")

                    # Добавим в историю
                    preview_text = "; ".join([f"{char}: {txt}" for char, txt in parsed_dialogue[:2]])
                    st.session_state.history.append({
                        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "text": preview_text + ("..." if len(parsed_dialogue) > 2 else ""),
                        "voice": "Диалог",
                        "file": final_path
                    })

    with tab_bulk:
        st.title("📦 Пакетная генерация аудио")

        uploaded_files = st.file_uploader("Загрузите .txt файлы", type=["txt"], accept_multiple_files=True)

        use_same_voice = st.radio("Выбрать голос:", ["Один голос для всех", "Отдельный для каждого"])

        speaker_selections = {}
        if use_same_voice == "Один голос для всех":
            common_speaker = st.selectbox("Выберите голос", preset_speakers, key="bulk_common")
        else:
            for file in uploaded_files:
                speaker_selections[file.name] = st.selectbox(
                    f"Голос для {file.name}", preset_speakers, key=f"bulk_voice_{file.name}"
                )

        speed = st.slider("Скорость речи", 0.5, 2.0, 1.0, step=0.1, key="bulk_speed")
        temperature = st.slider("Температура", 0.2, 1.5, 0.7, step=0.1, key="bulk_temp")

        if st.button("🚀 Начать пакетную генерацию") and uploaded_files:
            output_dir = "bulk_outputs"
            os.makedirs(output_dir, exist_ok=True)

            zip_path = "tts_bulk_output.zip"
            with zipfile.ZipFile(zip_path, 'w') as zipf:
                progress = st.progress(0, text="Обработка файлов...")
                for idx, file in enumerate(uploaded_files):
                    text = file.read().decode("utf-8").strip()
                    filename_base = os.path.splitext(file.name)[0]

                    voice = (
                        os.path.join(preset_speakers_dir, common_speaker)
                        if use_same_voice == "Один голос для всех"
                        else os.path.join(preset_speakers_dir, speaker_selections[file.name])
                    )

                    out_path = os.path.join(output_dir, f"{filename_base}.wav")
                    synthesize_text_to_speech(
                        tts, text, speaker_wav=voice, speed=speed,
                        temperature=temperature, output_path=out_path
                    )

                    zipf.write(out_path, arcname=f"{filename_base}.wav")
                    progress.progress((idx + 1) / len(uploaded_files), text=f"{idx+1}/{len(uploaded_files)} обработано")

            st.success("Пакетная генерация завершена!")
            with open(zip_path, "rb") as f:
                st.download_button("📥 Скачать ZIP", data=f.read(), file_name="tts_results.zip", mime="application/zip")

            # Добавим в историю
            preview_names = ", ".join([f.name for f in uploaded_files[:3]])
            st.session_state.history.append({
                "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "text": f"[Пакет: {preview_names}]",
                "voice": "Один/Несколько",
                "file": zip_path,
            })

# Если скрипт запускается напрямую
if __name__ == '__main__':
    # Если runtime существует
    if runtime.exists():
        # Вызываем функцию main()
        main()
    # Если runtime не существует
    else:
        # Устанавливаем аргументы командной строки
        sys.argv = ["streamlit", "run", sys.argv[0]]
        # Выходим из программы с помощью функции main() из модуля stcli
        sys.exit(stcli.main())
