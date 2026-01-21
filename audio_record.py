import streamlit as st



def audio_record_ui():
    audio_value = st.audio_input("Record a voice message")

    if audio_value:
        st.audio(audio_value)

