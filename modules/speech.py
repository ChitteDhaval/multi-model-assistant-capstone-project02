"""
Module 1 - Speech Processing
Handles Speech-to-Text (Groq Whisper) and Text-to-Speech (gTTS)
"""

import os
import tempfile
from groq import Groq
from gtts import gTTS
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def speech_to_text(audio_path):
    """Convert speech to text using Groq Whisper API"""
    try:
        with open(audio_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=audio_file,
                language="en",
            )
        return transcription.text
    except Exception as e:
        return f"Error in speech recognition: {str(e)}"


def text_to_speech(text):
    """Convert text to speech using gTTS"""
    try:
        tts = gTTS(text=text, lang="en", slow=False)
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(temp_file.name)
        return temp_file.name
    except Exception as e:
        print(f"Error in text-to-speech: {str(e)}")
        return None


def get_llm_response(text):
    """Get a response from Groq LLM for a given text query"""
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful, friendly AI assistant. Provide clear, concise, and accurate answers. Keep responses under 200 words unless the question requires more detail.",
                },
                {"role": "user", "content": text},
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.7,
            max_tokens=1024,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Error getting response: {str(e)}"
