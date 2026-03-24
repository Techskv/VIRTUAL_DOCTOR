import os
from groq import Groq
import speech_recognition as sr
from pydub import AudioSegment
from io import BytesIO

def record_audio(output_path, timeout=10, phrase_time_limit=None):
    """
    Records audio from the microphone and saves as an MP3.
    """
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            # Record the audio
            audio_data = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            
            # Convert to MP3
            wav_data = audio_data.get_wav_data()
            audio_segment = AudioSegment.from_wav(BytesIO(wav_data))
            audio_segment.export(output_path, format="mp3", bitrate="128k")
            return output_path, None
    except Exception as e:
        return None, str(e)

def transcribe_with_whisper(audio_path, api_key):
    """
    Transcribes audio using Groq's Whisper model and detects language.
    """
    try:
        client = Groq(api_key=api_key)
        audio_file = open(audio_path, "rb")
        
        # We don't specify language to allow automatic detection
        transcription = client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=audio_file,
            response_format="verbose_json" # verbose_json gives us the language
        )
        audio_file.close() # Close it immediately
        
        # Handle transformation of response object to dict if needed
        if hasattr(transcription, 'model_dump'):
            trans_dict = transcription.model_dump()
        else:
            trans_dict = dict(transcription)

        detected_language = trans_dict.get('language', 'en')
        transcribed_text = trans_dict.get('text', '')
        
        return transcribed_text, detected_language, None
    except Exception as e:
        return None, None, str(e)
    finally:
        # Privacy: cleanup audio file
        try:
            if os.path.exists(audio_path):
                os.remove(audio_path)
        except:
            pass # Ignore cleanup errors in logs for better UX
