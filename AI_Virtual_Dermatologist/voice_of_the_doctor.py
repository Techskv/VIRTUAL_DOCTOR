import os
from gtts import gTTS
try:
    from elevenlabs.client import ElevenLabs
    ELEVEN_AVAILABLE = True
except ImportError:
    ELEVEN_AVAILABLE = False

def normalize_lang_code(code):
    """Maps various language strings to ISO-639-1 for gTTS."""
    mapping = {
        'hindi': 'hi', 'hi': 'hi',
        'tamil': 'ta', 'ta': 'ta',
        'telegu': 'te', 'te': 'te',
        'kannada': 'kn', 'kn': 'kn',
        'malayalam': 'ml', 'ml': 'ml',
        'marathi': 'mr', 'mr': 'mr',
        'bengali': 'bn', 'bn': 'bn',
        'gujarati': 'gu', 'gu': 'gu',
        'punjabi': 'pa', 'pa': 'pa',
        'urdu': 'ur', 'ur': 'ur',
        'spanish': 'es', 'es': 'es',
        'french': 'fr', 'fr': 'fr',
        'german': 'de', 'de': 'de'
    }
    return mapping.get(str(code).lower(), 'en')

def text_to_speech(text, language_code, output_path, eleven_api_key=None):
    """
    Converts text to speech using ElevenLabs with gTTS fallback.
    """
    iso_code = normalize_lang_code(language_code)
    
    # Attempt ElevenLabs if key is provided and library is installed
    if ELEVEN_AVAILABLE and eleven_api_key:
        try:
            client = ElevenLabs(api_key=eleven_api_key)
            audio = client.generate(
                text=text,
                voice="Aria",
                model="eleven_multilingual_v2",
                output_format="mp3_22050_32"
            )
            
            with open(output_path, "wb") as f:
                for chunk in audio:
                    if chunk:
                        f.write(chunk)
            return output_path, None
        except Exception as e:
            print(f"ElevenLabs Error: {e}. Falling back to gTTS.")
            return text_to_speech_gtts(text, iso_code, output_path)
    else:
        return text_to_speech_gtts(text, iso_code, output_path)

def text_to_speech_gtts(text, language_code, output_path):
    """
    Standard Google Text-to-Speech fallback.
    """
    try:
        # gTTS uses ISO 639-1
        tts = gTTS(text=text, lang=language_code, slow=False)
        tts.save(output_path)
        return output_path, None
    except Exception as e:
        print(f"gTTS Error for {language_code}: {e}")
        try:
            tts = gTTS(text=text, lang='en', slow=False)
            tts.save(output_path)
            return output_path, None
        except Exception as ex:
            return None, str(ex)
