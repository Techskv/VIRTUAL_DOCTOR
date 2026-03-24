from groq import Groq
import os

client = Groq(api_key=os.getenv('GROQ_API_KEY'))
models = client.models.list().data

print("Checking models for vision support...")
for m in models:
    try:
        # Mini test with a tiny pixel image
        client.chat.completions.create(
            model=m.id,
            messages=[{
                'role': 'user', 
                'content': [
                    {'type': 'text', 'text': 'hi'}, 
                    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='}}
                ]
            }],
            max_tokens=1
        )
        print(f"✅ {m.id} SUPPORTS VISION")
    except Exception as e:
        # Check if error is specifically about parameters or model capabilities
        err_msg = str(e).lower()
        if "unknown parameter" in err_msg or "not support" in err_msg or "content[1].type" in err_msg:
            continue # Text only
        else:
            print(f"❓ {m.id} - Possible support but failed: {e}")
