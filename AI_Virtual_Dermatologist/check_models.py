from groq import Groq
import os

client = Groq(api_key=os.getenv('GROQ_API_KEY'))
tests = ['llama-3.2-11b-vision-preview', 'llama-3.2-90b-vision-preview', 'llama-3.1-8b-instant']

for model in tests:
    try:
        client.chat.completions.create(
            model=model,
            messages=[{'role': 'user', 'content': 'hi'}],
            max_tokens=1
        )
        print(f"✅ {model} is ACTIVE")
    except Exception as e:
        print(f"❌ {model} failed: {e}")
