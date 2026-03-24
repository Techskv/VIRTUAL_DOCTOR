from groq import Groq
import os

client = Groq(api_key=os.getenv('GROQ_API_KEY'))

try:
    response = client.chat.completions.create(
        model='meta-llama/llama-4-maverick-17b-128e-instruct',
        messages=[{
            'role': 'user', 
            'content': [
                {'type': 'text', 'text': 'Describe the image.'}, 
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='}}
            ]
        }],
        max_tokens=50
    )
    print(f"SUCCESS: {response.choices[0].message.content}")
except Exception as e:
    print(f"ERROR: {e}")
    if hasattr(e, 'body'):
        print(f"BODY: {e.body}")
