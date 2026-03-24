import os
from groq import Groq
try:
    client = Groq(api_key=os.getenv('GROQ_API_KEY'))
    client.chat.completions.create(
        model='llama-3.3-70b-versatile',
        messages=[{
            'role': 'user', 
            'content': [
                {'type': 'text', 'text': 'hi'}, 
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='}}
            ]
        }]
    )
    print('SUCCESS')
except Exception as e:
    print(f'ERROR: {e}')
