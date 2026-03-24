import os
from groq import Groq
try:
    client = Groq(api_key=os.getenv('GROQ_API_KEY'))
    response = client.chat.completions.create(
        model='meta-llama/llama-4-scout-17b-16e-instruct',
        messages=[{
            'role': 'user', 
            'content': [
                {'type': 'text', 'text': 'What is in this image?'}, 
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='}}
            ]
        }]
    )
    print(f'SUCCESS: {response.choices[0].message.content}')
except Exception as e:
    print(f'ERROR TYPE: {type(e)}')
    print(f'ERROR MSG: {str(e)}')
    if hasattr(e, 'body'):
        print(f'ERROR BODY: {e.body}')
