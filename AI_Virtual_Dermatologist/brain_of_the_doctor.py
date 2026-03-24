from groq import Groq

LANGS = {
    'hi':'Hindi/Devanagari','hindi':'Hindi/Devanagari','ta':'Tamil/Tamil','tamil':'Tamil/Tamil',
    'te':'Telugu/Telugu','telugu':'Telugu/Telugu','kn':'Kannada/Kannada','kannada':'Kannada/Kannada',
    'ml':'Malayalam/Malayalam','malayalam':'Malayalam/Malayalam','mr':'Marathi/Devanagari','marathi':'Marathi/Devanagari',
    'bn':'Bengali/Bengali','bengali':'Bengali/Bengali','gu':'Gujarati/Gujarati','gujarati':'Gujarati/Gujarati',
    'pa':'Punjabi/Gurmukhi','punjabi':'Punjabi/Gurmukhi','ur':'Urdu/Urdu','urdu':'Urdu/Urdu','en':'English/Latin'
}

def analyze_health_symptoms(image_base64, query, language_code, api_key):
    client = Groq(api_key=api_key)
    lc = str(language_code).lower()
    info = LANGS.get(lc)
    if not info:
        info = next((v for k,v in LANGS.items() if lc.startswith(k)), LANGS['en'])
    lang, script = info.split('/')

    try:
        prompt = f"""You are a professional, empathetic General Health Doctor.
CRITICAL: 1) Speak ONLY in {lang}. 2) Use {script.upper()} script. 3) No English in JSON values.
Classify severity: "LOW","MODERATE","HIGH","EMERGENCY".
- LOW: home remedies + OTC medicines, no doctor needed.
- MODERATE: medicines + recommend doctor visit.
- HIGH: strongly recommend doctor.
- EMERGENCY: urgent warning, no home remedies, immediate hospital.
Output ONLY valid JSON:
{{"severity_level":"LOW|MODERATE|HIGH|EMERGENCY","possible_conditions":["..."],"explanation":"...","recommended_actions":{{"home_remedies":["..."],"medicines":["..."],"doctor_visit_recommended":true/false,"emergency_action":"..."}},"follow_up_question":"..."}}"""

        if image_base64:
            msg = [{"type":"text","text":f"Symptoms: '{query}'. Analyze symptoms+image. Output ONLY JSON."},
                   {"type":"image_url","image_url":{"url":f"data:image/jpeg;base64,{image_base64}"}}]
            model = "llama-3.2-90b-vision-preview"
            resp = client.chat.completions.create(messages=[{"role":"system","content":prompt},{"role":"user","content":msg}],
                model=model, temperature=0.3, max_completion_tokens=1024, stream=False)
        else:
            msg = f"Symptoms: '{query}'. Provide assessment. Output ONLY JSON."
            model = "llama-3.3-70b-versatile"
            resp = client.chat.completions.create(messages=[{"role":"system","content":prompt},{"role":"user","content":msg}],
                model=model, temperature=0.3, max_completion_tokens=1024, response_format={"type":"json_object"}, stream=False)

        out = resp.choices[0].message.content.strip()
        for tag in ["```json","```"]:
            if out.startswith(tag): out = out[len(tag):]
        if out.endswith("```"): out = out[:-3]
        return out.strip(), None
    except Exception as e:
        return None, str(e)
