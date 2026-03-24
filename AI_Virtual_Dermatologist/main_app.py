import os, json, tempfile, urllib.parse
import gradio as gr
import cv2, numpy as np
from dotenv import load_dotenv
from groq import Groq
from camera_module import process_and_cleanup
from voice_input_module import record_audio, transcribe_with_whisper
from brain_of_the_doctor import analyze_health_symptoms
from voice_of_the_doctor import text_to_speech

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ELEVEN_API_KEY = os.getenv("ELEVENLABS_API_KEY")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
*,body,.gradio-container,.gr-button,input,textarea,select,label,span,p,h1,h2,h3{font-family:'Plus Jakarta Sans',sans-serif!important}
.gradio-container{background:linear-gradient(135deg,#f0f4ff,#e8edf5,#f5f7fb)!important;max-width:1440px!important;padding:20px!important}
.top-nav{background:linear-gradient(135deg,#1e3a5f,#2d5a8e);padding:18px 28px;border-radius:16px;margin-bottom:20px;display:flex;align-items:center;gap:16px;box-shadow:0 4px 20px rgba(30,58,95,.25)}
.top-nav .logo{width:44px;height:44px;background:rgba(255,255,255,.15);border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:1.5em}
.top-nav h1{margin:0;font-size:1.35em;font-weight:700;color:#fff}.top-nav p{margin:2px 0 0;font-size:.82em;color:rgba(255,255,255,.7)}
.top-nav .pill{margin-left:auto;background:rgba(74,222,128,.2);color:#4ade80;padding:5px 14px;border-radius:20px;font-size:.78em;font-weight:600;border:1px solid rgba(74,222,128,.3)}
.mc{background:#fff;border-radius:16px;padding:22px;box-shadow:0 1px 3px rgba(0,0,0,.04),0 4px 12px rgba(0,0,0,.03);border:1px solid rgba(226,232,240,.8);margin-bottom:14px}
.mc:hover{box-shadow:0 2px 8px rgba(0,0,0,.06),0 8px 24px rgba(0,0,0,.04)}
.mch{display:flex;align-items:center;gap:10px;margin-bottom:16px;padding-bottom:12px;border-bottom:1px solid #f1f5f9}
.mch h3{margin:0;font-size:.95em;font-weight:700;color:#1e293b}.mch .sub{font-size:.78em;color:#94a3b8;margin:1px 0 0}
.ci{width:36px;height:36px;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:1.1em;flex-shrink:0}
.ci-b{background:#eff6ff;color:#3b82f6}.ci-g{background:#f0fdf4;color:#22c55e}.ci-p{background:#faf5ff;color:#a855f7}.ci-o{background:#fff7ed;color:#f97316}.ci-t{background:#f0fdfa;color:#14b8a6}
.dc{background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:14px 16px;margin-bottom:10px}
.dl{font-size:.75em;font-weight:600;color:#64748b;text-transform:uppercase;letter-spacing:.5px;margin:0 0 6px}
.sb{display:inline-flex;align-items:center;gap:6px;padding:6px 16px;border-radius:8px;font-size:.8em;font-weight:700;letter-spacing:.4px;text-transform:uppercase}
.s-l{background:#dcfce7;color:#166534;border:1px solid #bbf7d0}.s-m{background:#fef9c3;color:#854d0e;border:1px solid #fde68a}
.s-h{background:#ffedd5;color:#9a3412;border:1px solid #fed7aa}.s-e{background:#fee2e2;color:#991b1b;border:1px solid #fecaca;animation:pr 2s infinite}
@keyframes pr{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.3)}50%{box-shadow:0 0 0 8px rgba(239,68,68,0)}}
.il{list-style:none;padding:0;margin:8px 0 0}.il li{padding:6px 10px;margin:4px 0;font-size:.88em;color:#475569;background:#f8fafc;border-radius:8px;line-height:1.4}
.il.r li{border-left:3px solid #22c55e}.il.m li{border-left:3px solid #a855f7}
.gradio-accordion{background:#fff!important;border:1px solid #e8ecf2!important;border-radius:14px!important;box-shadow:0 1px 3px rgba(0,0,0,.04)!important;margin-bottom:10px!important}
.gradio-textbox textarea,.gradio-textbox input{border-radius:10px!important;border:1.5px solid #e2e8f0!important;font-size:.9em!important}
.gradio-textbox textarea:focus,.gradio-textbox input:focus{border-color:#3b82f6!important;box-shadow:0 0 0 3px rgba(59,130,246,.1)!important}
.dr-btn{display:inline-flex;align-items:center;gap:8px;background:linear-gradient(135deg,#3b82f6,#2563eb);color:#fff!important;border:none;padding:12px 24px;border-radius:12px;font-size:.92em;font-weight:600;cursor:pointer;box-shadow:0 4px 14px rgba(37,99,235,.3);width:100%;justify-content:center}
.dr-btn:hover{transform:translateY(-1px);box-shadow:0 6px 20px rgba(37,99,235,.4)}
.med-footer{text-align:center;color:#94a3b8;font-size:.78em;line-height:1.5;margin-top:12px}
.chat-bubble{position:fixed!important;bottom:28px;right:28px;width:60px;height:60px;border-radius:50%;background:linear-gradient(135deg,#3b82f6,#2563eb);color:#fff;display:flex;align-items:center;justify-content:center;font-size:1.6em;cursor:pointer;box-shadow:0 6px 20px rgba(37,99,235,.4);z-index:999;border:none;transition:all .2s}
.chat-bubble:hover{transform:scale(1.1);box-shadow:0 8px 28px rgba(37,99,235,.5)}
.chat-panel{position:fixed!important;bottom:100px;right:28px;width:380px;max-height:500px;background:#fff;border-radius:16px;box-shadow:0 8px 40px rgba(0,0,0,.15);z-index:998;overflow:hidden;border:1px solid #e2e8f0}
.chat-header{background:linear-gradient(135deg,#1e3a5f,#2d5a8e);padding:16px 20px;color:#fff}
.chat-header h3{margin:0;font-size:1em;font-weight:600}.chat-header p{margin:2px 0 0;font-size:.78em;color:rgba(255,255,255,.7)}
"""

SEV_MAP = {
    "LOW":       ("s-l", "✅ Low Risk"),
    "MODERATE":  ("s-m", "⚠️ Moderate Risk"),
    "HIGH":      ("s-h", "🔶 High Risk"),
    "EMERGENCY": ("s-e", "🚨 Emergency"),
}

def _reset():
    return (gr.update(visible=False),)*5 + (gr.update(visible=False, value=""),)

def process_consultation(image, audio_path, location):
    if not audio_path:
        return ("Please record your symptoms first.", None, None, None, None) + _reset()
    try:
        b64 = None
        if image is not None:
            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False); tmp.close()
            cv2.imwrite(tmp.name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            b64 = process_and_cleanup(tmp.name)

        text, lang, err = transcribe_with_whisper(audio_path, GROQ_API_KEY)
        if err: return (f"STT Error: {err}", None, None, None, None) + _reset()

        diag, err2 = analyze_health_symptoms(b64, text, lang, GROQ_API_KEY)
        if err2: return (text, lang, f"Analysis Error: {err2}", None, None) + _reset()

        try:
            d = json.loads(diag)
            sev = d.get("severity_level", "UNKNOWN")
            conds = d.get("possible_conditions", []) or ([d["possible_condition"]] if "possible_condition" in d else [])
            expl = d.get("explanation", "")
            ra = d.get("recommended_actions", {})
            remedies, meds = ra.get("home_remedies", []), ra.get("medicines", [])
            em_act, follow = ra.get("emergency_action", ""), d.get("follow_up_question", "")

            sc, st = SEV_MAP.get(sev, ("s-l", sev))
            dr_note = "<p style='margin:8px 0 0;font-size:.88em;color:#92400e;font-weight:600'>👨‍⚕️ Doctor consultation recommended</p>" if ra.get("doctor_visit_recommended") else ""
            med_h = f"<div style='margin-top:16px'><div class='dl'>💊 Suggested Medicines</div><ul class='il m'>{''.join(f'<li>{m}</li>' for m in meds)}</ul></div>" if meds else ""
            em_h = f"<div style='margin-top:12px;padding:12px 16px;background:#fef2f2;border:1px solid #fecaca;border-radius:10px'><p style='margin:0;font-weight:700;color:#991b1b;font-size:.9em'>🚨 Emergency</p><p style='margin:4px 0 0;color:#7f1d1d;font-size:.88em'>{em_act}</p></div>" if em_act else ""

            diag_html = f"<div><div style='margin-bottom:14px'><span class='sb {sc}'>{st}</span>{dr_note}</div><div class='dc'><div class='dl'>🔬 Possible Conditions</div><p style='color:#334155;margin:0'>{', '.join(conds) or 'N/A'}</p></div><div style='margin-top:12px'><div class='dl'>📋 Explanation</div><p style='color:#475569;font-size:.9em;line-height:1.65;margin:6px 0 0'>{expl}</p></div>{med_h}{em_h}</div>"
            rem_h = f"<div><div class='dl'>✨ Home Remedies</div><ul class='il r'>{''.join(f'<li>{r}</li>' for r in remedies)}</ul></div>" if remedies else ""
            fup_h = f"<div style='margin-top:14px;padding:12px 14px;background:#f0f9ff;border-radius:10px;border:1px solid #bae6fd'><p style='margin:0;font-size:.82em;color:#0369a1;font-weight:600'>🗣️ Follow Up</p><p style='margin:4px 0 0;font-size:.88em;color:#0c4a6e'>{follow}</p></div>" if follow else ""
            treat_html = rem_h + fup_h or "<p style='color:#94a3b8;font-size:.88em'>No specific remedies suggested.</p>"
            speech = f"{expl} {follow}"
            show = sev in ["MODERATE", "HIGH"]
        except Exception:
            diag_html = f"<div class='dc'><div class='dl'>Raw Output</div><p style='color:#334155;margin:0'>{diag}</p></div>"
            treat_html = "<p style='color:#94a3b8'>Could not parse treatment.</p>"
            speech, show = diag, False

        tmp_a = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False); tmp_a.close()
        audio_out, _ = text_to_speech(speech, lang, tmp_a.name, ELEVEN_API_KEY)

        return (text, lang, diag_html, treat_html, audio_out,
                gr.update(visible=show), gr.update(visible=show), gr.update(visible=show),
                gr.update(visible=show), gr.update(visible=False), gr.update(visible=False, value=""))
    except Exception as e:
        return (f"System Error: {e}", None, None, None, None) + _reset()

def find_nearby_doctors(loc):
    if not loc:
        return gr.update(visible=True, value="<p style='color:#dc2626;font-weight:600;font-size:.9em'>⚠️ Enter your city/pincode first.</p>")
    url = f"https://www.google.com/maps/search/?api=1&query=doctors+near+{urllib.parse.quote(loc)}"
    return gr.update(visible=True, value=f"<div style='text-align:center;padding:12px 0'><button onclick=\"window.open('{url}','_blank')\" class='dr-btn'>🗺️ Open Nearby Doctors — {loc}</button></div>")

def handle_yes():
    return gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True)

def handle_no():
    return (gr.update(visible=False),)*5

# ── Chatbot follow-up ──
def chat_respond(message, history, chat_state):
    """Follow-up chat with AI doctor, seeded with diagnosis context."""
    if not message.strip():
        return history, chat_state
    client = Groq(api_key=GROQ_API_KEY)
    ctx = chat_state or "You are a helpful AI health assistant. The patient has already received an initial diagnosis. Answer their follow-up questions empathetically and concisely."
    msgs = [{"role": "system", "content": ctx}]
    for h in history:
        msgs.append({"role": "user", "content": h[0]})
        if h[1]: msgs.append({"role": "assistant", "content": h[1]})
    msgs.append({"role": "user", "content": message})
    try:
        resp = client.chat.completions.create(messages=msgs, model="llama-3.3-70b-versatile", temperature=0.4, max_completion_tokens=512, stream=False)
        reply = resp.choices[0].message.content
    except Exception as e:
        reply = f"Sorry, I encountered an error: {e}"
    history.append([message, reply])
    return history, chat_state

def toggle_chat(visible):
    return gr.update(visible=not visible), not visible

# ── UI ──
with gr.Blocks(theme=gr.themes.Base(), css=CSS, title="AI Health Triage") as app:
    gr.HTML('<div class="top-nav"><div class="logo">🏥</div><div><h1>AI Virtual Health Triage Assistant</h1><p>Real-time Multilingual Medical Analyzer</p></div><div class="pill">● Online</div></div>')

    with gr.Row(equal_height=False):
        with gr.Column(scale=3, min_width=280):
            gr.HTML('<div class="mc"><div class="mch"><div class="ci ci-b">👤</div><div><h3>Patient Input</h3><p class="sub">Upload image & record symptoms</p></div></div></div>')
            with gr.Accordion("📸 Upload Image (Optional)", open=True):
                cam_input = gr.Image(sources=["webcam","upload"], type="numpy", height=160, show_label=False)
            with gr.Accordion("🎤 Record Symptoms", open=True):
                audio_input = gr.Audio(sources=["microphone"], type="filepath", show_label=False)
            with gr.Accordion("📍 Location", open=True):
                location_input = gr.Textbox(placeholder="City or pincode...", show_label=False, container=False)
            submit_btn = gr.Button("🩺 Start Health Analysis", variant="primary", size="lg")
            audio_output = gr.Audio(label="🔊 Doctor's Response", autoplay=True)

        with gr.Column(scale=5, min_width=380):
            gr.HTML('<div class="mc"><div class="mch" style="margin-bottom:0;padding-bottom:0;border:none"><div class="ci ci-p">📋</div><div><h3>Consultation Results</h3><p class="sub">AI-powered assessment</p></div></div></div>')
            gr.HTML("<div class='dl' style='padding:0 4px;margin-top:4px'>📝 SYMPTOMS</div>")
            text_output = gr.Textbox(interactive=False, show_label=False, lines=2, placeholder="Transcribed symptoms...")
            gr.HTML("<div class='dl' style='padding:0 4px;margin-top:8px'>🌐 LANGUAGE</div>")
            lang_output = gr.Textbox(interactive=False, show_label=False, placeholder="Auto-detected...")
            gr.HTML('<div class="mc" style="margin-top:12px"><div class="mch" style="margin-bottom:0;padding-bottom:0;border:none"><div class="ci ci-o">🏥</div><div><h3>Health Assessment</h3><p class="sub">Severity & recommendations</p></div></div></div>')
            diagnosis_output = gr.HTML()

        with gr.Column(scale=3, min_width=260):
            gr.HTML('<div class="mc"><div class="mch" style="margin-bottom:0;padding-bottom:0;border:none"><div class="ci ci-g">💊</div><div><h3>Treatment Plan</h3><p class="sub">Remedies & care</p></div></div></div>')
            treatment_output = gr.HTML()
            with gr.Group(visible=False) as dr_card:
                gr.HTML('<div class="mc" style="border-left:3px solid #3b82f6;margin-bottom:0"><div class="mch" style="margin-bottom:0;padding-bottom:0;border:none"><div class="ci ci-t">🩺</div><div><h3>Doctor Recommendation</h3><p class="sub">Find doctors near you</p></div></div></div>')
                ask_dr_md = gr.Markdown("**Would you like help finding a nearby doctor?**", visible=False)
                with gr.Row():
                    yes_btn = gr.Button("✅ Yes", visible=False, variant="primary", size="sm")
                    no_btn = gr.Button("❌ No", visible=False, variant="secondary", size="sm")
                find_btn = gr.Button("🔍 Find Nearby Doctors", visible=False, variant="primary")
                dr_results = gr.HTML(visible=False)

    # ── Floating Chat Bubble + Chat Panel ──
    chat_visible = gr.State(False)
    chat_context = gr.State("")

    with gr.Group(visible=False, elem_classes="chat-panel") as chat_panel:
        gr.HTML('<div class="chat-header"><h3>💬 Follow-Up Chat</h3><p>Continue your conversation with AI Doctor</p></div>')
        chatbot = gr.Chatbot(height=280, show_label=False, bubble_full_width=False)
        with gr.Row():
            chat_input = gr.Textbox(placeholder="Ask a follow-up question...", show_label=False, container=False, scale=4)
            chat_send = gr.Button("Send", variant="primary", size="sm", scale=1)

    chat_toggle_btn = gr.Button("💬", elem_classes="chat-bubble", size="sm")

    # ── Event Wiring ──
    submit_btn.click(process_consultation, [cam_input, audio_input, location_input],
        [text_output, lang_output, diagnosis_output, treatment_output, audio_output, dr_card, ask_dr_md, yes_btn, no_btn, find_btn, dr_results])
    yes_btn.click(handle_yes, outputs=[ask_dr_md, yes_btn, no_btn, find_btn])
    no_btn.click(handle_no, outputs=[ask_dr_md, yes_btn, no_btn, find_btn, dr_card])
    find_btn.click(find_nearby_doctors, [location_input], [dr_results])

    chat_toggle_btn.click(toggle_chat, [chat_visible], [chat_panel, chat_visible])
    chat_send.click(chat_respond, [chat_input, chatbot, chat_context], [chatbot, chat_context]).then(lambda: "", outputs=[chat_input])
    chat_input.submit(chat_respond, [chat_input, chatbot, chat_context], [chatbot, chat_context]).then(lambda: "", outputs=[chat_input])

    gr.HTML('<div class="med-footer">⚠️ <b>Disclaimer:</b> AI triage simulation for educational use only. Consult a professional for serious conditions.</div>')

if __name__ == "__main__":
    app.launch(debug=True)
