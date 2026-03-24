# AI Virtual Health Triage and Dermatologist Assistant: System Architecture and Implementation

**Author:** [USER Name / Team Name]  
**Date:** March 24, 2026

---

## Abstract
This document provides a detailed technical overview of the "AI Doctor" project, a real-time, multimodal health triage assistant. The system integrates advanced Large Language Models (LLMs), Speech-to-Text (STT), and Text-to-Speech (TTS) technologies to provide empathetic and multilingual medical assessments. The system specifically focuses on dermatological and general health symptoms triage through image and voice analysis.

---

## I. Introduction
The integration of Artificial Intelligence in healthcare has the potential to revolutionize primary triage. This project implements a unified health triage platform that allows patients to upload medical images and record symptoms. By utilizing high-performance multimodal models (Groq-integrated Llama 3/4), the system provides immediate, actionable health assessments, including severity classification and home remedy suggestions.

---

## II. System Architecture
The architecture is designed for low latency and high interactivity, utilizing a Gradio-based frontend and a modular backend integrated with various AI service providers.

### A. Workflow Diagram
```mermaid
graph TD
    A[Patient Input] --> B{Input Type}
    B -- Voice --> C[STT: Groq-Whisper Large]
    B -- Image --> D[Camera/Upload Module]
    C --> E[Brain Engine: Groq LLM]
    D --> E
    E --> F{Analysis Type}
    F -- Diagnosis --> G[JSON/HTML Formatted Response]
    F -- Severity --> H[Emergency/Warning System]
    G --> I[TTS: ElevenLabs/gTTS]
    I --> J[Voice Feedback to Patient]
    G --> K[Interactive Follow-up Chat]
```

---

## III. Code Modules and Descriptions

### 1. `gradio_app.py` (Root)
The primary entry point for the standard AI Doctor interface.
- **Role:** Handles core system integration (STT, Vision, TTS).
- **Important Sections:**
  - `process_inputs`: Main orchestrator for multi-modal processing.
  - `analyze_image_with_query`: Interface to `Groq` LLM with custom prompts.
  - `text_to_speech_with_elevenlabs`: High-quality voice generation with failover to `gTTS`.

### 2. `AI_Virtual_Dermatologist/main_app.py`
An advanced, feature-rich version of the triage system.
- **Role:** Implements a polished UI with "Health Triage" logic.
- **Important Sections:**
  - **CSS:** Custom `Plus Jakarta Sans` typography and modern "Glassmorphism" UI.
  - **Consultation Logic:** `process_consultation` parses complex JSON outputs to generate structured HTML components (Severity Pill, Remedies, Medication list).
  - **Floating Chat:** A secondary `gr.Chatbot` for empathetic follow-up questions.

### 3. `AI_Virtual_Dermatologist/brain_of_the_doctor.py` 
- **Role:** The "Logical Engine."
- **Specific Feature:** Multilingual support (`hi`, `ta`, `te`, `kn`, etc.).
- **Response Format:** Enforces strict JSON output for automated UI mapping.

### 4. `camera_module.py`
- **Role:** Image pre-processing.
- **Functionality:** Encodes images to Base64 and prepares them for multi-modal Large Language Models.

### 5. `voice_input_module.py`
- **Role:** Transcription service.
- **Functionality:** Interfaces with Groq's `whisper-large-v3` to provide high-fidelity transcriptions from audio files.

---

## IV. Technical Implementation Details

### A. API and Model Integration
| Service | Model / API | Purpose |
| :--- | :--- | :--- |
| **Groq (LPU)** | `llama-3.2-90b-vision-preview` | Multimodal Image + Text Analysis |
| **Groq (LPU)** | `llama-3.3-70b-versatile` | Text-only triage and Chatbot |
| **Groq (LPU)** | `whisper-large-v3` | Speech-to-Text (STT) |
| **ElevenLabs** | `eleven_turbo_v2` | High-fidelity Text-to-Speech (TTS) |
| **Google TTS** | `gTTS` | Failover TTS service |

### B. Prompt Engineering Strategy
The system utilizes a complex "System Prompt" that enforces:
1. **Roleplay:** "Professional, empathetic General Health Doctor."
2. **Severity Levels:** Low, Moderate, High, Emergency.
3. **Structured Output:** Mandatory JSON keys for consistency.
4. **Localization:** Script-specific instructions (e.g., Devanagari for Hindi).

---

## V. Advanced Features

### 1. Interactive Health Triage
Unlike standard bots, this system maps the `severity_level` to dynamic UI elements:
- `LOW`: Suggested home remedies.
- `HIGH/EMERGENCY`: Warning signals and a Google Maps integration for finding nearby medical professionals.

### 2. Dynamic Language Detection
The system automatically detects the patient's language from the audio input and adjusts the diagnosis output to match, ensuring accessibility across various demographics.

---

## VI. Conclusion and Future Research
The "AI Doctor" demonstrates the feasibility of low-latency AI triage. Future research will explore integration with Electronic Health Records (EHR) and the use of fine-tuned medical models for specific diagnostic accuracy.

---

## VII. References (API Documentation)
- Groq API Documentation: [https://console.groq.com/docs/](https://console.groq.com/docs/)
- ElevenLabs API Docs: [https://elevenlabs.io/docs/](https://elevenlabs.io/docs/)
- Gradio Documentation: [https://www.gradio.app/docs/](https://www.gradio.app/docs/)
