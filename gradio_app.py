"""AI Doctor Assistant — Single-Page Multimodal Skin Consultation UI.

Clean clinical SaaS layout:
- Top navigation bar with product identity, Local Skin AI privacy pill, and language selector.
- Aligned two-column workspace: Patient Input (left) | AI Consultation (right).
- Reuses local TFLite skin_classifier, Groq Whisper STT, Groq text LLM, and gTTS.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
import gradio as gr

from brain_of_the_doctor import generate_consultation
from skin_classifier import ModelNotConfiguredError, predict_skin_condition
from voice_of_the_doctor import text_to_speech_with_gtts
from voice_of_the_patient import transcribe_with_groq

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

SKIN_DISCLAIMER = (
    "Educational research prototype. Not clinically validated. "
    "This result is not a medical diagnosis and must not replace professional medical advice."
)

CLINICAL_CSS = """
html, body, gradio-app, .gradio-container {
    background: #f4f8fc !important;
    color: #0f172a !important;
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    overflow-x: hidden !important;
    max-width: 100vw !important;
    box-sizing: border-box !important;
}
.gradio-container *, .gradio-container *::before, .gradio-container *::after {
    box-sizing: border-box !important;
}
.gradio-container, .gradio-container .main, .gradio-container .wrap, .gradio-container .contain {
    max-width: 1240px !important;
    width: 100% !important;
    min-width: 0 !important;
    margin: 0 auto !important;
}
.gradio-container {
    padding: 16px 20px 28px 20px !important;
}
.topbar-grid {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) 260px !important;
    gap: 16px !important;
    align-items: center !important;
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 14px !important;
    padding: 16px 20px !important;
    margin-bottom: 18px !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
}
.brand-title { font-size: 1.35rem; font-weight: 700; color: #0f172a; margin: 0; line-height: 1.25; }
.brand-sub { font-size: 0.9rem; color: #475569; margin: 2px 0 0 0; }
.pill-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
.pill {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 0.78rem; font-weight: 600; padding: 3px 10px; border-radius: 999px;
}
.pill-blue { background: #e0f2fe; color: #0369a1; border: 1px solid #bae6fd; }
.pill-green { background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }
.pill-slate { background: #f1f5f9; color: #334155; border: 1px solid #e2e8f0; }

.consult-grid {
    display: grid !important;
    grid-template-columns: minmax(0, 5fr) minmax(0, 7fr) !important;
    gap: 20px !important;
    align-items: start !important;
    width: 100% !important;
}
.panel-surface {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 14px !important;
    padding: 18px !important;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04) !important;
    min-width: 0 !important;
    width: 100% !important;
}
.panel-surface > .block, .panel-surface .form {
    box-shadow: none !important;
}
.panel-surface img {
    max-width: 100% !important;
    object-fit: contain !important;
}
.panel-heading {
    font-size: 1.04rem; font-weight: 700; color: #0f172a;
    border-bottom: 1px solid #f1f5f9; padding-bottom: 8px; margin: 0 0 12px 0;
}
.sub-divider { border-top: 1px solid #e2e8f0; margin: 14px 0 10px 0; padding-top: 12px; }
.empty-state {
    border: 1.5px dashed #cbd5e1;
    border-radius: 12px;
    padding: 40px 20px;
    text-align: center;
    background: #f8fafc;
}
.empty-state h3 { color: #0f172a; margin: 12px 0 6px 0; font-size: 1.12rem; font-weight: 600; }
.empty-state p { color: #475569; margin: 0 auto 14px auto; max-width: 440px; font-size: 0.9rem; line-height: 1.5; }
.step-list {
    display: inline-block; text-align: left; font-size: 0.86rem; color: #334155;
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 16px;
}
.disclaimer-bar {
    background: #eff6ff; border: 1px solid #bfdbfe; border-left: 4px solid #0284c7;
    border-radius: 10px; padding: 10px 14px; color: #1e293b; font-size: 0.85rem; margin-top: 16px;
}

@media (max-width: 1024px) {
    .consult-grid {
        grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr) !important;
        gap: 14px !important;
    }
}

@media (max-width: 820px) {
    .gradio-container {
        padding: 8px 10px 20px 10px !important;
        max-width: 100vw !important;
    }
    .topbar-grid {
        grid-template-columns: minmax(0, 1fr) !important;
        gap: 10px !important;
        padding: 14px !important;
    }
    .consult-grid {
        grid-template-columns: minmax(0, 1fr) !important;
        gap: 14px !important;
    }
    .panel-surface {
        padding: 14px !important;
        min-width: 0 !important;
        max-width: 100% !important;
    }
    .panel-surface .block, .panel-surface .wrap, .panel-surface .form {
        min-width: 0 !important;
        max-width: 100% !important;
    }
    button.primary, button.secondary {
        width: 100% !important;
        min-height: 44px !important;
    }
}
"""

EMPTY_STATE_HTML = """
<div class="empty-state">
  <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#0284c7" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
    <path d="M9 12h6"></path><path d="M12 9v6"></path>
  </svg>
  <h3>Your consultation results will appear here.</h3>
  <p>Upload a skin photograph and record or type your symptoms on the left, then click <b>Analyze My Condition</b>.</p>
  <div class="step-list">
    1. <b>Local Skin AI:</b> Offline TFLite gate &amp; 5-class recognition.<br/>
    2. <b>Voice &amp; Symptoms:</b> Editable Bangla / English transcription.<br/>
    3. <b>Structured Guidance:</b> Combined consultation &amp; voice explanation.
  </div>
</div>
"""


def _lang_code(choice: str) -> str:
    if choice and ("বাংলা" in choice or choice.lower().startswith("bn")):
        return "bn"
    if choice and choice.lower().startswith("en"):
        return "en"
    return "auto"


def on_image_change(image_filepath: str | None) -> str:
    if not image_filepath:
        return "Supported: JPG, JPEG, PNG, WEBP. Use bright lighting and sharp focus."
    return f"Selected image: `{Path(image_filepath).name}`"


def handle_transcribe_voice(audio_filepath: str | None, current_text: str, lang_choice: str):
    """Transcribe microphone/uploaded audio into the editable symptom box."""
    if not audio_filepath:
        return current_text, "Please record or upload audio before transcribing."

    lang = _lang_code(lang_choice)
    try:
        transcript = transcribe_with_groq(
            stt_model="whisper-large-v3",
            audio_filepath=audio_filepath,
            language=None if lang == "auto" else lang,
        )
    except Exception as exc:
        return current_text, f"Transcription unavailable: {exc}"

    if not transcript:
        return current_text, "No speech detected in the recording. Please try again or type your symptoms."

    combined = f"{current_text.strip()}\n{transcript}".strip() if (current_text or "").strip() else transcript
    return combined, "Voice transcribed. Review or edit your symptoms below before submitting."


def handle_analyze_condition(
    image_filepath: str | None,
    symptoms_text: str,
    lang_choice: str,
    progress=gr.Progress(),
):
    """Unified consultation workflow: Local TFLite -> Groq Text LLM -> gTTS."""
    symptoms = (symptoms_text or "").strip()
    if not image_filepath or not symptoms:
        missing = []
        if not image_filepath:
            missing.append("a skin image")
        if not symptoms:
            missing.append("a symptom description")
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            f"Please provide {' and '.join(missing)} before starting analysis.",
            "",
            {},
            "",
            "",
            "",
            "",
            None,
        )

    progress(0.25, desc="Running local TFLite skin gate & classifier...")
    try:
        pred = predict_skin_condition(image_filepath)
    except ModelNotConfiguredError as exc:
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            f"Model configuration error: {exc}",
            "",
            {},
            "",
            "",
            "",
            "",
            None,
        )
    except Exception as exc:
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            f"Image analysis error ({type(exc).__name__}).",
            "",
            {},
            "",
            "",
            "",
            "",
            None,
        )

    if pred.decision == "ACCEPT":
        skin_md = "\n".join([
            "**Status:** `ACCEPT` — Skin detected & confidence thresholds passed",
            f"- **Predicted Condition:** `{pred.predicted_class}`",
            f"- **Calibrated Confidence:** `{pred.confidence:.1%}` | **Skin Gate:** `{pred.skin_probability:.1%}`",
            f"- **Margin:** `{pred.margin:.3f}` | **Entropy:** `{pred.entropy:.3f}`",
            *([f"- **Data-Limited Notice:** {pred.data_limited_warning}"] if pred.data_limited_warning else []),
        ])
    else:
        skin_md = "\n".join([
            "**Status:** `REJECT` — Inconclusive (no disease selected)",
            f"- **Rejection Reason:** {pred.rejection_reason}",
            f"- **Skin Gate:** `{pred.skin_probability:.1%}` | **Top Confidence:** `{pred.confidence:.1%}`",
            f"- **Margin:** `{pred.margin:.3f}` | **Entropy:** `{pred.entropy:.3f}`",
        ])

    progress(0.55, desc="Generating consultation (Groq Text LLM)...")
    consult = generate_consultation(pred.to_dict(), symptoms, language=_lang_code(lang_choice))
    probs_dict = {k: round(float(v), 4) for k, v in pred.class_probabilities.items()}
    symptom_md = consult["symptom_assessment"]
    combined_md = consult["combined_consultation"]
    next_steps_md = consult["recommended_next_steps"]
    spoken_text = consult["spoken_response"]

    progress(0.85, desc="Synthesizing voice response (gTTS)...")
    audio_path = None
    if consult.get("llm_ok"):
        status_msg = "Consultation complete (Local TFLite + Groq Text LLM + gTTS)."
    else:
        status_msg = f"Local skin analysis complete ({consult.get('error') or 'LLM unavailable'})."
    try:
        audio_path = text_to_speech_with_gtts(spoken_text, language=_lang_code(lang_choice), autoplay=False)
    except Exception as exc:
        status_msg = f"{status_msg} (Voice playback unavailable: {type(exc).__name__})"

    return (
        gr.update(visible=False),
        gr.update(visible=True),
        status_msg,
        skin_md,
        probs_dict,
        symptom_md,
        combined_md,
        next_steps_md,
        spoken_text,
        audio_path,
    )


def handle_regenerate_voice(spoken_text: str, lang_choice: str):
    if not (spoken_text or "").strip():
        return None, "No spoken consultation text available yet."
    try:
        audio_path = text_to_speech_with_gtts(spoken_text, language=_lang_code(lang_choice), autoplay=False)
        return audio_path, "Voice response regenerated."
    except Exception as exc:
        return None, f"Voice synthesis unavailable ({type(exc).__name__})."


def build_app() -> gr.Blocks:
    with gr.Blocks(title="AI Doctor Assistant") as demo:
        # ---- Top Navigation Bar ----
        with gr.Row(elem_classes=["topbar-grid"]):
            with gr.Column(scale=4, min_width=0):
                gr.HTML(
                    """
                    <div>
                      <h1 class="brand-title">AI Doctor Assistant</h1>
                      <p class="brand-sub">AI-Powered Skin Consultation</p>
                      <div class="pill-row">
                        <span class="pill pill-blue">Local Skin AI (TFLite Offline)</span>
                        <span class="pill pill-green">System Ready</span>
                        <span class="pill pill-slate">Educational Research Prototype</span>
                      </div>
                    </div>
                    """
                )
            with gr.Column(scale=1, min_width=0):
                lang_selector = gr.Dropdown(
                    choices=["Auto (বাংলা / English)", "English", "বাংলা (Bangla)"],
                    value="Auto (বাংলা / English)",
                    label="Language / ভাষা",
                )

        # ---- Main Aligned Two-Column Consultation Workspace ----
        with gr.Row(equal_height=False, elem_classes=["consult-grid"]):
            # LEFT COLUMN: Patient Input
            with gr.Column(scale=5, min_width=0, elem_classes=["panel-surface"]):
                gr.HTML('<div class="panel-heading">Patient Input</div>')

                skin_image = gr.Image(
                    sources=["upload"],
                    type="filepath",
                    label="1. Skin Photograph (JPG, JPEG, PNG, WEBP)",
                    height=240,
                )
                image_filename = gr.Markdown("Supported: JPG, JPEG, PNG, WEBP. Use bright lighting and sharp focus.")

                gr.HTML('<div class="sub-divider"></div>')
                voice_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="2. Voice Symptoms (Bangla / English)",
                )
                transcribe_btn = gr.Button("Transcribe Voice to Symptoms", variant="secondary")

                gr.HTML('<div class="sub-divider"></div>')
                symptoms_box = gr.Textbox(
                    label="3. Symptom Description (Editable)",
                    placeholder="e.g., আমার হাতে কয়েকদিন ধরে চুলকানি ও লালচে দাগ... or Itchy red patch on arm for 4 days...",
                    lines=3,
                )
                analyze_btn = gr.Button("Analyze My Condition", variant="primary", size="lg")
                status_box = gr.Textbox(label="Status", value="Ready.", interactive=False)

            # RIGHT COLUMN: Consultation Results
            with gr.Column(scale=7, min_width=0, elem_classes=["panel-surface"]):
                gr.HTML('<div class="panel-heading">Consultation Results</div>')

                empty_panel = gr.HTML(EMPTY_STATE_HTML, visible=True)

                with gr.Column(visible=False) as results_panel:
                    gr.Markdown("#### 1. AI Skin Recognition (Local TFLite)")
                    skin_result_md = gr.Markdown()
                    skin_probs_lbl = gr.Label(num_top_classes=5, label="5-Class Calibrated Probabilities")

                    gr.HTML('<div class="sub-divider"></div>')
                    gr.Markdown("#### 2. Symptom Assessment")
                    symptom_assess_md = gr.Markdown()

                    gr.HTML('<div class="sub-divider"></div>')
                    gr.Markdown("#### 3. Combined Consultation")
                    combined_consult_md = gr.Markdown()

                    gr.HTML('<div class="sub-divider"></div>')
                    gr.Markdown("#### 4. Recommended Next Steps & Safety")
                    next_steps_md = gr.Markdown()

                    gr.HTML('<div class="sub-divider"></div>')
                    gr.Markdown("#### 5. Voice Doctor Response")
                    doctor_audio = gr.Audio(label="Doctor Voice Playback", type="filepath", interactive=False)
                    spoken_text_box = gr.Textbox(label="Spoken Consultation Text", interactive=False, lines=3)
                    regen_voice_btn = gr.Button("Regenerate Voice Response", variant="secondary")

        gr.HTML(f"<div class='disclaimer-bar'><b>Medical Disclaimer:</b> {SKIN_DISCLAIMER}</div>")

        skin_image.change(fn=on_image_change, inputs=[skin_image], outputs=[image_filename])
        transcribe_btn.click(
            fn=handle_transcribe_voice,
            inputs=[voice_input, symptoms_box, lang_selector],
            outputs=[symptoms_box, status_box],
        )
        analyze_btn.click(
            fn=handle_analyze_condition,
            inputs=[skin_image, symptoms_box, lang_selector],
            outputs=[
                empty_panel,
                results_panel,
                status_box,
                skin_result_md,
                skin_probs_lbl,
                symptom_assess_md,
                combined_consult_md,
                next_steps_md,
                spoken_text_box,
                doctor_audio,
            ],
            concurrency_limit=1,
        )
        regen_voice_btn.click(
            fn=handle_regenerate_voice,
            inputs=[spoken_text_box, lang_selector],
            outputs=[doctor_audio, status_box],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        share=False,
        theme=gr.themes.Soft(primary_hue="sky", secondary_hue="cyan"),
        css=CLINICAL_CSS,
    )
