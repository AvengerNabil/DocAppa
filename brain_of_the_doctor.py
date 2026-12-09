"""Text-only patient health chat backend (Workflow A).

NOTE: External vision APIs (Groq Vision, etc.) are intentionally disabled.
Skin image analysis is handled exclusively by the local TFLite skin_classifier package.
"""

from __future__ import annotations

import json
import os
import re

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

DEFAULT_CHAT_MODEL = "openai/gpt-oss-120b"


def get_chat_model(model: str | None = None) -> str:
    return (model or os.environ.get("GROQ_CHAT_MODEL") or DEFAULT_CHAT_MODEL).strip()

CHAT_SYSTEM_PROMPT = """You are a helpful, empathetic, cautious AI health information assistant for educational and research purposes.
Rules you must follow:
1. Language & Natural Tone: Match the user's language preference. If they write in Bangla (বাংলা), respond in natural, polished Standard Bengali (প্রমিত বাংলা) addressing the patient respectfully as "আপনি", without awkward English words in parentheses. If they write in English, respond in warm, clear clinical English.
2. Formatting (Speak-Friendly): Write in short, clear conversational paragraphs. NEVER use Markdown tables (| ... |), horizontal rules (---), or ### headings, because responses may also be read aloud as doctor voice playback. You may use simple numbered points only when asking 1-3 brief clarifying questions.
3. Safety: Never claim to provide a confirmed medical diagnosis, prescribe prescription-only medication, or replace a licensed doctor.
4. Guidance: Give balanced general health information, ask 1-3 brief clarifying follow-up questions when helpful, and suggest safe next steps (e.g., consulting a qualified physician or dermatologist).
5. Emergencies: If symptoms suggest a medical emergency (such as chest pain, trouble breathing, severe allergic swelling, uncontrolled bleeding, fainting, or high fever with confusion), clearly advise seeking urgent/emergency medical care immediately.
6. Keep responses concise, natural, and reassuring."""


def get_api_key(name: str) -> str | None:
    return os.environ.get(name)


def detect_language_hint(text: str, preference: str = "auto") -> str:
    if preference and preference.lower() not in ("auto", "detect"):
        if preference.lower().startswith("bn") or "বাংলা" in preference:
            return "Bangla"
        return "English"
    if re.search(r"[\u0980-\u09FF]", text or ""):
        return "Bangla"
    return "match user's language (English or Banglish)"


def chat_with_doctor(
    user_message: str,
    history: list[dict[str, str]] | None = None,
    language: str = "auto",
    model: str | None = None,
) -> str:
    """Text-only patient symptom guidance using Groq LLM (never processes images)."""
    msg = (user_message or "").strip()
    if not msg:
        return "Please enter or record your symptoms so I can provide general health information."

    api_key = get_api_key("GROQ_API_KEY")
    if not api_key:
        return (
            "Chat backend is not configured: GROQ_API_KEY is missing. "
            "Add GROQ_API_KEY to your .env file to enable Patient Chat & Voice."
        )

    from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq

    active_model = get_chat_model(model)
    lang_hint = detect_language_hint(msg, language)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": f"{CHAT_SYSTEM_PROMPT}\nPreferred response language: {lang_hint}."}
    ]
    for turn in (history or [])[-8:]:
        role = turn.get("role")
        content = turn.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content.strip()})
    messages.append({"role": "user", "content": msg})

    try:
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=active_model,
            messages=messages,
            temperature=0.3,
            max_tokens=600,
        )
        reply = (completion.choices[0].message.content or "").strip()
        if not reply:
            return "I could not generate a response right now. Please try again or consult a healthcare professional."
        return reply
    except APIStatusError as exc:
        code = getattr(exc, "status_code", None)
        if code == 401:
            return "Authentication error (HTTP 401): Please verify your GROQ_API_KEY in .env."
        if code == 403:
            return "Access denied (HTTP 403): Your Groq account does not have permission for this request."
        if code == 404:
            return f"Model unavailable (HTTP 404): '{active_model}' was not found or is not enabled on your Groq account."
        if code == 429:
            return "Rate limit reached (HTTP 429): Groq API quota or requests-per-minute exceeded. Please wait and retry."
        return f"Groq API error (HTTP {code}): Unable to complete the chat request right now."
    except (APIConnectionError, APITimeoutError):
        return "Network error: Unable to reach the Groq API. Please check your internet connection."
    except Exception as exc:
        return f"Chat service error ({type(exc).__name__}): Unable to complete the request right now."


def analyze_image_with_query(*args, **kwargs):
    """Disabled: external vision APIs must never be used for skin image analysis."""
    raise RuntimeError(
        "External vision APIs are disabled. Use skin_classifier.predict_skin_condition() for local TFLite skin analysis."
    )


CONSULTATION_SYSTEM_PROMPT = """You are a cautious, respectful AI healthcare information assistant in a research prototype.
You receive:
1. The output of a LOCAL offline TFLite skin image model (5 classes: Acne, Eczema, Psoriasis, Seborrheic Dermatitis, Tinea; plus Gate & uncertainty thresholds).
2. The patient's self-reported symptoms.

STRICT CLINICAL & SAFETY RULES:
- NEVER claim you personally viewed or analyzed the image; always attribute image findings to the local AI skin model.
- NEVER override a REJECT decision. If decision == "REJECT", state clearly that the image could not be classified reliably and recommend a dermatologist or clearer photo; do NOT invent a disease.
- NEVER present any prediction as a confirmed medical diagnosis or claim to be a licensed human doctor.
- MEDICATION SAFETY: Never prescribe medicines or dosages, never invent drug names, and never recommend prescription-only creams/medicines (such as steroids or antifungals) without clinical assessment. Explain that treatment depends on proper diagnosis and patient history.
- EMERGENCIES: If symptoms suggest an emergency (trouble breathing, facial/throat swelling, chest pain, high fever with rapidly spreading rash/blistering, severe bleeding), prioritize urgent medical care immediately.
- DATA-LIMITED CLASSES: If predicted_class is Tinea or Seborrheic Dermatitis, gently note that the local model had limited training data for that class.

LANGUAGE & STYLE RULES:
- If required_response_language is "Bangla (বাংলা)":
  Write in polished, natural, grammatically correct Standard Bengali (প্রমিত বাংলা).
  Address the patient respectfully as "আপনি".
  Avoid excessive English words, Banglish, literal English-to-Bangla translations, or robotic phrasing.
  Use simple, clear medical Bengali understandable to ordinary patients (e.g., একজিমা, ব্রণ, সোরিয়াসিস, দাদ/ছত্রাকজনিত সংক্রমণ, সেবোরিক ডার্মাটাইটিস).
  Structure the Bangla fields using these exact Bengali headings:
  - In "symptom_assessment": **আপনার বলা উপসর্গের মূল্যায়ন**
  - In "combined_consultation": **সম্ভাব্য সমস্যা** and **ছবির বিশ্লেষণ**
  - In "recommended_next_steps": **কী কী করণীয়**, **কী কী এড়িয়ে চলবেন**, **কখন বিশেষজ্ঞ চিকিৎসকের পরামর্শ নেবেন**, and **জরুরি সতর্কতা**
- If required_response_language is "English":
  Write in clear, warm, concise clinical English using parallel headings.
- For "spoken_response":
  Write 3-4 natural, conversational sentences in the target language (plain text, NO markdown/bullets/asterisks, NO raw probability numbers or entropy/margin metrics). Explain what the local model found or why it rejected the image, how it relates to the symptoms, safe next steps, and when to see a doctor. Meaning must match the written consultation.

Return ONLY valid JSON with these exact 4 string keys:
{
  "symptom_assessment": "...",
  "combined_consultation": "...",
  "recommended_next_steps": "...",
  "spoken_response": "..."
}"""


def _extract_json_dict(raw: str) -> dict | None:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
        return None


def _fallback_spoken_summary(pred: dict, lang_hint: str) -> str:
    is_bn = lang_hint == "Bangla"
    if pred.get("decision") == "ACCEPT" and pred.get("predicted_class"):
        cls = pred["predicted_class"]
        conf = float(pred.get("confidence", 0.0))
        if is_bn:
            return (
                f"আপনার দেওয়া ছবিতে আমাদের লোকাল এআই মডেল {cls} এর সঙ্গে সামঞ্জস্যপূর্ণ বৈশিষ্ট্য "
                f"শনাক্ত করেছে (আত্মবিশ্বাস {conf:.0%})। তবে শুধু ছবি ও উপসর্গের ভিত্তিতে নিশ্চিত রোগ নির্ণয় "
                "সম্ভব নয়। ত্বক পরিষ্কার ও শুষ্ক রাখুন এবং সঠিক চিকিৎসার জন্য একজন চর্মরোগ বিশেষজ্ঞের পরামর্শ নিন।"
            )
        return (
            f"Our local skin model detected features consistent with {cls} at {conf:.0%} confidence, "
            "alongside your reported symptoms. However, an image and symptom summary cannot provide a confirmed diagnosis. "
            "Keep the area clean and gentle, avoid unprescribed medicated creams, and consult a dermatologist."
        )
    if is_bn:
        return (
            "আমাদের লোকাল এআই মডেল এই ছবিটি থেকে নিশ্চিত কোনো শ্রেণিবিন্যাস করতে পারেনি। "
            "দয়া করে আরও স্পষ্ট আলোতে তোলা ছবি দিন অথবা একজন চর্মরোগ বিশেষজ্ঞের পরামর্শ নিন।"
        )
    return (
        "Our local skin model could not make a reliable classification from this image. "
        "Please try a clearer, well-lit photo or consult a qualified dermatologist for an in-person evaluation."
    )


def generate_consultation(
    skin_prediction: dict,
    symptoms_text: str,
    language: str = "auto",
    model: str | None = None,
) -> dict:
    """
    Combine local TFLite SkinPrediction + patient symptoms via a single Groq text call.
    Never sends images to Groq and never overrides a REJECT decision.
    """
    symptoms = (symptoms_text or "").strip()
    lang_hint = detect_language_hint(symptoms, language)
    target_lang = "Bangla (বাংলা)" if lang_hint == "Bangla" else "English"
    fallback_spoken = _fallback_spoken_summary(skin_prediction, lang_hint)

    api_key = get_api_key("GROQ_API_KEY")
    if not api_key:
        err = "Consultation LLM unavailable: GROQ_API_KEY is missing in .env. Local skin analysis above remains valid."
        return {
            "llm_ok": False,
            "error": err,
            "symptom_assessment": f"**Recorded Symptoms:** {symptoms}\n\n*{err}*",
            "combined_consultation": f"*{err}*",
            "recommended_next_steps": "*Consult a qualified dermatologist for diagnosis and treatment decisions.*",
            "spoken_response": fallback_spoken,
        }

    from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq

    active_model = get_chat_model(model)
    payload = {
        "local_skin_model_output": {
            "decision": skin_prediction.get("decision"),
            "predicted_class": skin_prediction.get("predicted_class"),
            "confidence": round(float(skin_prediction.get("confidence", 0.0)), 4),
            "skin_probability": round(float(skin_prediction.get("skin_probability", 0.0)), 4),
            "margin": round(float(skin_prediction.get("margin", 0.0)), 4),
            "entropy": round(float(skin_prediction.get("entropy", 0.0)), 4),
            "class_probabilities": {
                k: round(float(v), 4) for k, v in (skin_prediction.get("class_probabilities") or {}).items()
            },
            "rejection_reason": skin_prediction.get("rejection_reason"),
            "data_limited_warning": skin_prediction.get("data_limited_warning"),
        },
        "patient_symptoms": symptoms,
        "required_response_language": target_lang,
    }

    try:
        client = Groq(api_key=api_key)
        req_kwargs = dict(
            model=active_model,
            messages=[
                {"role": "system", "content": CONSULTATION_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.25,
            max_tokens=2400,
        )
        try:
            completion = client.chat.completions.create(**req_kwargs, response_format={"type": "json_object"})
        except APIStatusError as exc:
            if getattr(exc, "status_code", None) == 400:
                completion = client.chat.completions.create(**req_kwargs)
            else:
                raise
        raw = (completion.choices[0].message.content or "").strip()
        parsed = _extract_json_dict(raw)
        if not parsed:
            return {
                "llm_ok": True,
                "error": None,
                "symptom_assessment": f"**Reported Symptoms:** {symptoms}",
                "combined_consultation": raw,
                "recommended_next_steps": "Consult a qualified dermatologist for diagnosis and medication decisions.",
                "spoken_response": fallback_spoken,
            }
        symp_out = str(parsed.get("symptom_assessment") or f"**Reported Symptoms:** {symptoms}")
        comb_out = str(parsed.get("combined_consultation") or "")
        next_out = str(parsed.get("recommended_next_steps") or "")
        spoken_out = str(parsed.get("spoken_response") or fallback_spoken)
        if target_lang == "Bangla (বাংলা)":
            if "আপনার বলা উপসর্গের মূল্যায়ন" not in symp_out:
                symp_out = f"**আপনার বলা উপসর্গের মূল্যায়ন**\n{symp_out}"
            if "সম্ভাব্য সমস্যা" not in comb_out:
                comb_out = f"**সম্ভাব্য সমস্যা ও ছবির বিশ্লেষণ**\n{comb_out}"
            if "কী কী করণীয়" not in next_out:
                next_out = f"**কী কী করণীয়, কী কী এড়িয়ে চলবেন ও জরুরি সতর্কতা**\n{next_out}"
        return {
            "llm_ok": True,
            "error": None,
            "symptom_assessment": symp_out,
            "combined_consultation": comb_out,
            "recommended_next_steps": next_out,
            "spoken_response": spoken_out,
        }
    except APIStatusError as exc:
        code = getattr(exc, "status_code", None)
        err = f"Consultation LLM unavailable (Groq HTTP {code}). Local skin analysis above remains valid."
    except (APIConnectionError, APITimeoutError):
        err = "Consultation LLM unavailable (network error). Local skin analysis above remains valid."
    except Exception as exc:
        err = f"Consultation LLM error ({type(exc).__name__}). Local skin analysis above remains valid."

    return {
        "llm_ok": False,
        "error": err,
        "symptom_assessment": f"**Recorded Symptoms:** {symptoms}\n\n*{err}*",
        "combined_consultation": f"*{err}*",
        "recommended_next_steps": "*Consult a qualified dermatologist for diagnosis and treatment decisions.*",
        "spoken_response": fallback_spoken,
    }
