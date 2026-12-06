const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

async function parseJsonOrThrow(res) {
  let data = null;
  try {
    data = await res.json();
  } catch {
    // ignore non-JSON body
  }
  if (!res.ok) {
    const msg = data?.detail || data?.message || `Request failed (HTTP ${res.status})`;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data;
}

export async function getHealth() {
  const res = await fetch(`${API_BASE}/health`);
  return parseJsonOrThrow(res);
}

export async function getModelInfo() {
  const res = await fetch(`${API_BASE}/api/model-info`);
  return parseJsonOrThrow(res);
}

export async function sendChatMessage({ message, history, language }) {
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history, language }),
  });
  return parseJsonOrThrow(res);
}

export async function transcribeAudio({ file, language }) {
  const form = new FormData();
  form.append("file", file);
  form.append("language", language || "auto");
  const res = await fetch(`${API_BASE}/api/voice/transcribe`, {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow(res);
}

export async function synthesizeVoice({ text, language }) {
  const res = await fetch(`${API_BASE}/api/voice/synthesize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language: language || "auto" }),
  });
  if (!res.ok) {
    let msg = `TTS failed (HTTP ${res.status})`;
    try {
      const data = await res.json();
      msg = data?.detail || msg;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export async function predictSkinCondition({ file, symptoms, language, includeGuidance }) {
  const form = new FormData();
  form.append("file", file);
  form.append("symptoms", symptoms || "");
  form.append("language", language || "auto");
  form.append("include_guidance", includeGuidance ? "true" : "false");
  const res = await fetch(`${API_BASE}/api/skin/predict`, {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow(res);
}
