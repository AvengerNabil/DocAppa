import React, { useRef, useState } from "react";
import {
  AlertCircle,
  Loader2,
  Mic,
  Send,
  Square,
  Upload,
  Volume2,
} from "lucide-react";
import { sendChatMessage, synthesizeVoice, transcribeAudio } from "../api";

const LANG_OPTIONS = [
  { value: "auto", label: "Auto (বাংলা / English)" },
  { value: "bn", label: "বাংলা (Bangla)" },
  { value: "en", label: "English" },
];

function renderInlineBold(text) {
  const parts = String(text || "").split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, i) =>
    part.startsWith("**") && part.endsWith("**") ? (
      <strong key={i} className="font-semibold text-navy-900">
        {part.slice(2, -2)}
      </strong>
    ) : (
      part
    )
  );
}

function FormattedMessage({ content }) {
  const lines = String(content || "").split(/\r?\n/);
  return (
    <div className="space-y-1.5">
      {lines.map((raw, idx) => {
        const line = raw.trim();
        if (!line || /^[-*_]{3,}$/.test(line)) return <div key={idx} className="h-1" />;
        if (/^#{1,6}\s+/.test(line)) {
          return (
            <div key={idx} className="pt-1 font-semibold text-navy-900">
              {renderInlineBold(line.replace(/^#{1,6}\s+/, ""))}
            </div>
          );
        }
        return <p key={idx}>{renderInlineBold(line)}</p>;
      })}
    </div>
  );
}

export default function ChatVoicePage() {
  const [language, setLanguage] = useState("auto");
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [recording, setRecording] = useState(false);
  const [error, setError] = useState("");
  const [audioUrl, setAudioUrl] = useState("");
  const [ttsLoadingIdx, setTtsLoadingIdx] = useState(null);

  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);
  const audioUploadRef = useRef(null);

  async function handleSend(e) {
    e?.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || sending) return;

    setError("");
    const nextHistory = [...messages, { role: "user", content: trimmed }];
    setMessages(nextHistory);
    setInput("");
    setSending(true);

    try {
      const data = await sendChatMessage({
        message: trimmed,
        history: messages,
        language,
      });
      setMessages([...nextHistory, { role: "assistant", content: data.reply }]);
    } catch (err) {
      setError(err.message || "Failed to reach the chat service.");
    } finally {
      setSending(false);
    }
  }

  async function handleAudioBlob(fileOrBlob, filename = "voice_recording.webm") {
    setError("");
    setTranscribing(true);
    try {
      const file =
        fileOrBlob instanceof File
          ? fileOrBlob
          : new File([fileOrBlob], filename, { type: fileOrBlob.type || "audio/webm" });
      const data = await transcribeAudio({ file, language });
      if (data.text) {
        setInput((prev) => (prev ? `${prev} ${data.text}` : data.text));
      } else {
        setError("No speech detected in the audio clip. Please try again.");
      }
    } catch (err) {
      setError(err.message || "Voice transcription failed.");
    } finally {
      setTranscribing(false);
    }
  }

  async function toggleRecording() {
    if (recording) {
      mediaRecorderRef.current?.stop();
      setRecording(false);
      return;
    }

    setError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Microphone recording is not supported in this browser. You can upload an audio file instead.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        if (blob.size > 256) {
          handleAudioBlob(blob, "mic_recording.webm");
        } else {
          setError("Recording was too short. Please speak clearly and try again.");
        }
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch {
      setError("Microphone permission denied or unavailable.");
    }
  }

  async function handleListen(idx, text) {
    setError("");
    setTtsLoadingIdx(idx);
    try {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      const url = await synthesizeVoice({ text, language });
      setAudioUrl(url);
    } catch (err) {
      setError(err.message || "Unable to synthesize voice playback.");
    } finally {
      setTtsLoadingIdx(null);
    }
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="flex flex-col justify-between gap-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:flex-row sm:items-center">
        <div>
          <h1 className="text-xl font-bold text-navy-900">Patient Chat &amp; Voice Assistant</h1>
          <p className="text-sm text-slate-600">
            Describe symptoms in Bangla or English via text or microphone. Independent of image
            classification.
          </p>
        </div>
        <div className="shrink-0">
          <label className="mb-1 block text-xs font-semibold text-slate-600">Language</label>
          <select
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-800 focus:border-sky-500 focus:outline-none sm:w-48"
          >
            {LANG_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Chat Thread */}
      <div className="min-h-[340px] space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        {messages.length === 0 ? (
          <div className="flex h-64 flex-col items-center justify-center text-center text-slate-500">
            <p className="text-sm font-medium text-slate-700">
              Start a consultation by typing or recording your symptoms below.
            </p>
            <p className="mt-1 max-w-md text-xs text-slate-500">
              Example (Bangla): &ldquo;আমার হাতে কয়েকদিন ধরে চুলকানি ও লাল দাগ হয়েছে।&rdquo;
            </p>
          </div>
        ) : (
          messages.map((m, idx) => (
            <div
              key={idx}
              className={`flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}
            >
              <div
                className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                  m.role === "user"
                    ? "whitespace-pre-wrap bg-navy-800 text-white"
                    : "border border-slate-200 bg-slate-50 text-slate-800"
                }`}
              >
                {m.role === "user" ? m.content : <FormattedMessage content={m.content} />}
              </div>
              {m.role === "assistant" && (
                <button
                  type="button"
                  onClick={() => handleListen(idx, m.content)}
                  disabled={ttsLoadingIdx === idx}
                  className="mt-1.5 inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium text-sky-700 hover:bg-sky-50 disabled:opacity-50"
                >
                  {ttsLoadingIdx === idx ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Volume2 className="h-3.5 w-3.5" />
                  )}
                  Listen
                </button>
              )}
            </div>
          ))
        )}

        {sending && (
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin text-sky-600" />
            Generating response...
          </div>
        )}
      </div>

      {audioUrl && (
        <div className="rounded-xl border border-sky-200 bg-sky-50/70 p-3">
          <div className="mb-1.5 text-xs font-semibold text-sky-900">Spoken Guidance Playback</div>
          <audio controls src={audioUrl} className="w-full" />
        </div>
      )}

      {/* Input & Voice Controls */}
      <form
        onSubmit={handleSend}
        className="space-y-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm"
      >
        <textarea
          rows={3}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Type your symptoms or health question in Bangla or English..."
          className="w-full resize-none rounded-xl border border-slate-300 p-3 text-sm text-slate-900 focus:border-sky-500 focus:outline-none"
        />
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={toggleRecording}
              disabled={transcribing}
              className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                recording
                  ? "bg-rose-600 text-white hover:bg-rose-700"
                  : "border border-slate-300 bg-slate-50 text-slate-700 hover:bg-slate-100"
              }`}
            >
              {recording ? <Square className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
              {recording ? "Stop Recording" : "Record Voice"}
            </button>

            <input
              ref={audioUploadRef}
              type="file"
              accept="audio/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleAudioBlob(f, f.name);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              onClick={() => audioUploadRef.current?.click()}
              disabled={transcribing || recording}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              Upload Audio
            </button>

            {transcribing && (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-sky-700">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Transcribing...
              </span>
            )}
          </div>

          <button
            type="submit"
            disabled={!input.trim() || sending}
            className="inline-flex items-center gap-2 rounded-xl bg-navy-800 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-navy-700 disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            Send
          </button>
        </div>
      </form>
    </div>
  );
}
