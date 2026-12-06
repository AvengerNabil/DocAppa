import React from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Cpu,
  MessageSquare,
  Mic,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

const SUPPORTED_CLASSES = [
  { name: "Acne", note: "SCIN 1.0.0" },
  { name: "Eczema", note: "SCIN 1.0.0" },
  { name: "Psoriasis", note: "SCIN 1.0.0" },
  { name: "Seborrheic Dermatitis", note: "Data-limited class" },
  { name: "Tinea", note: "Data-limited class" },
];

export default function HomePage({ onNavigate, health }) {
  return (
    <div className="space-y-10">
      {/* Hero */}
      <section className="relative overflow-hidden rounded-2xl bg-gradient-to-br from-navy-900 via-navy-800 to-sky-900 px-6 py-10 text-white shadow-lg sm:px-10 sm:py-14">
        <div className="max-w-3xl space-y-5">
          <div className="inline-flex items-center gap-2 rounded-full border border-cyan-400/30 bg-cyan-500/10 px-3.5 py-1 text-xs font-semibold text-cyan-200">
            <Sparkles className="h-3.5 w-3.5" />
            Educational Research Prototype • Two Independent AI Workflows
          </div>
          <h1 className="text-3xl font-bold tracking-tight sm:text-4xl lg:text-5xl">
            DocAppa — AI Doctor Assistant
          </h1>
          <p className="text-base leading-relaxed text-slate-200 sm:text-lg">
            A bilingual (Bangla &amp; English) health guidance and dermatological image
            classification research prototype. Combines an offline TFLite ResNet50 skin
            classifier with an independent voice-enabled patient consultation assistant.
          </p>
          <div className="flex flex-col gap-3 pt-2 sm:flex-row">
            <button
              type="button"
              onClick={() => onNavigate("skin")}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-cyan-500 px-5 py-3 text-sm font-semibold text-navy-900 shadow-sm transition hover:bg-cyan-400"
            >
              <Activity className="h-4 w-4" />
              Skin Disease Detection
              <ArrowRight className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate("chat")}
              className="inline-flex items-center justify-center gap-2 rounded-xl border border-white/25 bg-white/10 px-5 py-3 text-sm font-semibold text-white transition hover:bg-white/20"
            >
              <MessageSquare className="h-4 w-4" />
              Patient Chat &amp; Voice
            </button>
          </div>
        </div>
      </section>

      {/* Live Backend Status Strip */}
      <section className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Local Skin AI (TFLite)
          </div>
          <div className="mt-1 flex items-center gap-2 text-sm font-semibold text-slate-900">
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                health?.model_loaded ? "bg-emerald-500" : "bg-amber-500"
              }`}
            />
            {health
              ? health.model_loaded
                ? "Loaded & Ready (Offline)"
                : "Model Artifacts Not Loaded"
              : "Checking Backend..."}
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Chat &amp; Voice Services
          </div>
          <div className="mt-1 flex items-center gap-2 text-sm font-semibold text-slate-900">
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                health?.groq_configured ? "bg-emerald-500" : "bg-slate-400"
              }`}
            />
            {health
              ? health.groq_configured
                ? "Groq Whisper + LLM Ready"
                : "Groq Key Not Configured"
              : "Checking Backend..."}
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Supported Languages
          </div>
          <div className="mt-1 text-sm font-semibold text-slate-900">
            Bangla (বাংলা) • English • Auto
          </div>
        </div>
      </section>

      {/* Two Independent Workflows */}
      <section className="grid gap-6 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="mb-3 inline-flex rounded-lg bg-sky-50 p-2.5 text-sky-700">
            <Cpu className="h-5 w-5" />
          </div>
          <h2 className="text-lg font-bold text-navy-900">
            Workflow B: Local Skin Disease Detection
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-slate-600">
            Runs entirely on the backend using your trained TFLite models (
            <code className="rounded bg-slate-100 px-1 py-0.5 text-xs">skin_gate.tflite</code> +{" "}
            <code className="rounded bg-slate-100 px-1 py-0.5 text-xs">skin_classifier.tflite</code>
            ). Uses a skin/non-skin gate, temperature calibration, and confidence, margin, and
            entropy abstention thresholds. Never sends images to external vision APIs.
          </p>
          <div className="mt-4 flex flex-wrap gap-2">
            {SUPPORTED_CLASSES.map((cls) => (
              <span
                key={cls.name}
                className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700"
                title={cls.note}
              >
                {cls.name}
              </span>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="mb-3 inline-flex rounded-lg bg-cyan-50 p-2.5 text-cyan-700">
            <Mic className="h-5 w-5" />
          </div>
          <h2 className="text-lg font-bold text-navy-900">
            Workflow A: Bilingual Patient Chat &amp; Voice
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-slate-600">
            Independent text and speech assistant supporting Bangla and English. Record your
            voice or upload an audio clip for Whisper transcription, chat about general health
            questions, and listen to spoken guidance synthesized via gTTS.
          </p>
          <ul className="mt-4 space-y-1.5 text-xs text-slate-600">
            <li className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-emerald-600" />
              Separate from the image classifier — symptoms never override model abstention
            </li>
            <li className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-emerald-600" />
              Includes emergency warning guidance and non-diagnostic safety rules
            </li>
          </ul>
        </div>
      </section>

      {/* Research Disclaimer */}
      <section className="rounded-xl border border-amber-200 bg-amber-50/70 p-4 text-sm text-amber-950">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
          <div>
            <span className="font-semibold">Research &amp; Educational Disclaimer: </span>
            DocAppa is not clinically validated and does not provide a medical diagnosis. Always
            consult a qualified dermatologist or licensed physician for medical decisions.
          </div>
        </div>
      </section>
    </div>
  );
}
