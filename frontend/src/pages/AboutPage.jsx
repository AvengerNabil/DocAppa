import React from "react";
import { Database, GitBranch, Layers } from "lucide-react";

export default function AboutPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h1 className="text-2xl font-bold text-navy-900">About DocAppa — AI Doctor Assistant</h1>
        <p className="mt-2 text-sm leading-relaxed text-slate-600">
          DocAppa is an educational and research prototype created by <strong>AvengerNabil</strong>{" "}
          to study safe, calibrated dermatological image classification alongside accessible
          bilingual (Bangla &amp; English) patient guidance.
        </p>
      </div>

      <div className="grid gap-6 md:grid-cols-3">
        <InfoCard
          icon={<Layers className="h-5 w-5 text-sky-600" />}
          title="Strict Workflow Separation"
          body="Workflow A (Groq Whisper STT, Groq text LLM, gTTS) and Workflow B (local TFLite Skin Gate + ResNet50) operate independently. Skin images are never sent to external vision APIs."
        />
        <InfoCard
          icon={<Database className="h-5 w-5 text-cyan-600" />}
          title="SCIN 1.0.0 Dataset"
          body="Trained and evaluated on 1,218 deduplicated SCIN images across 550 connected components with zero case or perceptual-hash leakage across train/val/test splits."
        />
        <InfoCard
          icon={<GitBranch className="h-5 w-5 text-indigo-600" />}
          title="Open Research Repo"
          body="Full training notebooks, failure analyses, integration audits, and TFLite verification tests are maintained in github.com/AvengerNabil/DocAppa."
        />
      </div>
    </div>
  );
}

function InfoCard({ icon, title, body }) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-3 inline-flex rounded-lg bg-slate-50 p-2.5">{icon}</div>
      <h2 className="text-base font-bold text-navy-900">{title}</h2>
      <p className="mt-2 text-xs leading-relaxed text-slate-600">{body}</p>
    </div>
  );
}
