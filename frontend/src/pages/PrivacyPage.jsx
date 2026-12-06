import React from "react";
import { Lock, ShieldAlert } from "lucide-react";

export default function PrivacyPage() {
  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="rounded-2xl border border-amber-200 bg-amber-50 p-6 text-amber-950">
        <div className="flex items-start gap-3">
          <ShieldAlert className="mt-0.5 h-6 w-6 shrink-0 text-amber-600" />
          <div>
            <h1 className="text-xl font-bold">Medical &amp; Research Disclaimer</h1>
            <p className="mt-2 text-sm leading-relaxed">
              DocAppa is an <strong>educational research prototype</strong> and is{" "}
              <strong>NOT clinically validated</strong>. It does not provide a medical diagnosis,
              prescription, or treatment plan, and must never replace consultation with a
              qualified dermatologist or licensed physician.
            </p>
            <p className="mt-2 text-sm leading-relaxed">
              If you experience emergency symptoms (such as difficulty breathing, facial or throat
              swelling, chest pain, high fever with rapidly spreading rash, or severe bleeding),
              seek urgent medical care immediately.
            </p>
          </div>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2.5 text-navy-900">
          <Lock className="h-5 w-5 text-sky-600" />
          <h2 className="text-lg font-bold">Privacy &amp; Data Handling</h2>
        </div>
        <ul className="mt-4 list-disc space-y-2 pl-5 text-sm text-slate-600">
          <li>
            <strong>No Permanent Image Storage:</strong> Uploaded skin photographs are written only
            to short-lived temporary files for local TFLite inference and deleted immediately after
            the request completes.
          </li>
          <li>
            <strong>No External Vision APIs:</strong> Skin photographs are processed locally on the
            backend and are never sent to Groq or any third-party vision service.
          </li>
          <li>
            <strong>Voice &amp; Text Processing (Workflow A):</strong> When you use Patient Chat or
            Voice Transcription, text messages and audio clips are sent to the configured Groq API
            and gTTS service solely to generate your response. Avoid submitting personally
            identifiable information (name, phone number, national ID).
          </li>
        </ul>
      </div>
    </div>
  );
}
