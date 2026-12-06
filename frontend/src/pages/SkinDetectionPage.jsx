import React, { useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Image as ImageIcon,
  Loader2,
  ShieldAlert,
  Upload,
} from "lucide-react";
import { predictSkinCondition } from "../api";

const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_BYTES = 10 * 1024 * 1024;

export default function SkinDetectionPage() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [symptoms, setSymptoms] = useState("");
  const [language, setLanguage] = useState("auto");
  const [includeGuidance, setIncludeGuidance] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  function handleFileSelect(selected) {
    setError("");
    setResult(null);
    if (!selected) return;

    if (!ALLOWED_TYPES.includes(selected.type)) {
      setError("Unsupported file type. Please upload a JPG, JPEG, PNG, or WEBP image.");
      return;
    }
    if (selected.size > MAX_BYTES) {
      setError("Image file is larger than 10 MB. Please choose a smaller photograph.");
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (!file || loading) return;

    setError("");
    setLoading(true);
    try {
      const data = await predictSkinCondition({
        file,
        symptoms,
        language,
        includeGuidance,
      });
      setResult(data);
    } catch (err) {
      setError(err.message || "Skin classification failed.");
    } finally {
      setLoading(false);
    }
  }

  const pred = result?.prediction;
  const probs = pred?.class_probabilities
    ? Object.entries(pred.class_probabilities).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <h1 className="text-xl font-bold text-navy-900">Skin Disease Detection (Local TFLite)</h1>
        <p className="mt-1 text-sm text-slate-600">
          Uses the local <code className="rounded bg-slate-100 px-1 py-0.5 text-xs">skin_gate.tflite</code>{" "}
          + <code className="rounded bg-slate-100 px-1 py-0.5 text-xs">skin_classifier.tflite</code>{" "}
          (ResNet50) pipeline. Images are processed in temporary memory and never stored permanently.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Upload & Form */}
        <form
          onSubmit={handleSubmit}
          className="space-y-5 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-5"
        >
          <div>
            <label className="mb-2 block text-sm font-semibold text-slate-800">
              1. Skin Photograph (JPG, PNG, WEBP, max 10 MB)
            </label>
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 p-6 text-center transition hover:border-sky-400 hover:bg-sky-50/40">
              <input
                type="file"
                accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                className="hidden"
                onChange={(e) => handleFileSelect(e.target.files?.[0] || null)}
              />
              {previewUrl ? (
                <img
                  src={previewUrl}
                  alt="Uploaded skin preview"
                  className="max-h-56 rounded-lg object-contain shadow-sm"
                />
              ) : (
                <>
                  <Upload className="mb-2 h-8 w-8 text-sky-600" />
                  <span className="text-sm font-semibold text-slate-700">
                    Click to select a skin image
                  </span>
                  <span className="mt-1 text-xs text-slate-500">
                    Use clear lighting and sharp focus
                  </span>
                </>
              )}
            </label>
            {file && (
              <p className="mt-2 text-xs text-slate-500">
                Selected: <span className="font-medium text-slate-700">{file.name}</span> (
                {(file.size / 1024).toFixed(1)} KB)
              </p>
            )}
          </div>

          <div className="border-t border-slate-100 pt-4">
            <label className="flex items-center gap-2 text-sm font-medium text-slate-700">
              <input
                type="checkbox"
                checked={includeGuidance}
                onChange={(e) => setIncludeGuidance(e.target.checked)}
                className="h-4 w-4 rounded border-slate-300 text-sky-600"
              />
              Also generate bilingual text explanation (optional, Workflow A)
            </label>

            {includeGuidance && (
              <div className="mt-3 space-y-3">
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800"
                >
                  <option value="auto">Auto (বাংলা / English)</option>
                  <option value="bn">বাংলা (Bangla)</option>
                  <option value="en">English</option>
                </select>
                <textarea
                  rows={3}
                  value={symptoms}
                  onChange={(e) => setSymptoms(e.target.value)}
                  placeholder="Optional: briefly describe duration, itching, or pain..."
                  className="w-full rounded-xl border border-slate-300 p-3 text-sm text-slate-800 focus:border-sky-500 focus:outline-none"
                />
              </div>
            )}
          </div>

          {error && (
            <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={!file || loading}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-navy-800 px-5 py-3 text-sm font-semibold text-white transition hover:bg-navy-700 disabled:opacity-50"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Running Local TFLite Pipeline...
              </>
            ) : (
              "Analyze Skin Image"
            )}
          </button>
        </form>

        {/* Right: Results */}
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-7">
          {!pred ? (
            <div className="flex h-full min-h-[300px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/60 p-8 text-center">
              <ImageIcon className="mb-3 h-10 w-10 text-slate-400" />
              <h2 className="text-base font-semibold text-slate-800">
                Prediction results will appear here
              </h2>
              <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-500">
                The backend validates the image, runs the skin/non-skin gate, applies temperature
                calibration (T = 1.4873), and enforces confidence, margin, and entropy abstention.
              </p>
            </div>
          ) : (
            <div className="space-y-5">
              {/* Decision Banner */}
              <div
                className={`flex items-start gap-3 rounded-xl border p-4 ${
                  pred.decision === "ACCEPT"
                    ? "border-emerald-200 bg-emerald-50 text-emerald-950"
                    : "border-amber-200 bg-amber-50 text-amber-950"
                }`}
              >
                {pred.decision === "ACCEPT" ? (
                  <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />
                ) : (
                  <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
                )}
                <div>
                  <div className="text-sm font-bold">
                    Decision: {pred.decision}
                    {pred.predicted_class ? ` — ${pred.predicted_class}` : " (Abstained)"}
                  </div>
                  {pred.rejection_reason && (
                    <p className="mt-1 text-xs leading-relaxed">
                      <strong>Reason:</strong> {pred.rejection_reason}. Please try a clearer,
                      well-lit close-up of the skin area or consult a dermatologist.
                    </p>
                  )}
                  {pred.data_limited_warning && (
                    <p className="mt-1 text-xs font-medium text-amber-800">
                      Note: {pred.data_limited_warning}
                    </p>
                  )}
                </div>
              </div>

              {/* Metrics Grid */}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <MetricBox label="Skin Gate" value={`${(pred.skin_probability * 100).toFixed(1)}%`} />
                <MetricBox label="Top-1 Conf" value={`${(pred.confidence * 100).toFixed(1)}%`} />
                <MetricBox label="Margin" value={pred.margin.toFixed(3)} />
                <MetricBox label="Entropy" value={pred.entropy.toFixed(3)} />
              </div>

              {/* Class Probabilities */}
              <div className="space-y-2.5">
                <h3 className="text-sm font-semibold text-slate-800">
                  Calibrated Class Probabilities
                </h3>
                {probs.map(([cls, p]) => (
                  <div key={cls} className="space-y-1">
                    <div className="flex justify-between text-xs font-medium text-slate-700">
                      <span>{cls}</span>
                      <span>{(p * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-sky-600 transition-all"
                        style={{ width: `${Math.max(1, p * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              {/* Optional Guidance */}
              {result?.guidance && (
                <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs leading-relaxed text-slate-700">
                  <div className="font-bold text-navy-900">AI Consultation Guidance</div>
                  <div className="whitespace-pre-wrap">{result.guidance.combined_consultation}</div>
                  <div className="whitespace-pre-wrap border-t border-slate-200 pt-2">
                    {result.guidance.recommended_next_steps}
                  </div>
                </div>
              )}

              <div className="flex items-start gap-2 rounded-lg bg-slate-50 p-3 text-xs text-slate-600">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                <span>{pred.disclaimer}</span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function MetricBox({ label, value }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">{label}</div>
      <div className="mt-0.5 text-sm font-bold text-navy-900">{value}</div>
    </div>
  );
}
