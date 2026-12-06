import React, { useEffect, useState } from "react";
import { AlertCircle, Cpu, Loader2 } from "lucide-react";
import { getModelInfo } from "../api";

export default function ModelInfoPage() {
  const [info, setInfo] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    getModelInfo()
      .then((data) => {
        if (active) setInfo(data);
      })
      .catch((err) => {
        if (active) setError(err.message || "Unable to fetch model metadata from backend.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="flex items-center gap-2 rounded-2xl border border-slate-200 bg-white p-8 text-sm text-slate-600">
        <Loader2 className="h-4 w-4 animate-spin text-sky-600" />
        Loading model card and evaluation metrics...
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-start gap-2.5 rounded-2xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-800">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" />
        <div>
          <div className="font-semibold">Backend Model Info Unavailable</div>
          <p className="mt-1 text-xs">{error}</p>
        </div>
      </div>
    );
  }

  const cfg = info?.config || {};
  const th = cfg.thresholds || {};
  const evalTest = info?.evaluation_summary?.independent_test_sets || {};
  const classes = info?.labels?.classes || [];
  const limited = info?.labels?.data_limited_classes || [];

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2.5 text-navy-900">
          <Cpu className="h-5 w-5 text-sky-600" />
          <h1 className="text-xl font-bold">Model Information — {cfg.model_version || "scin_5class_v1"}</h1>
        </div>
        <p className="mt-2 text-sm text-slate-600">
          Winning run: <span className="font-semibold text-slate-800">{cfg.winning_run}</span> •
          Input size: <span className="font-semibold text-slate-800">{cfg.input_size}×{cfg.input_size}</span> •
          Preprocessing: <span className="font-semibold text-slate-800">{cfg.preprocess_mode}</span> (embedded)
        </p>
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-bold text-navy-900">Calibration &amp; Rejection Thresholds</h2>
          <dl className="mt-4 space-y-2.5 text-sm">
            <Row k="Temperature (T)" v={Number(cfg.temperature).toFixed(4)} />
            <Row k="Skin Gate Min Prob" v={th.gate_min_skin_prob} />
            <Row k="Min Confidence" v={th.min_confidence} />
            <Row k="Min Top-1 vs Top-2 Margin" v={th.min_margin} />
            <Row k="Max Predictive Entropy" v={th.max_entropy} />
          </dl>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-bold text-navy-900">Held-Out SCIN Test Metrics (n = {evalTest.id_test_n})</h2>
          <dl className="mt-4 space-y-2.5 text-sm">
            <Row k="Accepted Accuracy" v={evalTest.id_accepted_accuracy ? `${(evalTest.id_accepted_accuracy * 100).toFixed(2)}%` : "N/A"} />
            <Row k="Coverage with Abstention" v={evalTest.id_coverage_with_abstention ? `${(evalTest.id_coverage_with_abstention * 100).toFixed(2)}%` : "N/A"} />
            <Row k="Macro F1" v={evalTest.id_macro_f1 ? evalTest.id_macro_f1.toFixed(4) : "N/A"} />
            <Row k="Calibrated ECE" v={evalTest.id_ece_calibrated ? evalTest.id_ece_calibrated.toFixed(4) : "N/A"} />
            <Row k="Far-OOD Rejection (n = 311)" v={evalTest.far_ood_test ? `${(evalTest.far_ood_test.rejection_rate * 100).toFixed(2)}%` : "N/A"} />
          </dl>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-base font-bold text-navy-900">Supported Classes</h2>
        <div className="mt-3 flex flex-wrap gap-2">
          {classes.map((c) => {
            const isLimited = limited.includes(c);
            return (
              <span
                key={c}
                className={`rounded-full border px-3 py-1 text-xs font-semibold ${
                  isLimited
                    ? "border-amber-200 bg-amber-50 text-amber-800"
                    : "border-sky-200 bg-sky-50 text-sky-900"
                }`}
              >
                {c} {isLimited ? "(Data-limited)" : ""}
              </span>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function Row({ k, v }) {
  return (
    <div className="flex items-center justify-between border-b border-slate-100 pb-2">
      <dt className="text-slate-600">{k}</dt>
      <dd className="font-semibold text-navy-900">{String(v ?? "—")}</dd>
    </div>
  );
}
