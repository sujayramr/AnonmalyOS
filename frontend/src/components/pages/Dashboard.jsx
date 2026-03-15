import React, { useState, useCallback } from "react";
import axios from "axios";
import { motion, AnimatePresence } from "framer-motion";
import { Play, ChevronRight, AlertTriangle, CheckCircle, Download } from "lucide-react";
import {
  Card, Label, RiskBadge, Stat, Tabs, Inference, LogLine, ProgressBar
} from "../ui/Primitives";
import DropZone from "../ui/DropZone";
import {
  RiskTimeline, AnomalyWindows, LogLevelPie, ShapChart
} from "../charts/Charts";

// ── Helpers ───────────────────────────────────────────────────────────────────
const RISK_ACCENT = {
  CRITICAL: "text-red", HIGH: "text-amber", MEDIUM: "text-green", LOW: "text-blue",
};

const STEPS = [
  "Parsing log templates (Drain3)",
  "Generating semantic embeddings (SBERT)",
  "Detecting semantic drift (KL + ADWIN)",
  "Running anomaly detection (IF + Autoencoder)",
  "Computing risk scores",
  "SHAP explainability analysis",
  "Multi-agent RCA (LangGraph + LLaMA 3.1)",
];

// ── LLM text formatter ───────────────────────────────────────────────────────
function FormattedLLMCard({ title, text, accentColor = "#4d9ef7" }) {
  if (!text || text === "—") return (
    <Card className="p-5">
      <Label>{title}</Label>
      <p className="text-[13px] text-text/60 mt-2">No data available.</p>
    </Card>
  );

  // Section headers the LLM writes
  const SECTION_HEADERS = [
    "PRIMARY ROOT CAUSE", "CONTRIBUTING FACTORS", "CAUSAL CHAIN",
    "AFFECTED COMPONENTS", "ANOMALY TYPE", "SEVERITY", "URGENCY",
    "ROOT CAUSE", "SUMMARY", "RECOMMENDATIONS",
  ];

  // Build a regex that matches any header followed by optional colon/newline/whitespace
  const headerRe = new RegExp(
    "(" + SECTION_HEADERS.map(h => h.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")\\s*:?\\s*",
    "gi"
  );

  // Split text into [{type:"header"|"body", content:string}]
  const segments = [];
  let cursor = 0;
  let m;
  while ((m = headerRe.exec(text)) !== null) {
    if (m.index > cursor) {
      const body = text.slice(cursor, m.index).trim();
      if (body) segments.push({ type: "body", content: body });
    }
    segments.push({ type: "header", content: m[1].toUpperCase() });
    cursor = headerRe.lastIndex;
  }
  if (cursor < text.length) {
    const tail = text.slice(cursor).trim();
    if (tail) segments.push({ type: "body", content: tail });
  }

  // Pair each header with the body that follows it
  const sections = [];
  let i = 0;
  while (i < segments.length) {
    if (segments[i].type === "header") {
      const bodyContent = segments[i + 1]?.type === "body" ? segments[i + 1].content : "";
      sections.push({ header: segments[i].content, body: bodyContent });
      i += bodyContent ? 2 : 1;
    } else {
      sections.push({ header: null, body: segments[i].content });
      i++;
    }
  }

  // Render a body string — handles numbered lists and arrow chains
  function renderBody(body) {
    if (!body) return null;

    // Arrow chain — render as pill chain
    if (body.includes("→")) {
      return (
        <div className="flex flex-wrap items-center gap-1.5 mt-1">
          {body.split("→").map((seg, idx, arr) => (
            <span key={idx} className="flex items-center gap-1.5">
              <span className="text-[11px] text-text bg-border px-2 py-0.5 rounded">
                {seg.trim()}
              </span>
              {idx < arr.length - 1 && (
                <span className="text-muted text-[11px]">→</span>
              )}
            </span>
          ))}
        </div>
      );
    }

    // Numbered list — split on "1." "2." etc at word boundary
    const listRe = /(?:^|\n)\s*(\d+)\.\s+/g;
    const listMatches = [...body.matchAll(listRe)];

    if (listMatches.length > 0) {
      const items = [];
      listMatches.forEach((match, idx) => {
        const start = match.index + match[0].length;
        const end   = listMatches[idx + 1]?.index ?? body.length;
        items.push({ num: match[1], text: body.slice(start, end).trim() });
      });
      // Any text before first numbered item
      const preamble = body.slice(0, listMatches[0].index).trim();
      return (
        <div className="mt-1 space-y-1.5">
          {preamble && <p className="text-[13px] text-text leading-relaxed">{preamble}</p>}
          {items.map((item, idx) => (
            <div key={idx} className="flex items-start gap-2.5">
              <span className="font-mono text-[12px] font-semibold shrink-0 mt-0.5"
                style={{ color: accentColor }}>{item.num}.</span>
              <p className="text-[13px] text-text leading-relaxed">{item.text}</p>
            </div>
          ))}
        </div>
      );
    }

    // Plain text — split on newlines into paragraphs
    return (
      <div className="mt-1 space-y-1">
        {body.split("\n").filter(Boolean).map((line, idx) => (
          <p key={idx} className="text-[13px] text-text leading-relaxed">{line}</p>
        ))}
      </div>
    );
  }

  // If no headers were found at all — just render body paragraphs
  if (sections.every(s => !s.header)) {
    return (
      <Card className="p-5">
        <div className="flex items-center gap-2 mb-3">
          <div className="w-0.5 h-4 rounded-full" style={{ background: accentColor }} />
          <Label>{title}</Label>
        </div>
        {renderBody(text)}
      </Card>
    );
  }

  return (
    <Card className="p-5">
      <div className="flex items-center gap-2 mb-4">
        <div className="w-0.5 h-4 rounded-full" style={{ background: accentColor }} />
        <Label>{title}</Label>
      </div>
      <div className="space-y-4">
        {sections.map((sec, idx) => (
          <motion.div key={idx}
            initial={{ opacity: 0, y: 5 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: idx * 0.05 }}>
            {sec.header && (
              <p className="font-mono text-[10px] tracking-[0.14em] uppercase font-semibold mb-1"
                style={{ color: accentColor }}>
                {sec.header}
              </p>
            )}
            {renderBody(sec.body)}
          </motion.div>
        ))}
      </div>
    </Card>
  );
}

// ── Upload panel ──────────────────────────────────────────────────────────────
function UploadPanel({ onResult }) {
  const [file,      setFile]      = useState(null);
  const [format,    setFormat]    = useState("HDFS");
  const [maxLines,  setMaxLines]  = useState(10000);
  const [running,   setRunning]   = useState(false);
  const [step,      setStep]      = useState(-1);
  const [error,     setError]     = useState(null);

  // Simulate step progression while waiting for response
  const simulateSteps = useCallback(() => {
    const delays = [0, 4000, 10000, 18000, 30000, 40000, 50000];
    delays.forEach((d, i) => {
      setTimeout(() => setStep(i), d);
    });
  }, []);

  const handleRun = async () => {
    if (!file) return;
    setRunning(true);
    setStep(0);
    setError(null);
    simulateSteps();

    const form = new FormData();
    form.append("file",       file);
    form.append("log_format", format);
    form.append("max_lines",  maxLines);

    try {
      const res = await axios.post("/api/analyse", form, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 600000,
      });
      setStep(7);
      setTimeout(() => onResult(res.data), 400);
    } catch (e) {
      setError(e.response?.data?.error || e.message);
      setRunning(false);
      setStep(-1);
    }
  };

  return (
    <div className="max-w-2xl mx-auto px-6 py-12 fade-up">
      {/* Header */}
      <div className="mb-10">
        <div className="flex items-center gap-2 mb-2">
          <span className="font-mono text-[10px] text-blue tracking-[0.2em] uppercase">
            AnomalyOS
          </span>
          <span className="text-border">·</span>
          <span className="font-mono text-[10px] text-muted tracking-[0.15em] uppercase">
            Explainable AIOps
          </span>
        </div>
        <h1 className="text-2xl font-semibold text-bright tracking-tight">
          Distributed System Log Analyser
        </h1>
        <p className="text-dim text-sm mt-1 leading-relaxed">
          Upload a log file to detect anomalies, score pre-failure risk,
          and generate an AI-authored incident report.
        </p>
      </div>

      <AnimatePresence mode="wait">
        {!running ? (
          <motion.div
            key="form"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
          >
            <Card className="p-6 mb-4">
              <Label>Log File</Label>
              <DropZone
                file={file}
                onFileSelect={setFile}
                onClear={() => setFile(null)}
              />

              <div className="grid grid-cols-2 gap-4 mt-5">
                <div>
                  <Label>Log Format</Label>
                  <select
                    value={format}
                    onChange={e => setFormat(e.target.value)}
                    className="w-full bg-bg border border-border rounded px-3 py-2
                      font-mono text-[12px] text-text focus:outline-none focus:border-blue/50"
                  >
                    <option value="HDFS">HDFS</option>
                    <option value="BGL">BGL</option>
                  </select>
                </div>
                <div>
                  <Label>Max Lines — {maxLines.toLocaleString()}</Label>
                  <input
                    type="range" min={500} max={30000} step={500}
                    value={maxLines}
                    onChange={e => setMaxLines(Number(e.target.value))}
                    className="w-full accent-blue mt-2"
                  />
                </div>
              </div>
            </Card>

            {error && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="mb-4 p-3 rounded border border-red/30 bg-red/5 flex items-start gap-2"
              >
                <AlertTriangle size={14} className="text-red mt-0.5 shrink-0" />
                <p className="font-mono text-[11px] text-red/80">{error}</p>
              </motion.div>
            )}

            <motion.button
              onClick={handleRun}
              disabled={!file}
              whileHover={file ? { scale: 1.01 } : {}}
              whileTap={file ? { scale: 0.99 } : {}}
              className={`w-full flex items-center justify-center gap-2 py-3 rounded
                font-mono text-[12px] tracking-[0.1em] uppercase transition-all
                ${file
                  ? "bg-blue/10 border border-blue/30 text-blue hover:bg-blue/15 hover:shadow-glow cursor-pointer"
                  : "bg-surface border border-border text-muted cursor-not-allowed"
                }`}
            >
              <Play size={13} />
              Run Analysis
            </motion.button>
          </motion.div>
        ) : (
          <motion.div
            key="progress"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
          >
            <Card className="p-6">
              <Label>Pipeline Progress</Label>
              <div className="flex flex-col gap-2 mt-2">
                {STEPS.map((s, i) => (
                  <div key={i} className="flex items-center gap-3">
                    <div className={`w-4 h-4 rounded-sm border flex items-center justify-center shrink-0 transition-all
                      ${step > i
                        ? "border-green/40 bg-green/10"
                        : step === i
                          ? "border-blue/40 bg-blue/10"
                          : "border-border bg-surface"
                      }`}>
                      {step > i
                        ? <CheckCircle size={10} className="text-green" />
                        : step === i
                          ? <span className="w-1.5 h-1.5 rounded-full bg-blue pulse-dot" />
                          : null
                      }
                    </div>
                    <span className={`font-mono text-[11px] transition-colors
                      ${step > i ? "text-dim" : step === i ? "text-text" : "text-muted/50"}`}>
                      {s}
                    </span>
                  </div>
                ))}
              </div>
              {step >= 0 && step < 7 && (
                <div className="mt-5">
                  <ProgressBar value={Math.round((step / 7) * 100)}
                    label={`${Math.round((step / 7) * 100)}% complete`} />
                </div>
              )}
            </Card>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

// ── Results view ──────────────────────────────────────────────────────────────
function ResultsView({ data, onReset }) {
  const meta    = data.meta          || {};
  const overall = data.overall_risk  || {};
  const ir      = data.incident_report?.incident_report || data.incident_report || {};
  const summ    = ir.summary         || {};
  const evid    = ir.evidence        || {};
  const recs    = ir.recommendations || [];
  const shap    = data.shap          || {};
  const level   = overall.peak_level || "LOW";

  const handleExport = () => {
    const blob = new Blob([JSON.stringify(data.incident_report, null, 2)],
                          { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `incident_report_${meta.run_id}.json`;
    a.click();
  };

  return (
    <div className="px-6 py-8 max-w-6xl mx-auto fade-up">
      {/* Top bar */}
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-3">
          <RiskBadge level={level} />
          <span className="font-mono text-[11px] text-muted">
            {meta.total_logs?.toLocaleString()} lines · {meta.log_format} ·{" "}
            {new Date(meta.timestamp).toLocaleTimeString()}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={handleExport}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded border border-border
              font-mono text-[10px] text-muted hover:text-text hover:border-muted
              transition-colors tracking-widest uppercase"
          >
            <Download size={11} />
            Export
          </button>
          <button
            onClick={onReset}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded border border-border
              font-mono text-[10px] text-muted hover:text-text hover:border-muted
              transition-colors tracking-widest uppercase"
          >
            <ChevronRight size={11} />
            New Run
          </button>
        </div>
      </div>

      {/* KPI strip */}
      <div className="grid grid-cols-4 gap-3 mb-6">
        <Stat label="Total Log Lines"
              value={meta.total_logs?.toLocaleString() ?? "—"} />
        <Stat label="Anomalies Detected"
              value={meta.anomaly_count?.toLocaleString() ?? "—"}
              sub={`${meta.anomaly_rate?.toFixed(1)}% of corpus`}
              accent="text-red" />
        <Stat label="Peak Risk Score"
              value={`${overall.peak_score?.toFixed(1) ?? "—"}`}
              sub={`/ 100 · ${overall.trend?.toUpperCase()}`}
              accent={RISK_ACCENT[level] || "text-blue"} />
        <Stat label="Drift Events"
              value={data.steps?.drift?.kl_drift_events ?? "—"}
              sub="KL divergence threshold crossings" />
      </div>

      {/* Tabs */}
      <Tabs tabs={["RISK TIMELINE", "ANOMALY ANALYSIS", "INCIDENT REPORT"]}>

        {/* ── Tab 1: Risk Timeline ─────────────────────────────────────── */}
        <div>
          <RiskTimeline data={data.risk_windows} overall={overall} />
        </div>

        {/* ── Tab 2: Anomaly Analysis ───────────────────────────────────── */}
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-5">
            <AnomalyWindows
              data={data.anomaly_windows}
              totalAnomalies={meta.anomaly_count}
            />
            <LogLevelPie
              data={data.log_levels}
              totalLogs={meta.total_logs}
            />
          </div>

          {/* Top templates */}
          {data.top_templates?.length > 0 && (
            <Card className="p-5">
              <Label>Most Frequent Anomalous Log Templates</Label>
              <div className="mt-2 space-y-1.5">
                {data.top_templates.map((t, i) => (
                  <div key={i} className="flex items-start justify-between gap-4
                    border-b border-border pb-1.5">
                    <span className="font-mono text-[11px] text-text leading-relaxed flex-1 break-all">
                      {t.template}
                    </span>
                    <span className="font-mono text-[11px] text-amber shrink-0">
                      ×{t.count}
                    </span>
                  </div>
                ))}
              </div>
              {data.top_templates[0] && (
                <Inference>
                  Template "{data.top_templates[0].template?.slice(0, 80)}
                  {data.top_templates[0].template?.length > 80 ? "..." : ""}"
                  was flagged {data.top_templates[0].count} times. Repeated anomalies on
                  a single template indicate a systematic fault in that specific operation,
                  not random outliers.
                </Inference>
              )}
            </Card>
          )}

          {/* SHAP bar chart */}
          {shap.available && (
            <ShapChart runId={meta.run_id} />
          )}
        </div>

        {/* ── Tab 3: Incident Report ────────────────────────────────────── */}
        <div className="space-y-5">

          {/* Severity hero card */}
          <motion.div
            initial={{ opacity:0, y:10 }} animate={{ opacity:1, y:0 }}
            className="relative overflow-hidden rounded-xl border"
            style={{ borderColor: {CRITICAL:"#f5656533",HIGH:"#f59e0b33",MEDIUM:"#34d39933",LOW:"#4d9ef733"}[level]||"#1a2130",
                     background: "linear-gradient(135deg, #0c1018 60%, " + ({CRITICAL:"#1a060633",HIGH:"#1a0e0033",MEDIUM:"#001a0d33",LOW:"#001020"}[level]||"#0c1018") + ")" }}
          >
            {/* Subtle glow top-right */}
            <div className="absolute -top-10 -right-10 w-40 h-40 rounded-full opacity-10 blur-3xl"
              style={{ background: {CRITICAL:"#f56565",HIGH:"#f59e0b",MEDIUM:"#34d399",LOW:"#4d9ef7"}[level]||"#4d9ef7" }} />
            <div className="relative p-6">
              <div className="flex items-center justify-between mb-4">
                <RiskBadge level={level} />
                <div className="flex items-center gap-4 font-mono text-[11px] text-muted">
                  <span>RISK <span className="text-bright">{overall.peak_score?.toFixed(1)}</span> / 100</span>
                  <span>·</span>
                  <span>TREND <span className="text-bright">{overall.trend?.toUpperCase()}</span></span>
                </div>
              </div>
              <Inference>
                {{
                  CRITICAL: `Composite risk score ${overall.peak_score?.toFixed(1)}/100 — CRITICAL. Simultaneous elevation of anomaly density, semantic drift, and error rate indicates a systemic failure condition requiring immediate remediation.`,
                  HIGH:     `Risk score ${overall.peak_score?.toFixed(1)}/100 — HIGH. Correlated anomaly clusters and measurable drift confirm a genuine degradation event rather than isolated outliers.`,
                  MEDIUM:   `Risk score ${overall.peak_score?.toFixed(1)}/100 — MEDIUM. Anomalies detected but did not converge to a sustained high-risk state.`,
                  LOW:      `Risk score ${overall.peak_score?.toFixed(1)}/100 — LOW. System operated within acceptable parameters.`,
                }[level]}
              </Inference>
            </div>
          </motion.div>

          {/* LLM badge */}
          <div className="flex items-center gap-2 font-mono text-[10px] text-green
            border border-green/20 bg-green/5 rounded-lg px-3 py-2">
            <span className="w-1.5 h-1.5 rounded-full bg-green pulse-dot" />
            Analysis generated by LLaMA 3.1 via Groq from your log data
          </div>

          {/* Anomaly Analysis */}
          <FormattedLLMCard
            title="Anomaly Analysis"
            accentColor="#4d9ef7"
            text={summ.anomaly_analysis}
          />

          {/* Root Cause */}
          <FormattedLLMCard
            title="Root Cause Analysis"
            accentColor="#f56565"
            text={summ.root_cause}
          />

          {/* Evidence metrics */}
          <Card className="p-5">
            <Label>Quantitative Evidence</Label>
            <div className="grid grid-cols-3 gap-4 mt-3">
              {[
                { val: evid.anomalous_log_count ?? meta.anomaly_count, lbl:"Anomalous Entries",  color:"text-red"   },
                { val: evid.drift_events ?? data.steps?.drift?.kl_drift_events, lbl:"Drift Events", color:"text-amber" },
                { val: `${overall.peak_score?.toFixed(1)}/100`, lbl:"Peak Risk Score", color: RISK_ACCENT[level] || "text-blue" },
              ].map(({ val, lbl, color }, i) => (
                <motion.div key={i} initial={{ opacity:0, scale:0.95 }}
                  animate={{ opacity:1, scale:1 }} transition={{ delay: i*0.08 }}
                  className="text-center p-4 rounded-lg border border-border bg-bg">
                  <p className={`font-mono text-3xl font-semibold ${color}`}>{val ?? "—"}</p>
                  <p className="font-mono text-[10px] text-muted mt-1.5 uppercase tracking-wider">{lbl}</p>
                </motion.div>
              ))}
            </div>
            <Inference>
              Co-occurrence of {evid.anomalous_log_count ?? meta.anomaly_count} anomalous entries
              and {evid.drift_events ?? data.steps?.drift?.kl_drift_events ?? 0} drift event(s)
              {(evid.anomalous_log_count > 5 && evid.drift_events > 1)
                ? " corroborates the incident classification. Drift events confirm a structural shift in system behaviour, not isolated statistical outliers."
                : " indicates a measurable change in log pattern distribution during the observation period."}
            </Inference>
          </Card>

          {/* Sample logs */}
          {data.sample_logs?.length > 0 && (
            <Card className="p-5">
              <Label>Representative Anomalous Entries</Label>
              <div className="mt-2 space-y-1">
                {data.sample_logs.map((l, i) => (
                  <LogLine key={i} text={l} anomalous />
                ))}
              </div>
              <Inference>
                These entries represent the greatest deviation from the normal baseline
                and served as primary input to the Analysis and RCA agents.
              </Inference>
            </Card>
          )}

          {/* Recommendations */}
          <Card className="p-5">
            <Label>Recommended Remediation Steps</Label>
            <div className="mt-3 space-y-2">
              {recs.map((r, i) => (
                <motion.div key={i}
                  initial={{ opacity:0, x:-10 }} animate={{ opacity:1, x:0 }}
                  transition={{ delay: i*0.07 }}
                  className="flex items-start gap-3 p-3.5 rounded-lg border border-border
                    bg-bg hover:border-blue/20 hover:bg-blue/5 transition-colors group">
                  <span className="font-mono text-[13px] font-semibold text-blue shrink-0 w-6 text-right
                    group-hover:text-cyan transition-colors">
                    {String(i+1).padStart(2,"0")}
                  </span>
                  <p className="text-[13px] text-text leading-relaxed">{r}</p>
                </motion.div>
              ))}
            </div>
          </Card>
        </div>
      </Tabs>
    </div>
  );
}

// ── Page ──────────────────────────────────────────────────────────────────────
export default function Dashboard() {
  const [result, setResult] = useState(null);

  return result
    ? <ResultsView data={result} onReset={() => setResult(null)} />
    : <UploadPanel onResult={setResult} />;
}