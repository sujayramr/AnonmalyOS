// Charts.jsx
import React from "react";
import {
  AreaChart, Area, BarChart, Bar, PieChart, Pie, Cell,
  XAxis, YAxis, Tooltip, ResponsiveContainer, ReferenceLine,
} from "recharts";
import { motion } from "framer-motion";
import { Card, Label, Inference } from "../ui/Primitives";

const FONT = { fontFamily: "'JetBrains Mono', monospace", fontSize: 10 };
const TIP_STYLE = {
  background: "#0c1018",
  border: "1px solid #1a2130",
  borderRadius: 4,
  fontFamily: "'JetBrains Mono', monospace",
  fontSize: 11,
  color: "#d4dde8",
  padding: "6px 10px",
};

// ── Risk Timeline ──────────────────────────────────────────────────────────────
export function RiskTimeline({ data, overall }) {
  if (!data?.length) return null;

  const peak     = overall?.peak_score   || 0;
  const hi_wins  = overall?.high_risk_windows || 0;
  const total_w  = data.length;
  const peakWin  = data.reduce((m, d) => d.risk_score > m.risk_score ? d : m, data[0]);
  const trend    = overall?.trend || "stable";

  let inference;
  if (peak >= 75) {
    inference = `Risk peaked at ${peak.toFixed(1)}/100 at window ${peakWin.window_start}, breaching CRITICAL. Simultaneous elevation of anomaly density, semantic drift, and error rate indicates a systemic failure condition. ${hi_wins} of ${total_w} windows exceeded HIGH severity.`;
  } else if (peak >= 50) {
    inference = `Risk peaked at ${peak.toFixed(1)}/100 at window ${peakWin.window_start}. Clustered anomalies and measurable drift confirm a genuine degradation event. ${hi_wins} of ${total_w} windows exceeded HIGH.`;
  } else {
    inference = `Risk remained within acceptable bounds across all ${total_w} windows, peaking at ${peak.toFixed(1)}/100. No sustained high-risk periods detected.`;
  }

  return (
    <Card className="p-5">
      <Label>Pre-Failure Risk Score — Temporal View</Label>
      <ResponsiveContainer width="100%" height={240}>
        <AreaChart data={data} margin={{ top: 8, right: 12, left: -20, bottom: 0 }}>
          <defs>
            <linearGradient id="riskGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%"  stopColor="#4d9ef7" stopOpacity={0.15} />
              <stop offset="95%" stopColor="#4d9ef7" stopOpacity={0}    />
            </linearGradient>
          </defs>
          <XAxis dataKey="window_start" tick={FONT} tickLine={false} axisLine={false} interval="preserveStartEnd" />
          <YAxis domain={[0,100]} tick={FONT} tickLine={false} axisLine={false} />
          <Tooltip contentStyle={TIP_STYLE} cursor={{ stroke:"#1a2130" }} formatter={(v) => [`${v.toFixed(1)}`, "Risk Score"]} />
          <ReferenceLine y={75} stroke="#f56565" strokeDasharray="3 3" strokeWidth={1}
            label={{ value:"CRITICAL", position:"right", ...FONT, fill:"#f56565" }} />
          <ReferenceLine y={50} stroke="#f59e0b" strokeDasharray="3 3" strokeWidth={1}
            label={{ value:"HIGH", position:"right", ...FONT, fill:"#f59e0b" }} />
          <ReferenceLine y={25} stroke="#34d399" strokeDasharray="3 3" strokeWidth={1}
            label={{ value:"MEDIUM", position:"right", ...FONT, fill:"#34d399" }} />
          <Area type="monotone" dataKey="risk_score" stroke="#4d9ef7"
            strokeWidth={1.5} fill="url(#riskGrad)" dot={false} />
        </AreaChart>
      </ResponsiveContainer>
      <Inference>{inference}</Inference>
    </Card>
  );
}

// ── Anomaly Window Bar ─────────────────────────────────────────────────────────
export function AnomalyWindows({ data, totalAnomalies }) {
  if (!data?.length) return null;
  const peak  = data.reduce((m, d) => d.count > m.count ? d : m, data[0]);
  const burst = data.filter(d => d.count > 0).length;

  const inference = burst <= 2
    ? `${totalAnomalies} anomalies concentrated in ${burst} window(s), peaking at window ${peak.window} (${peak.count} entries). Tight concentration is consistent with a burst failure event.`
    : `Anomalous activity spans ${burst} windows with a peak of ${peak.count} at window ${peak.window}. Distribution across multiple windows indicates a progressive or recurring fault.`;

  return (
    <Card className="p-5">
      <Label>Anomaly Distribution by Window</Label>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={data} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
          <XAxis dataKey="window" tick={FONT} tickLine={false} axisLine={false} interval="preserveStartEnd" />
          <YAxis tick={FONT} tickLine={false} axisLine={false} />
          <Tooltip contentStyle={TIP_STYLE} cursor={{ fill:"#1a213033" }} formatter={(v) => [v, "Anomalies"]} />
          <Bar dataKey="count" radius={[2,2,0,0]}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.count > peak.count * 0.7 ? "#f56565" : d.count > 0 ? "#f59e0b" : "#1a2130"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <Inference>{inference}</Inference>
    </Card>
  );
}

// ── Log Level Pie ──────────────────────────────────────────────────────────────
export function LogLevelPie({ data, totalLogs }) {
  if (!data?.length) return null;
  const COLOR_MAP = {
    INFO: "#34d399", WARN: "#f59e0b", WARNING: "#f59e0b",
    ERROR: "#f56565", FATAL: "#991b1b",
  };
  const errc  = data.filter(d => ["ERROR","FATAL"].includes(d.level))
                    .reduce((s, d) => s + d.count, 0);
  const errPct = totalLogs ? ((errc / totalLogs) * 100).toFixed(1) : 0;
  const inference = errc > totalLogs * 0.1
    ? `ERROR/FATAL entries constitute ${errPct}% of the log corpus. Elevated error proportion concurrent with anomaly clusters confirms active system degradation.`
    : errc > 0
      ? `ERROR-level entries represent ${errPct}% of the log. These entries coincide with the anomaly clusters identified by the detection models.`
      : "No ERROR or FATAL entries present. Anomalies reflect semantic deviations rather than explicit failure events.";

  return (
    <Card className="p-5">
      <Label>Log Level Distribution</Label>
      <div className="flex items-center gap-4">
        <ResponsiveContainer width={160} height={160}>
          <PieChart>
            <Pie data={data} cx="50%" cy="50%" innerRadius={44} outerRadius={68}
              dataKey="count" paddingAngle={2} stroke="none">
              {data.map((d, i) => (
                <Cell key={i} fill={COLOR_MAP[d.level] || "#3d4f63"} />
              ))}
            </Pie>
            <Tooltip contentStyle={TIP_STYLE} formatter={(v,n) => [v.toLocaleString(), n]} />
          </PieChart>
        </ResponsiveContainer>
        <div className="flex flex-col gap-1.5 flex-1">
          {data.map((d, i) => (
            <div key={i} className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-sm" style={{ background: COLOR_MAP[d.level] || "#3d4f63" }} />
                <span className="font-mono text-[10px] text-dim">{d.level}</span>
              </div>
              <span className="font-mono text-[10px] text-text">{d.count.toLocaleString()}</span>
            </div>
          ))}
        </div>
      </div>
      <Inference>{inference}</Inference>
    </Card>
  );
}

// ── SHAP Beeswarm Display ──────────────────────────────────────────────────────
export function ShapChart({ runId }) {
  const imgSrc = runId ? `/api/shap-image/${runId}` : null;

  return (
    <Card className="p-5">
      <Label>SHAP Feature Contribution — Beeswarm Plot</Label>

      {/* Three-tile legend */}
      <div className="grid grid-cols-3 gap-3 mt-3 mb-4">
        {[
          { color:"#f56565", label:"Dots RIGHT",  desc:"Push the entry toward anomalous" },
          { color:"#4d9ef7", label:"Dots LEFT",   desc:"Push the entry toward normal"    },
          { color:"#a78bfa", label:"Top rows",    desc:"Had the most influence overall"  },
        ].map((item, i) => (
          <motion.div key={i}
            initial={{ opacity:0, y:6 }} animate={{ opacity:1, y:0 }}
            transition={{ delay: i*0.08 }}
            className="flex items-start gap-2 p-3 rounded border border-border bg-bg">
            <div className="w-2 h-2 rounded-full mt-1 shrink-0"
              style={{ background: item.color }} />
            <div>
              <p className="font-mono text-[10px] font-semibold" style={{ color: item.color }}>
                {item.label}
              </p>
              <p className="text-[11px] text-text/70 mt-0.5 leading-relaxed">{item.desc}</p>
            </div>
          </motion.div>
        ))}
      </div>

      {/* Dot colour gradient legend */}
      <div className="flex items-center gap-3 mb-4 px-1">
        <span className="font-mono text-[10px] text-muted">Dot colour =</span>
        <div className="w-20 h-2 rounded-full"
          style={{ background:"linear-gradient(90deg,#3b82f6,#ef4444)" }} />
        <span className="font-mono text-[10px] text-muted">low value → high value</span>
      </div>

      {/* SHAP beeswarm image rendered by Python/matplotlib */}
      {imgSrc ? (
        <motion.div initial={{ opacity:0 }} animate={{ opacity:1 }}
          transition={{ duration:0.5 }}
          className="rounded border border-border overflow-hidden">
          <img src={imgSrc} alt="SHAP beeswarm"
            className="w-full" style={{ background:"#0c1018" }}
            onError={e => { e.target.parentElement.innerHTML =
              '<div class="h-40 flex items-center justify-center font-mono text-xs text-muted">SHAP image unavailable for this run</div>'; }}
          />
        </motion.div>
      ) : (
        <div className="h-40 flex items-center justify-center border border-border
          rounded bg-bg font-mono text-[11px] text-muted">
          No SHAP data
        </div>
      )}

      <Inference>
        Each dot represents one anomalous log entry. Each row is one of the top embedding
        dimensions ranked by mean absolute SHAP value. Dots spread far to the right indicate
        that dimension consistently pushed entries toward anomalous — the semantic content
        in that direction was structurally unusual compared to the normal baseline.
        Rows at the top had the greatest overall influence on the model decisions.
      </Inference>
    </Card>
  );
}