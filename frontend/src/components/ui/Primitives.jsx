// Primitives.jsx
import React, { useState } from "react";
import { motion } from "framer-motion";

// ── Card ──────────────────────────────────────────────────────────────────────
export function Card({ children, className = "", glow = false }) {
  return (
    <div className={`
      bg-surface border border-border rounded-lg
      ${glow ? "glow-border shadow-glow" : ""}
      ${className}
    `}>
      {children}
    </div>
  );
}

// ── Section label ─────────────────────────────────────────────────────────────
export function Label({ children }) {
  return (
    <p className="font-mono text-[10px] tracking-[0.15em] uppercase text-muted mb-2">
      {children}
    </p>
  );
}

// ── Risk badge ────────────────────────────────────────────────────────────────
const RISK = {
  CRITICAL: { bg: "bg-red/10",    border: "border-red/30",    text: "text-red"    },
  HIGH:     { bg: "bg-amber/10",  border: "border-amber/30",  text: "text-amber"  },
  MEDIUM:   { bg: "bg-green/10",  border: "border-green/30",  text: "text-green"  },
  LOW:      { bg: "bg-blue/10",   border: "border-blue/30",   text: "text-blue"   },
};
export function RiskBadge({ level }) {
  const s = RISK[level?.toUpperCase()] || RISK.LOW;
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded border
      font-mono text-[10px] tracking-widest ${s.bg} ${s.border} ${s.text}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${s.text.replace("text","bg")} pulse-dot`} />
      {level?.toUpperCase()}
    </span>
  );
}

// ── Stat card ─────────────────────────────────────────────────────────────────
export function Stat({ label, value, sub, accent }) {
  return (
    <Card className="p-4">
      <p className="font-mono text-[10px] tracking-[0.14em] uppercase text-muted mb-1">
        {label}
      </p>
      <p className={`font-mono text-2xl font-semibold ${accent || "text-bright"}`}>
        {value}
      </p>
      {sub && <p className="text-[11px] text-muted mt-0.5">{sub}</p>}
    </Card>
  );
}

// ── Inference box (ReactBits-inspired left-border callout) ────────────────────
export function Inference({ children }) {
  return (
    <motion.div
      initial={{ opacity: 0, x: -6 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.3 }}
      className="mt-3 pl-3 border-l-2 border-blue/40 text-[12px] text-text/80 leading-relaxed"
    >
      <span className="text-blue/60 font-mono text-[10px] tracking-widest uppercase mr-2">Inference</span>
      {children}
    </motion.div>
  );
}

// ── Tabs ──────────────────────────────────────────────────────────────────────
export function Tabs({ tabs, children }) {
  const [active, setActive] = useState(0);
  return (
    <div>
      <div className="flex border-b border-border mb-6 gap-0">
        {tabs.map((t, i) => (
          <button
            key={i}
            onClick={() => setActive(i)}
            className={`px-5 py-2.5 font-mono text-[11px] tracking-[0.1em] uppercase transition-colors
              border-b-2 -mb-px
              ${active === i
                ? "border-blue text-blue"
                : "border-transparent text-muted hover:text-dim"
              }`}
          >
            {t}
          </button>
        ))}
      </div>
      <motion.div
        key={active}
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.2 }}
      >
        {React.Children.toArray(children)[active]}
      </motion.div>
    </div>
  );
}

// ── Terminal log line ─────────────────────────────────────────────────────────
export function LogLine({ text, anomalous }) {
  return (
    <div className={`font-mono text-[11px] px-3 py-1.5 rounded border mb-1 leading-relaxed
      ${anomalous
        ? "bg-red/5 border-red/15 text-red/80"
        : "bg-surface border-border text-dim"
      }`}>
      {anomalous && <span className="text-red mr-2">▶</span>}
      {text}
    </div>
  );
}

// ── Progress bar ──────────────────────────────────────────────────────────────
export function ProgressBar({ value, label }) {
  return (
    <div className="mb-2">
      {label && (
        <div className="flex justify-between mb-1">
          <span className="font-mono text-[10px] text-muted">{label}</span>
          <span className="font-mono text-[10px] text-blue">{value}%</span>
        </div>
      )}
      <div className="h-1 bg-border rounded-full overflow-hidden">
        <motion.div
          className="h-full bg-blue rounded-full"
          initial={{ width: 0 }}
          animate={{ width: `${value}%` }}
          transition={{ duration: 0.5, ease: "easeOut" }}
        />
      </div>
    </div>
  );
}