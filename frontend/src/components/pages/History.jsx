// D:\AnomalyOS_MERN\frontend\src\components\pages\History.jsx
import React, { useEffect, useState } from "react";
import axios from "axios";
import { motion } from "framer-motion";
import { Clock, AlertTriangle } from "lucide-react";
import { Card, Label, RiskBadge } from "../ui/Primitives";

export default function History() {
  const [runs,    setRuns]    = useState([]);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState(null);
  
  useEffect(() => {
    axios.get("/api/runs")
      .then(r  => setRuns(r.data))
      .catch(() => setError("Could not load run history. MongoDB may be unavailable."))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="px-6 py-10 max-w-4xl mx-auto fade-up">
      <div className="mb-8">
        <div className="flex items-center gap-2 mb-1">
          <Clock size={13} className="text-muted" />
          <span className="font-mono text-[10px] text-muted tracking-[0.15em] uppercase">
            Run History
          </span>
        </div>
        <h1 className="text-xl font-semibold text-bright">Previous Analyses</h1>
        <p className="text-dim text-[13px] mt-1">Stored in MongoDB — last 20 runs</p>
      </div>

      {loading && (
        <div className="flex items-center gap-2 text-muted font-mono text-[12px]">
          <span className="w-1.5 h-1.5 rounded-full bg-blue pulse-dot" />
          Loading...
        </div>
      )}

      {error && (
        <div className="flex items-center gap-2 p-3 rounded border border-amber/30 bg-amber/5">
          <AlertTriangle size={13} className="text-amber" />
          <p className="font-mono text-[11px] text-amber/80">{error}</p>
        </div>
      )}

      {!loading && !error && runs.length === 0 && (
        <Card className="p-8 text-center">
          <p className="font-mono text-[11px] text-muted">No runs found. Analyse a log file first.</p>
        </Card>
      )}

      <div className="space-y-3">
        {runs.map((run, i) => (
          <motion.div
            key={run.run_id || i}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.05 }}
          >
            <Card className="p-4 hover:border-muted/30 transition-colors cursor-default">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <RiskBadge level={run.peak_level || "LOW"} />
                  <div>
                    <p className="font-mono text-[12px] text-text">
                      {run.filename || run.run_id}
                    </p>
                    <p className="font-mono text-[10px] text-muted mt-0.5">
                      {run.log_format} ·{" "}
                      {new Date(run.timestamp).toLocaleString()}
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-6 text-right">
                  <div>
                    <p className="font-mono text-[10px] text-muted uppercase tracking-wider">Logs</p>
                    <p className="font-mono text-[13px] text-text">
                      {run.total_logs?.toLocaleString() ?? "—"}
                    </p>
                  </div>
                  <div>
                    <p className="font-mono text-[10px] text-muted uppercase tracking-wider">Anomalies</p>
                    <p className="font-mono text-[13px] text-red">
                      {run.anomaly_count?.toLocaleString() ?? "—"}
                    </p>
                  </div>
                  <div>
                    <p className="font-mono text-[10px] text-muted uppercase tracking-wider">Peak Risk</p>
                    <p className="font-mono text-[13px] text-amber">
                      {run.peak_risk?.toFixed(1) ?? "—"}
                    </p>
                  </div>
                </div>
              </div>
            </Card>
          </motion.div>
        ))}
      </div>
    </div>
  );
}
