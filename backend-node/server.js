// server.js — AnomalyOS Node.js Gateway
// UPGRADES (v2):
//   - Server-side 5-minute timeout middleware for /api/analyse
//   - Replace unlinkSync with async fs.unlink in finally (no Windows race)
//   - Improved error handling and logging

const express  = require("express");
const cors     = require("cors");
const multer   = require("multer");
const axios    = require("axios");
const mongoose = require("mongoose");
const FormData = require("form-data");
const fs       = require("fs");
const fsp      = require("fs/promises");   // async file operations
const path     = require("path");
require("dotenv").config();

const app  = express();
const PORT = process.env.PORT || 5000;
const PY   = process.env.PYTHON_API || "http://localhost:8000";

// ── Middleware ────────────────────────────────────────────────────────────────
app.use(cors({ origin: process.env.FRONTEND_ORIGIN || "http://localhost:3000" }));
app.use(express.json());

// Server-side timeout middleware for the analyse route (5 minutes)
// Prevents the client from seeing an infinite hang if the ML pipeline stalls.
function analyseTimeout(req, res, next) {
  const TIMEOUT_MS = 5 * 60 * 1000;   // 5 minutes
  res.setTimeout(TIMEOUT_MS, () => {
    console.error("[Timeout] /api/analyse exceeded 5 minutes — closing response.");
    res.status(503).json({
      error: "Analysis timed out after 5 minutes. "
           + "Try a smaller file or increase max_lines limit."
    });
  });
  next();
}

const upload = multer({
  dest: "uploads/",
  limits: { fileSize: 200 * 1024 * 1024 },   // 200 MB
  fileFilter: (req, file, cb) => {
    const ok = [".log", ".txt"].includes(
      path.extname(file.originalname).toLowerCase()
    );
    cb(ok ? null : new Error("Only .log and .txt files allowed"), ok);
  },
});

// ── MongoDB ───────────────────────────────────────────────────────────────────
mongoose
  .connect(process.env.MONGO_URI || "mongodb://localhost:27017/anomalyos")
  .then(() => console.log("[DB] MongoDB connected"))
  .catch((e) => console.warn("[DB] MongoDB not connected:", e.message));

const RunSchema = new mongoose.Schema({
  run_id:        { type: String, required: true, unique: true },
  timestamp:     { type: Date, default: Date.now },
  filename:      String,
  log_format:    String,
  total_logs:    Number,
  anomaly_count: Number,
  anomaly_rate:  Number,
  peak_risk:     Number,
  peak_level:    String,
  drift_events:  Number,
  result:        mongoose.Schema.Types.Mixed,
});
const Run = mongoose.model("Run", RunSchema);

// ── Helper: safe async file removal ─────────────────────────────────────────
async function safeUnlink(filePath) {
  if (!filePath) return;
  try {
    await fsp.unlink(filePath);
  } catch (err) {
    // ENOENT = file already gone — not an error
    if (err.code !== "ENOENT") {
      console.warn(`[Cleanup] Could not delete temp file ${filePath}:`, err.message);
    }
  }
}

// ── Routes ────────────────────────────────────────────────────────────────────

// Health check
app.get("/api/health", async (req, res) => {
  try {
    const py = await axios.get(`${PY}/health`, { timeout: 3000 });
    res.json({ node: "ok", python: py.data });
  } catch {
    res.json({ node: "ok", python: "unreachable" });
  }
});

// Upload and analyse — with timeout middleware
app.post("/api/analyse", analyseTimeout, upload.single("file"), async (req, res) => {
  const filePath = req.file?.path;
  try {
    if (!req.file) {
      return res.status(400).json({ error: "No file uploaded" });
    }

    const form = new FormData();
    form.append("file",       fs.createReadStream(filePath), req.file.originalname);
    form.append("log_format", req.body.log_format || "HDFS");
    form.append("max_lines",  req.body.max_lines  || "10000");

    console.log(`[Analyse] Forwarding ${req.file.originalname} to Python ML server...`);

    const response = await axios.post(`${PY}/analyse`, form, {
      headers:          form.getHeaders(),
      timeout:          300_000,          // 5 min axios timeout
      maxContentLength: Infinity,
      maxBodyLength:    Infinity,
    });

    const data = response.data;

    // Persist to MongoDB (non-blocking — don't fail request if DB is down)
    Run.findOneAndUpdate(
      { run_id: data.meta?.run_id },
      {
        run_id:        data.meta?.run_id,
        filename:      req.file.originalname,
        log_format:    data.meta?.log_format,
        total_logs:    data.meta?.total_logs,
        anomaly_count: data.meta?.anomaly_count,
        anomaly_rate:  data.meta?.anomaly_rate,
        peak_risk:     data.overall_risk?.peak_score,
        peak_level:    data.overall_risk?.peak_level,
        drift_events:  data.steps?.drift?.kl_drift_events,
        result:        data,
      },
      { upsert: true, new: true }
    ).catch((dbErr) =>
      console.warn("[DB] Save failed (continuing):", dbErr.message)
    );

    return res.json(data);

  } catch (err) {
    const detail = err.response?.data?.detail || err.message;
    console.error("[Analyse] Error:", typeof detail === "object"
      ? detail.error : detail);
    return res.status(500).json({
      error: typeof detail === "object" ? detail.error : String(detail),
    });
  } finally {
    // Async unlink — safe on Windows (no race with open file handles)
    await safeUnlink(filePath);
  }
});

// SHAP image proxy
app.get("/api/shap-image/:runId", async (req, res) => {
  try {
    const response = await axios.get(
      `${PY}/shap-image/${req.params.runId}`,
      { responseType: "stream", timeout: 10_000 }
    );
    res.setHeader("Content-Type", "image/png");
    response.data.pipe(res);
  } catch {
    res.status(404).json({ error: "SHAP image not available" });
  }
});

// Run history from MongoDB
app.get("/api/runs", async (req, res) => {
  try {
    const runs = await Run.find({}, "-result").sort({ timestamp: -1 }).limit(20);
    res.json(runs);
  } catch {
    res.status(500).json({ error: "DB unavailable" });
  }
});

// Single run detail
app.get("/api/runs/:runId", async (req, res) => {
  try {
    const run = await Run.findOne({ run_id: req.params.runId });
    if (!run) return res.status(404).json({ error: "Run not found" });
    res.json(run.result);
  } catch {
    res.status(500).json({ error: "DB unavailable" });
  }
});

// ── Start ─────────────────────────────────────────────────────────────────────
app.listen(PORT, () =>
  console.log(`[Node] API running on http://localhost:${PORT}`)
);