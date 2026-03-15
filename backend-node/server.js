const express  = require("express");
const cors     = require("cors");
const multer   = require("multer");
const axios    = require("axios");
const mongoose = require("mongoose");
const FormData = require("form-data");
const fs       = require("fs");
const path     = require("path");
require("dotenv").config();

const app  = express();
const PORT = process.env.PORT || 5000;
const PY   = process.env.PYTHON_API || "http://localhost:8000";

// ── Middleware ────────────────────────────────────────────────────────────────
app.use(cors({ origin: "http://localhost:3000" }));
app.use(express.json());

const upload = multer({
  dest: "uploads/",
  limits: { fileSize: 200 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    const ok = [".log",".txt"].includes(path.extname(file.originalname).toLowerCase());
    cb(ok ? null : new Error("Only .log and .txt files allowed"), ok);
  },
});

// ── MongoDB ───────────────────────────────────────────────────────────────────
mongoose.connect(process.env.MONGO_URI || "mongodb://localhost:27017/anomalyos")
  .then(() => console.log("MongoDB connected"))
  .catch(e  => console.warn("MongoDB not connected:", e.message));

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

// ── Routes ─────────────────────────────────────────────────────────────────────

// Health check
app.get("/api/health", async (req, res) => {
  try {
    const py = await axios.get(`${PY}/health`, { timeout: 3000 });
    res.json({ node: "ok", python: py.data });
  } catch {
    res.json({ node: "ok", python: "unreachable" });
  }
});

// Upload and analyse
app.post("/api/analyse", upload.single("file"), async (req, res) => {
  const filePath = req.file?.path;
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });

    const form = new FormData();
    form.append("file", fs.createReadStream(filePath), req.file.originalname);
    form.append("log_format", req.body.log_format || "HDFS");
    form.append("max_lines",  req.body.max_lines  || "10000");

    const response = await axios.post(`${PY}/analyse`, form, {
      headers:        form.getHeaders(),
      timeout:        300000,
      maxContentLength: Infinity,
    });

    const data = response.data;

    // Save to MongoDB
    try {
      await Run.findOneAndUpdate(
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
      );
    } catch (dbErr) {
      console.warn("DB save failed (continuing):", dbErr.message);
    }

    res.json(data);
  } catch (err) {
    const detail = err.response?.data?.detail || err.message;
    res.status(500).json({ error: typeof detail === "object" ? detail.error : detail });
  } finally {
    if (filePath && fs.existsSync(filePath)) fs.unlinkSync(filePath);
  }
});

// SHAP image proxy
app.get("/api/shap-image/:runId", async (req, res) => {
  try {
    const response = await axios.get(`${PY}/shap-image/${req.params.runId}`, {
      responseType: "stream",
    });
    res.setHeader("Content-Type", "image/png");
    response.data.pipe(res);
  } catch {
    res.status(404).json({ error: "SHAP image not available" });
  }
});

// Run history from MongoDB
app.get("/api/runs", async (req, res) => {
  try {
    const runs = await Run.find({}, "-result")
      .sort({ timestamp: -1 }).limit(20);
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

app.listen(PORT, () => console.log(`Node API running on http://localhost:${PORT}`));
