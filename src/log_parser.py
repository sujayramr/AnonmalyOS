"""
Step 1: Log Parsing using Drain3
File: src/log_parser.py

UPGRADES (v2):
  - Persistent Drain3 state: serialize/load per log_format so cluster knowledge
    accumulates across requests instead of resetting every time
  - Added LinuxSyslog, WindowsEvent, Apache regex patterns
  - BGL is_alert labels passed through for downstream weak supervision
  - Stratified sampling replaces hard max_lines truncation — preserves
    the full anomaly/normal distribution even when capping line count
"""

import re
import os
import json
import pickle
import random
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig


# ── Default state dir ─────────────────────────────────────────────────────────
_DEFAULT_STATE_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "drain3_state")


class LogParser:
    """
    Parses raw log files using Drain3 (streaming log parser).

    Supported formats: HDFS, BGL, SYSLOG, WINDOWS, APACHE
    Drain3 cluster state is persisted per format so templates accumulate
    across multiple requests — no more cold-start every upload.
    """

    # ── Regex patterns ────────────────────────────────────────────────────────
    HDFS_PATTERN = re.compile(
        r"(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+"
        r"(?P<level>\w+)\s+(?P<component>[\w.]+):\s+(?P<content>.+)"
    )
    BGL_PATTERN = re.compile(
        r"(?P<label>-|\w+)\s+(?P<timestamp>\d+)\s+(?P<date>\S+)\s+"
        r"(?P<node>\S+)\s+(?P<datetime>\S+)\s+(?P<nodename>\S+)\s+"
        r"(?P<type>\S+)\s+(?P<component>\S+)\s+(?P<level>\S+)\s+(?P<content>.+)"
    )
    # e.g. Jan 15 03:52:09 hostname sshd[1234]: message
    SYSLOG_PATTERN = re.compile(
        r"(?P<month>\w{3})\s+(?P<day>\s*\d+)\s+(?P<time>\d{2}:\d{2}:\d{2})\s+"
        r"(?P<host>\S+)\s+(?P<component>\S+?)(?:\[(?P<pid>\d+)\])?:\s+(?P<content>.+)"
    )
    # Windows Event Log CSV-like: timestamp,level,source,event_id,message
    WINDOWS_PATTERN = re.compile(
        r"(?P<timestamp>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}),\s*"
        r"(?P<level>\w+),\s*(?P<component>[^,]+),\s*(?P<event_id>\d+),\s*(?P<content>.+)"
    )
    # Apache combined log: IP - - [timestamp] "METHOD /path HTTP/1.x" status bytes
    APACHE_PATTERN = re.compile(
        r'(?P<ip>\S+)\s+\S+\s+\S+\s+\[(?P<timestamp>[^\]]+)\]\s+'
        r'"(?P<method>\S+)\s+(?P<path>\S+)\s+(?P<proto>[^"]+)"\s+'
        r'(?P<status>\d{3})\s+(?P<bytes>\S+)(?:\s+"(?P<referer>[^"]*)"'
        r'\s+"(?P<agent>[^"]*)")?'
    )

    _PARSERS = {
        "HDFS":    "_parse_hdfs_line",
        "BGL":     "_parse_bgl_line",
        "SYSLOG":  "_parse_syslog_line",
        "WINDOWS": "_parse_windows_line",
        "APACHE":  "_parse_apache_line",
    }

    def __init__(self, log_format="HDFS", config_path="drain3.ini",
                 state_dir=None):
        self.log_format = log_format.upper()
        self.config_path = config_path
        self.state_dir   = state_dir or _DEFAULT_STATE_DIR
        os.makedirs(self.state_dir, exist_ok=True)
        self.state_path  = os.path.join(
            self.state_dir, f"drain3_{self.log_format}.bin")
        self.template_miner = self._init_drain3()

    # ── Drain3 with persistent state ─────────────────────────────────────────

    def _init_drain3(self) -> TemplateMiner:
        config = TemplateMinerConfig()
        if os.path.exists(self.config_path):
            config.load(self.config_path)
        else:
            config.drain_sim_th       = 0.4
            config.drain_depth        = 4
            config.drain_max_children = 100

        config.snapshot_interval_minutes = 0
        miner = TemplateMiner(config=config)
        if os.path.exists(self.state_path):
            try:
                miner.load_state(self.state_path)
                n = len(miner.drain.id_to_cluster)
                print(f"[LogParser] Drain3 state loaded for {self.log_format}: "
                      f"{n} existing clusters.")
            except Exception as e:
                print(f"[LogParser] Could not load Drain3 state ({e}), starting fresh.")
        else:
            print(f"[LogParser] No existing Drain3 state for {self.log_format} — fresh start.")

        return miner

    def _save_drain3_state(self):
        """Persist current Drain3 cluster state to disk."""
        try:
            self.template_miner.save_state(self.state_path)
            n = len(self.template_miner.drain.id_to_cluster)
            print(f"[LogParser] Drain3 state saved: {n} clusters for {self.log_format}.")
        except Exception as e:
            print(f"[LogParser] Warning: could not save Drain3 state: {e}")

    # ── Per-format line parsers ───────────────────────────────────────────────

    def _parse_hdfs_line(self, line: str) -> dict:
        m = self.HDFS_PATTERN.match(line.strip())
        if m:
            return m.groupdict()
        return {"content": line.strip(), "level": "UNKNOWN",
                "component": "UNKNOWN", "date": "", "time": "", "pid": ""}

    def _parse_bgl_line(self, line: str) -> dict:
        m = self.BGL_PATTERN.match(line.strip())
        if m:
            d = m.groupdict()
            d["is_alert"] = d["label"] != "-"
            return d
        return {"content": line.strip(), "level": "UNKNOWN",
                "component": "UNKNOWN", "label": "-", "is_alert": False,
                "timestamp": "0", "node": "UNKNOWN"}

    def _parse_syslog_line(self, line: str) -> dict:
        m = self.SYSLOG_PATTERN.match(line.strip())
        if m:
            d = m.groupdict()
            d.setdefault("level", "INFO")
            return d
        return {"content": line.strip(), "level": "UNKNOWN",
                "component": "UNKNOWN", "host": "UNKNOWN"}

    def _parse_windows_line(self, line: str) -> dict:
        m = self.WINDOWS_PATTERN.match(line.strip())
        if m:
            return m.groupdict()
        return {"content": line.strip(), "level": "UNKNOWN",
                "component": "UNKNOWN", "event_id": "0"}

    def _parse_apache_line(self, line: str) -> dict:
        m = self.APACHE_PATTERN.match(line.strip())
        if m:
            d = m.groupdict()
            status = int(d.get("status", 200))
            d["level"] = "ERROR" if status >= 500 else \
                         "WARN"  if status >= 400 else "INFO"
            d["content"] = f"{d['method']} {d['path']} {d['status']}"
            return d
        return {"content": line.strip(), "level": "UNKNOWN",
                "component": "apache", "status": "0"}

    # ── Core parse logic ─────────────────────────────────────────────────────

    def parse_line(self, line: str) -> dict | None:
        parser_method = self._PARSERS.get(self.log_format)
        if parser_method is None:
            # Fallback: treat entire line as content
            fields = {"content": line.strip(), "level": "UNKNOWN",
                      "component": "UNKNOWN"}
        else:
            fields = getattr(self, parser_method)(line)

        content = fields.get("content", line.strip())
        if not content:
            return None

        result = self.template_miner.add_log_message(content)
        fields["template"]   = result["template_mined"]
        fields["cluster_id"] = result["cluster_id"]
        fields["raw_log"]    = line.strip()
        return fields

    # ── Stratified sampling ───────────────────────────────────────────────────

    @staticmethod
    def _stratified_sample(lines: list, max_lines: int) -> list:
        """
        Stratified reservoir-style sampling: preserves the density
        of lines throughout the file (not just the first max_lines).
        Splits file into equal-sized buckets and samples proportionally.
        """
        if len(lines) <= max_lines:
            return lines
        bucket_count = max_lines
        bucket_size  = len(lines) / bucket_count
        sampled = []
        for i in range(bucket_count):
            start = int(i * bucket_size)
            end   = int((i + 1) * bucket_size)
            bucket = lines[start:end]
            if bucket:
                sampled.append(random.choice(bucket))
        return sampled

    # ── File parsing entry point ─────────────────────────────────────────────

    def parse_file(self, filepath: str, max_lines: int = 50000) -> pd.DataFrame:
        """
        Parse a log file and return a DataFrame.
        Uses stratified sampling to preserve distribution when capping lines.
        Saves Drain3 state after parsing.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Log file not found: {filepath}")

        print(f"[LogParser] Reading {filepath}...")
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            all_lines = [l for l in f if l.strip()]

        total_raw = len(all_lines)
        lines = self._stratified_sample(all_lines, max_lines)
        print(f"[LogParser] {total_raw} non-empty lines → "
              f"stratified sample: {len(lines)} lines (max_lines={max_lines})")

        records = []
        for line in lines:
            parsed = self.parse_line(line)
            if parsed:
                records.append(parsed)

        df = pd.DataFrame(records)
        df["line_number"] = range(len(df))

        n_templates = df["cluster_id"].nunique() if "cluster_id" in df.columns else 0
        print(f"[LogParser] Parsed {len(df)} log lines, "
              f"found {n_templates} unique templates.")

        # Persist updated Drain3 state
        self._save_drain3_state()
        return df

    def save_parsed(self, df: pd.DataFrame, output_path: str):
        """Save parsed logs to CSV."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"[LogParser] Saved parsed logs to {output_path}")


if __name__ == "__main__":
    import tempfile

    parser = LogParser(log_format="HDFS")
    sample_logs = [
        "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906",
        "081109 203518 143 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_-1608999687919862906 terminating",
        "081109 203519 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/rand3 blk_-1608999687919862906",
        "081109 203520 143 ERROR dfs.DataNode$DataXceiver: Exception in receiveBlock for block blk_-1608999687919862906",
        "081109 203521 143 WARN dfs.DataNode: IOException in receiveBlock for block blk_-1608999687919862906",
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
        f.write("\n".join(sample_logs))
        tmp = f.name

    df = parser.parse_file(tmp)
    print(df[["level", "component", "template", "cluster_id"]].to_string())
    os.unlink(tmp)