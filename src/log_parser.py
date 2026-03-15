"""
Step 1: Log Parsing using Drain3
File: src/log_parser.py
"""

import re
import os
import json
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

class LogParser:
    """
    Parses raw log files using Drain3 (streaming log parser).
    Supports HDFS and BGL log formats.
    """

    # Regex patterns for different log formats
    HDFS_PATTERN = re.compile(
        r"(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+"
        r"(?P<level>\w+)\s+(?P<component>[\w.]+):\s+(?P<content>.+)"
    )
    BGL_PATTERN = re.compile(
        r"(?P<label>-|\w+)\s+(?P<timestamp>\d+)\s+(?P<date>\S+)\s+"
        r"(?P<node>\S+)\s+(?P<datetime>\S+)\s+(?P<nodename>\S+)\s+"
        r"(?P<type>\S+)\s+(?P<component>\S+)\s+(?P<level>\S+)\s+(?P<content>.+)"
    )

    def __init__(self, log_format="HDFS", config_path="drain3.ini"):
        self.log_format = log_format.upper()
        self.config_path = config_path
        self.template_miner = self._init_drain3()

    def _init_drain3(self):
        """Initialize Drain3 with config file or defaults."""
        config = TemplateMinerConfig()
        if os.path.exists(self.config_path):
            config.load(self.config_path)
        else:
            config.drain_sim_th = 0.4
            config.drain_depth = 4
            config.drain_max_children = 100
        return TemplateMiner(config=config)

    def _parse_hdfs_line(self, line):
        """Extract fields from a single HDFS log line."""
        match = self.HDFS_PATTERN.match(line.strip())
        if match:
            return match.groupdict()
        return {"content": line.strip(), "level": "UNKNOWN",
                "component": "UNKNOWN", "date": "", "time": "", "pid": ""}

    def _parse_bgl_line(self, line):
        """Extract fields from a single BGL log line."""
        match = self.BGL_PATTERN.match(line.strip())
        if match:
            d = match.groupdict()
            d["is_alert"] = d["label"] != "-"
            return d
        return {"content": line.strip(), "level": "UNKNOWN",
                "component": "UNKNOWN", "label": "-", "is_alert": False,
                "timestamp": "0", "node": "UNKNOWN"}

    def parse_line(self, line):
        """Parse a single log line based on configured format."""
        if self.log_format == "HDFS":
            fields = self._parse_hdfs_line(line)
        else:
            fields = self._parse_bgl_line(line)

        content = fields.get("content", line.strip())
        if not content:
            return None

        # Apply Drain3 to extract template
        result = self.template_miner.add_log_message(content)
        fields["template"] = result["template_mined"]
        fields["cluster_id"] = result["cluster_id"]
        fields["raw_log"] = line.strip()
        return fields

    def parse_file(self, filepath, max_lines=50000):
        """
        Parse a log file and return a DataFrame.
        max_lines: limit for faster prototype runs
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Log file not found: {filepath}")

        records = []
        print(f"[LogParser] Parsing {filepath} (max {max_lines} lines)...")

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                if not line.strip():
                    continue
                parsed = self.parse_line(line)
                if parsed:
                    records.append(parsed)

        df = pd.DataFrame(records)
        df["line_number"] = range(len(df))
        print(f"[LogParser] Parsed {len(df)} log lines, found {df['cluster_id'].nunique()} unique templates.")
        return df

    def save_parsed(self, df, output_path):
        """Save parsed logs to CSV."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"[LogParser] Saved parsed logs to {output_path}")


if __name__ == "__main__":
    # Quick test with a small synthetic sample
    parser = LogParser(log_format="HDFS")

    sample_logs = [
        "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906",
        "081109 203518 143 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_-1608999687919862906 terminating",
        "081109 203519 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/rand3 blk_-1608999687919862906",
        "081109 203520 143 ERROR dfs.DataNode$DataXceiver: Exception in receiveBlock for block blk_-1608999687919862906",
        "081109 203521 143 WARN dfs.DataNode: IOException in receiveBlock for block blk_-1608999687919862906",
    ]

    # Write to temp file
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
        f.write("\n".join(sample_logs))
        tmp_path = f.name

    df = parser.parse_file(tmp_path)
    print(df[["level", "component", "template", "cluster_id"]].to_string())
    os.unlink(tmp_path)
