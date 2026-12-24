"""
LogHub Parser for Real Log Data.

This module provides parsers for real LogHub datasets including HDFS, BGL,
OpenStack, and Apache logs. These parsers handle authentic log formats from
production systems and are used for creating realistic evaluation scenarios.
"""

import re
import os
import sys
import random
from datetime import datetime, timezone
from typing import List, Dict, Tuple, Optional, Any, NamedTuple

# Support both package and direct execution modes
if __package__:
    from .models import DifficultyLevel, LogLine
    from .config import get_logger
else:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from models import DifficultyLevel, LogLine
    from config import get_logger

# Set up logging for this module
logger = get_logger(__name__)


# Real LogHub files go here; scripts/fetch_loghub.py downloads and checksums them.
DEFAULT_LOGHUB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "loghub")


class LogHubMetadata(NamedTuple):
    """Metadata for parsed LogHub data."""

    source: str  # HDFS, BGL, OpenStack, Apache
    time_range: Tuple[datetime, datetime]
    components: List[str]
    severities: List[str]
    total_lines: int
    has_labels: bool
    labels: Optional[Dict[int, str]] = None  # line_index -> label


class LogHubParser:
    """
    Shared behaviour for one LogHub format.

    Subclasses translate between a raw line and a normalized LogLine in both
    directions. ``render`` matters as much as parsing: injected anomalies are
    written in the source's own format so they do not stand out by shape.
    """

    SOURCE = ""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self._last_timestamp = datetime(2000, 1, 1).isoformat()

    def parse_line(self, line: str, line_number: int = 0) -> Optional[LogLine]:
        """Parse one raw line. Returns None for blank lines and comments."""
        line = line.strip()
        if not line or line.startswith("##"):
            return None
        parsed = self._parse(line) or self._parse_fallback(line)
        self._last_timestamp = parsed.timestamp
        return parsed

    def _parse(self, line: str) -> Optional[LogLine]:
        raise NotImplementedError

    def render(self, line: LogLine) -> str:
        """Format a normalized line the way this source writes it."""
        raise NotImplementedError

    @staticmethod
    def _normalize_severity(level: str) -> str:
        """Map a source-specific level to DEBUG, INFO, WARN or ERROR."""
        level = level.upper()
        if level in ("ERROR", "ERR", "FATAL", "SEVERE", "CRITICAL", "CRIT", "ALERT", "EMERG"):
            return "ERROR"
        if level in ("WARN", "WARNING"):
            return "WARN"
        if level in ("DEBUG", "TRACE"):
            return "DEBUG"
        return "INFO"

    def _parse_fallback(self, line: str) -> LogLine:
        """
        Keep a line that does not match the format.

        It inherits the previous line's timestamp; using the wall clock here would
        make episodes irreproducible and scatter ground-truth windows.
        """
        lowered = line.lower()
        severity = "ERROR" if "error" in lowered else "WARN" if "warn" in lowered else "INFO"
        return LogLine(
            timestamp=self._last_timestamp,
            severity=severity,
            component="unknown",
            message=line,
            raw_line=line,
        )

    def parse_file(
        self, filepath: str, max_lines: Optional[int] = None
    ) -> Tuple[List[LogLine], LogHubMetadata]:
        """Parse a log file, returning lines in time order."""
        lines = []
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            for i, raw in enumerate(f):
                if max_lines and i >= max_lines:
                    break
                parsed = self.parse_line(raw, i)
                if parsed:
                    lines.append(parsed)
        lines.sort(key=lambda line: line.timestamp)  # stable: ties keep file order

        epoch = datetime(2000, 1, 1)
        return lines, LogHubMetadata(
            source=self.SOURCE,
            time_range=(
                datetime.fromisoformat(lines[0].timestamp) if lines else epoch,
                datetime.fromisoformat(lines[-1].timestamp) if lines else epoch,
            ),
            components=sorted({line.component for line in lines}),
            severities=sorted({line.severity for line in lines}),
            total_lines=len(lines),
            has_labels=False,
        )


class HDFSLogParser(LogHubParser):
    """
    Parser for HDFS (Hadoop Distributed File System) logs.

    081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block ...
    """

    SOURCE = "HDFS"
    PATTERN = re.compile(
        r"^(?P<stamp>\d{6}\s+\d{6})\s+(?P<pid>\d+)\s+(?P<level>\w+)\s+"
        r"(?P<source>[\w.$]+):\s*(?P<content>.*)$"  # $ separates Java inner classes
    )

    def _parse(self, line: str) -> Optional[LogLine]:
        match = self.PATTERN.match(line)
        if not match:
            return None
        stamp = datetime.strptime(" ".join(match["stamp"].split()), "%y%m%d %H%M%S")
        return LogLine(
            timestamp=stamp.isoformat(),
            severity=self._normalize_severity(match["level"]),
            component=match["source"],
            message=match["content"],
            raw_line=line,
        )

    def render(self, line: LogLine) -> str:
        """Format as an HDFS line."""
        stamp = datetime.fromisoformat(line.timestamp).strftime("%y%m%d %H%M%S")
        pid = self.rng.randint(10, 9999)
        return f"{stamp} {pid} {line.severity} {line.component}: {line.message}"


class BGLLogParser(LogHubParser):
    """
    Parser for BGL (Blue Gene/L) supercomputer logs.

    - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 \\
      RAS KERNEL INFO instruction cache parity error corrected

    The first column is LogHub's alert label. It is an answer key for LogHub's own
    task, so it is blanked here rather than shown to the agent.
    """

    SOURCE = "BGL"
    PATTERN = re.compile(
        r"^\S+\s+(?P<rest>\d+\s+[\d.]+\s+(?P<node>\S+)\s+"
        r"(?P<stamp>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d{6})\s+\S+\s+"
        r"\w+\s+\w+\s+(?P<level>\w+)\s*(?P<message>.*))$"
    )

    def _parse(self, line: str) -> Optional[LogLine]:
        match = self.PATTERN.match(line)
        if not match:
            return None
        return LogLine(
            timestamp=datetime.strptime(match["stamp"], "%Y-%m-%d-%H.%M.%S.%f").isoformat(),
            severity=self._normalize_severity(match["level"]),
            component=match["node"],
            message=match["message"],
            raw_line=f"- {match['rest']}",
        )

    def render(self, line: LogLine) -> str:
        """Format as a BGL line."""
        at = datetime.fromisoformat(line.timestamp)
        epoch = int((at - datetime(1970, 1, 1)).total_seconds())
        level = "WARNING" if line.severity == "WARN" else line.severity
        return (
            f"- {epoch} {at:%Y.%m.%d} {line.component} {at:%Y-%m-%d-%H.%M.%S.%f} "
            f"{line.component} RAS KERNEL {level} {line.message}"
        )


class OpenStackLogParser(LogHubParser):
    """
    Parser for OpenStack logs, in the LogHub and plain ISO layouts.

    nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.wsgi [req-...] ...
    2024-01-15T10:23:45.123456Z INFO nova.compute.manager Starting instance ...
    """

    SOURCE = "OpenStack"
    PATTERN = re.compile(
        r"^(?:(?P<file>\S+\.log\S*)\s+)?(?P<stamp>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\.\d+)Z?\s+"
        r"(?:(?P<pid>\d+)\s+)?(?P<level>[A-Z]+)\s+(?P<source>\S+)\s+(?P<message>.*)$"
    )

    def __init__(self, seed: Optional[int] = None):
        super().__init__(seed)
        self._files: Dict[str, str] = {}
        self._iso_layout = False

    def _parse(self, line: str) -> Optional[LogLine]:
        match = self.PATTERN.match(line)
        if not match:
            return None
        self._iso_layout = "T" in match["stamp"]
        if match["file"]:
            self._files[match["source"]] = match["file"]
        return LogLine(
            timestamp=datetime.fromisoformat(match["stamp"].ljust(26, "0")).isoformat(),
            severity=self._normalize_severity(match["level"]),
            component=match["source"],
            message=match["message"],
            raw_line=line,
        )

    def render(self, line: LogLine) -> str:
        """Format in whichever OpenStack layout was parsed."""
        at = datetime.fromisoformat(line.timestamp)
        level = "WARNING" if line.severity == "WARN" else line.severity
        if self._iso_layout:
            return f"{at:%Y-%m-%dT%H:%M:%S.%f}Z {level} {line.component} {line.message}"
        prefix = self._files.get(line.component, "")
        stamp = f"{at:%Y-%m-%d %H:%M:%S.%f}"[:-3]
        pid = self.rng.randint(2000, 29999)
        return f"{prefix} {stamp} {pid} {level} {line.component} [-] {line.message}".lstrip()


class ApacheLogParser(LogHubParser):
    """
    Parser for Apache httpd logs: the error log (LogHub) and the access log.

    [Sun Dec 04 04:47:44 2005] [notice] workerEnv.init() ok /etc/httpd/conf/workers2.properties
    192.168.1.10 - - [15/Jan/2024:10:30:45 +0000] "GET /index.html HTTP/1.1" 200 4523 "-" "..."

    The component is ``apache_<client ip>`` when there is a client, otherwise the
    module that logged the line (``mod_jk``, ``workerEnv.init``).
    """

    SOURCE = "Apache"
    ERROR_PATTERN = re.compile(
        r"^\[(?P<stamp>\w{3} \w{3} \d+ \d{2}:\d{2}:\d{2} \d{4})\]\s*\[(?P<level>\w+)\]\s*"
        r"(?:\[client (?P<client>[^\]]+)\]\s*)?(?P<message>.*)$"
    )
    ACCESS_PATTERN = re.compile(
        r"^(?P<client>[\d.]+)\s+\S+\s+\S+\s+\[(?P<stamp>[^\]]+)\]\s+(?P<message>\"[^\"]*\"\s+"
        r"(?P<status>\d{3}).*)$"
    )

    def _parse(self, line: str) -> Optional[LogLine]:
        match = self.ERROR_PATTERN.match(line)
        if match:
            words = match["message"].split()
            module = words[0].strip("()") if words else "httpd"
            return LogLine(
                timestamp=datetime.strptime(match["stamp"], "%a %b %d %H:%M:%S %Y").isoformat(),
                severity=self._normalize_severity(match["level"]),
                component=f"apache_{match['client']}" if match["client"] else module,
                message=match["message"],
                raw_line=line,
            )
        match = self.ACCESS_PATTERN.match(line)
        if match:
            stamp = datetime.strptime(match["stamp"], "%d/%b/%Y:%H:%M:%S %z")
            return LogLine(
                timestamp=stamp.astimezone(timezone.utc).replace(tzinfo=None).isoformat(),
                severity="ERROR" if int(match["status"]) >= 500 else "INFO",
                component=f"apache_{match['client']}",
                message=match["message"],
                raw_line=line,
            )
        return None

    def render(self, line: LogLine) -> str:
        """Format as an Apache error-log line."""
        stamp = datetime.fromisoformat(line.timestamp).strftime("%a %b %d %H:%M:%S %Y")
        level = {"ERROR": "error", "WARN": "warn"}.get(line.severity, "notice")
        client = line.component.removeprefix("apache_")
        origin = f"[client {client}]" if client != line.component else line.component
        return f"[{stamp}] [{level}] {origin} {line.message}"


class LogHubFactory:
    """
    Factory for creating LogHub parsers based on log source type.

    Supports:
    - HDFS: Hadoop Distributed File System logs
    - BGL: Blue Gene/L supercomputer logs
    - OpenStack: OpenStack infrastructure logs
    - Apache: Apache web server error logs
    """

    PARSERS = {
        "HDFS": HDFSLogParser,
        "BGL": BGLLogParser,
        "OpenStack": OpenStackLogParser,
        "Apache": ApacheLogParser,
    }

    @classmethod
    def get_parser(cls, source: str, seed: Optional[int] = None):
        """
        Get a parser for the specified log source.

        Args:
            source: Log source name (HDFS, BGL, OpenStack, Apache)
            seed: Optional random seed

        Returns:
            Appropriate parser instance
        """
        by_name = {name.lower(): parser for name, parser in cls.PARSERS.items()}
        parser_class = by_name.get(source.lower())
        if parser_class is None:
            raise ValueError(f"Unknown log source: {source}. Available: {list(cls.PARSERS.keys())}")
        return parser_class(seed=seed)

    @classmethod
    def parse_file(
        cls, filepath: str, source: Optional[str] = None, max_lines: Optional[int] = None
    ) -> Tuple[List[LogLine], LogHubMetadata]:
        """
        Parse a log file, auto-detecting the source if not specified.

        Args:
            filepath: Path to the log file
            source: Optional source type hint
            max_lines: Optional maximum lines to parse

        Returns:
            Tuple of (parsed lines, metadata)
        """
        if source is None:
            source = cls._detect_source(filepath)

        parser = cls.get_parser(source)
        return parser.parse_file(filepath, max_lines=max_lines)

    @classmethod
    def _detect_source(cls, filepath: str) -> str:
        """Auto-detect log source from filepath or content."""
        filepath_lower = filepath.lower()

        # Detect from filename
        if "hdfs" in filepath_lower:
            return "HDFS"
        elif "bgl" in filepath_lower:
            return "BGL"
        elif "openstack" in filepath_lower:
            return "OpenStack"
        elif "apache" in filepath_lower:
            return "Apache"

        # Try to detect from content
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                sample = f.read(1000)

                # HDFS LogHub format: YYMMDD HHMMSS PID LEVEL component:
                if re.search(r"\d{6}\s+\d{6}\s+\d+\s+(INFO|WARN|ERROR|FATAL)\s+dfs\.", sample):
                    return "HDFS"
                # BGL format: YYYY-MM-DD-HH.MM.SS.microseconds
                elif re.search(r"\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}", sample):
                    return "BGL"
                # Apache format: [Day Mon DD HH:MM:SS YYYY]
                elif re.search(r"\[\w+ \w+ \d+ \d{2}:\d{2}:\d{2}", sample):
                    return "Apache"
                # OpenStack format: YYYY-MM-DD HH:MM:SS.microseconds
                elif re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+", sample):
                    return "OpenStack"
        except (IOError, UnicodeDecodeError) as e:
            logger.debug("Failed to auto-detect log format from %s: %s", filepath, e)

        # Default to HDFS
        return "HDFS"

    @classmethod
    def list_sources(cls) -> List[str]:
        """List all available log sources."""
        return list(cls.PARSERS.keys())


class LogHubSampler:
    """
    Samples and slices LogHub data for environment episodes.

    This class handles:
    - Random sampling of log segments
    - Segment size based on difficulty
    - Ground truth extraction for evaluation
    """

    DIFFICULTY_SIZES = {
        DifficultyLevel.EASY: (400, 600),
        DifficultyLevel.MEDIUM: (800, 1200),
        DifficultyLevel.HARD: (1500, 2500),
    }

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def sample_segment(
        self,
        logs: List[LogLine],
        difficulty: DifficultyLevel,
        anomaly_region: Optional[Tuple[int, int]] = None,
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """
        Sample a segment of logs for an episode.

        Args:
            logs: Full log list
            difficulty: Target difficulty
            anomaly_region: Optional (start, end) indices for anomaly location

        Returns:
            Tuple of (sampled logs, metadata including ground truth)
        """
        if not logs:
            return [], {}

        # Determine segment size
        min_size, max_size = self.DIFFICULTY_SIZES.get(difficulty, (500, 1000))
        segment_size = self.rng.randint(min_size, max_size)

        # Clamp to available logs
        segment_size = min(segment_size, len(logs))

        # Determine start position
        if anomaly_region:
            # Ensure anomaly is in the segment
            anom_start, anom_end = anomaly_region

            # Anomaly should be in middle 60% of segment
            buffer = segment_size * 0.2
            min_start = max(0, int(anom_end - segment_size + buffer))
            max_start = min(len(logs) - segment_size, int(anom_start - buffer))

            if max_start > min_start:
                start_idx = self.rng.randint(min_start, max_start)
            else:
                start_idx = min_start
        else:
            # Random segment from middle 80%
            margin = len(logs) * 0.1
            min_start = int(margin)
            max_start = int(len(logs) - segment_size - margin)
            start_idx = (
                self.rng.randint(min_start, max_start) if max_start > min_start else min_start
            )

        # Extract segment
        segment = logs[start_idx : start_idx + segment_size]

        # Generate ground truth
        ground_truth = {
            "source_idx": start_idx,
            "segment_size": len(segment),
            "total_size": len(logs),
        }

        return segment, ground_truth

    def create_eval_sample(
        self, logs: List[LogLine], metadata: LogHubMetadata, difficulty: DifficultyLevel
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """
        Create an evaluation sample with ground truth from labeled data.

        Args:
            logs: Full log list
            metadata: LogHub metadata
            difficulty: Target difficulty

        Returns:
            Tuple of (sampled logs, ground truth)
        """
        segment, ground_truth = self.sample_segment(logs, difficulty)

        # Add metadata
        ground_truth.update(
            {
                "log_source": metadata.source,
                "difficulty": difficulty.value,
            }
        )

        return segment, ground_truth


def load_loghub_sample(
    source: str,
    data_dir: str = DEFAULT_LOGHUB_DIR,
    max_lines: Optional[int] = None,
    seed: Optional[int] = None,
) -> Tuple[List[LogLine], LogHubMetadata]:
    """
    Load a sample from LogHub data.

    Args:
        source: Log source (HDFS, BGL, OpenStack, Apache)
        data_dir: Directory containing LogHub data
        max_lines: Optional maximum lines to load
        seed: Optional random seed

    Returns:
        Tuple of (parsed logs, metadata)
    """
    if source.lower() not in {name.lower() for name in LogHubFactory.PARSERS}:
        raise ValueError(f"Unknown source: {source}")

    filepath = os.path.join(data_dir, f"{source.lower()}_2k.log")

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"LogHub file not found: {filepath}. Run: python scripts/fetch_loghub.py"
        )

    return LogHubFactory.parse_file(filepath, source=source, max_lines=max_lines)
