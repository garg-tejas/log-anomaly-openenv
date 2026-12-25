"""
LogHub Parser for Real Log Data.

This module provides parsers for real LogHub datasets including HDFS, BGL,
OpenStack, and Apache logs. These parsers handle authentic log formats from
production systems and are used for creating realistic evaluation scenarios.
"""

import re
import os
import random
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from models import LogLine, LogSource


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


class LogHubParser:
    """
    Shared behaviour for one LogHub format.

    Subclasses translate between a raw line and a normalized LogLine in both
    directions. ``render`` matters as much as parsing: injected anomalies are
    written in the source's own format so they do not stand out by shape.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self._last_timestamp = datetime(2000, 1, 1).isoformat()

    def parse_line(self, line: str) -> Optional[LogLine]:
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

    def parse_file(self, filepath: str) -> List[LogLine]:
        """Parse a log file, returning lines in time order."""
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            lines = [parsed for raw in f if (parsed := self.parse_line(raw))]
        lines.sort(key=lambda line: line.timestamp)  # stable: ties keep file order
        return lines


class HDFSLogParser(LogHubParser):
    """
    Parser for HDFS (Hadoop Distributed File System) logs.

    081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block ...
    """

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
        """Get a parser for the specified log source."""
        by_name = {name.lower(): parser for name, parser in cls.PARSERS.items()}
        parser_class = by_name.get(source.lower())
        if parser_class is None:
            raise ValueError(f"Unknown log source: {source}. Available: {list(cls.PARSERS.keys())}")
        return parser_class(seed=seed)


class LogHubSampler:
    """Cuts a random segment for an episode out of a LogHub file."""

    def sample(
        self, source: LogSource, num_lines: int, seed: int
    ) -> Tuple[Optional[List[LogLine]], Optional[LogHubParser]]:
        """
        Return up to ``num_lines`` consecutive lines and the parser that read them.

        Uses the downloaded dataset if present, else the bundled sample. Returns
        ``(None, None)`` if there is neither.
        """
        name = source.value.lower()
        for path in (
            os.path.join(DATA_DIR, "loghub", f"{name}_2k.log"),
            os.path.join(DATA_DIR, f"{name}_sample.log"),
        ):
            if os.path.exists(path):
                parser = LogHubFactory.get_parser(source.value, seed=seed)
                lines = parser.parse_file(path)
                start = random.Random(seed).randint(0, max(0, len(lines) - num_lines))
                return lines[start : start + num_lines], parser
        return None, None
