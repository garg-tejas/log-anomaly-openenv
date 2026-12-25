"""
Synthetic log generation and anomaly injection.
"""

import random
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional, Any

from models import AnomalyType, LogLine


class AnomalyInjector:
    """
    Injects synthetic anomalies into clean log data.

    Supports multiple anomaly types with configurable intensity
    and randomized placement.
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize the injector.

        Args:
            seed: Random seed for reproducibility
        """
        self.rng = random.Random(seed)

    def inject(
        self,
        logs: List[LogLine],
        anomaly_type: AnomalyType,
        intensity: float = 0.5,
        seed: Optional[int] = None,
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """
        Inject an anomaly into log data.

        Args:
            logs: Original log lines
            anomaly_type: Type of anomaly to inject
            intensity: Anomaly intensity (0.0 to 1.0)
            seed: Optional seed for this injection

        Returns:
            Tuple of (modified logs, ground truth metadata)
        """
        if seed is not None:
            self.rng = random.Random(seed)

        if anomaly_type == AnomalyType.ERROR_SPIKE:
            return self._inject_error_spike(logs, intensity)
        elif anomaly_type == AnomalyType.MEMORY_LEAK:
            return self._inject_memory_leak(logs, intensity)
        elif anomaly_type == AnomalyType.SERVICE_DROPOUT:
            return self._inject_service_dropout(logs, intensity)
        elif anomaly_type == AnomalyType.CASCADE_FAILURE:
            return self._inject_cascade_failure(logs, intensity)
        elif anomaly_type == AnomalyType.LATENCY_DEGRADATION:
            return self._inject_latency_degradation(logs, intensity)
        elif anomaly_type == AnomalyType.AUTH_ANOMALY:
            return self._inject_auth_anomaly(logs, intensity)
        else:
            raise ValueError(f"Unknown anomaly type: {anomaly_type}")

    @staticmethod
    def _components(logs: List[LogLine]) -> List[str]:
        """Known components, sorted: set order changes with PYTHONHASHSEED between processes."""
        return sorted({line.component for line in logs if line.component != "unknown"})

    def _random_window(self, total: int, min_frac: float, max_frac: float) -> Tuple[int, int]:
        """
        Pick a window of random length and position inside the middle 90% of the log.

        A fixed window would let an agent score full marks for timing without
        reading a single line of the anomaly.
        """
        size = max(2, int(total * self.rng.uniform(min_frac, max_frac)))
        start = self.rng.randint(total // 20, max(total // 20, total - total // 20 - size))
        return start, min(start + size, total)

    @staticmethod
    def _merge(logs: List[LogLine], inserts: Dict[int, List[LogLine]]) -> List[LogLine]:
        """Insert lines after the given original indices, keeping time order intact."""
        merged: List[LogLine] = []
        for i, line in enumerate(logs):
            merged.append(line)
            merged.extend(inserts.get(i, []))
        return merged

    @staticmethod
    def _evidence_window(inserts: Dict[int, List[LogLine]]) -> Dict[str, str]:
        """Ground-truth window: the first to the last line that shows the anomaly."""
        stamps = [line.timestamp for lines in inserts.values() for line in lines]
        return {"start_time": min(stamps), "end_time": max(stamps)}

    def _inject_error_spike(
        self, logs: List[LogLine], intensity: float
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """Inject error spike anomaly."""
        target_component = self.rng.choice(self._components(logs) or ["component_a"])

        # Define time window (somewhere in the middle 60% of logs)
        start_idx = len(logs) // 5
        end_idx = len(logs) * 4 // 5
        window_size = int((end_idx - start_idx) * intensity * 0.5) + 1
        window_start = self.rng.randint(start_idx, end_idx - window_size)
        window = range(window_start, window_start + window_size)

        # Errors ride along with the component's own traffic
        error_rate = intensity * 0.8 + 0.2
        slots = [i for i in window if logs[i].component == target_component]
        hits = [i for i in slots if self.rng.random() < error_rate]
        if len(hits) < 2:  # sparse component: still guarantee a visible spike
            hits = list(window)[:: max(1, window_size // 8)]
        inserts = {
            i: [self._generate_error_message(target_component, logs[i].timestamp)] for i in hits
        }

        return self._merge(logs, inserts), {
            "anomaly_type": AnomalyType.ERROR_SPIKE.value,
            "component": target_component,
            **self._evidence_window(inserts),
            "intensity": intensity,
        }

    def _inject_memory_leak(
        self, logs: List[LogLine], intensity: float
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """Inject memory leak anomaly."""
        components = self._components(logs) or ["jvm"]
        target_component = self.rng.choice(
            [
                c
                for c in components
                if any(m.lower() in c.lower() for m in ["jvm", "gc", "memory", "heap"])
            ]
            or components
        )

        start_idx, end_idx = self._random_window(len(logs), 0.25, 0.6)

        # Heap climbs steadily across the window
        inserts = {}
        leak_values = []
        for i in range(start_idx, end_idx):
            progress = (i - start_idx) / (end_idx - start_idx)
            leak_value = int(500 + progress * 2000 * intensity + self.rng.gauss(0, 50))
            leak_values.append(leak_value)
            inserts[i] = [
                self._generate_memory_log(target_component, logs[i].timestamp, leak_value)
            ]

        return self._merge(logs, inserts), {
            "anomaly_type": AnomalyType.MEMORY_LEAK.value,
            "component": target_component,
            **self._evidence_window(inserts),
            "intensity": intensity,
            "peak_memory": max(leak_values),
        }

    def _inject_service_dropout(
        self, logs: List[LogLine], intensity: float
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """
        Inject service dropout anomaly (absence of expected logs).

        Raises ValueError if no component logs often enough for a gap to be visible.
        """
        by_component = {
            c: [i for i, line in enumerate(logs) if line.component == c]
            for c in self._components(logs)
        }
        candidates = [c for c, indices in by_component.items() if len(indices) >= 10]
        if not candidates:
            raise ValueError("no component has enough lines for a visible dropout")
        target_component = self.rng.choice(candidates)
        component_indices = by_component[target_component]

        # Choose dropout window, keeping traffic on both sides of the gap
        window_size = max(int(len(component_indices) * intensity * 0.4), 5)
        start_pos = self.rng.randint(1, len(component_indices) - window_size - 1)
        dropped = component_indices[start_pos : start_pos + window_size]

        removed = set(dropped)
        modified_logs = [line for i, line in enumerate(logs) if i not in removed]

        return modified_logs, {
            "anomaly_type": AnomalyType.SERVICE_DROPOUT.value,
            "component": target_component,
            "start_time": logs[dropped[0]].timestamp,
            "end_time": logs[dropped[-1]].timestamp,
            "intensity": intensity,
            "lines_dropped": len(dropped),
        }

    def _generate_error_message(self, component: str, timestamp: str) -> LogLine:
        """Generate a realistic error log message."""
        errors = [
            f"Connection timeout to {component}",
            f"Failed to process request in {component}",
            f"Exception in {component}: OutOfMemoryError",
            f"{component} service unavailable",
            f"Timeout waiting for response from {component}",
            f"Resource exhaustion in {component}",
        ]
        message = self.rng.choice(errors)
        return LogLine(
            timestamp=timestamp,
            severity="ERROR",
            component=component,
            message=message,
            raw_line=f"{timestamp} ERROR {component} {message}",
        )

    def _generate_memory_log(self, component: str, timestamp: str, memory_mb: int) -> LogLine:
        """Generate a memory-related log message."""
        gc_pause = memory_mb * 0.1 + self.rng.gauss(0, 10)
        message = f"GC[ParNew]: {gc_pause:.1f}ms, heap: {memory_mb}->{memory_mb - 100}MB"
        return LogLine(
            timestamp=timestamp,
            severity="WARN",
            component=component,
            message=message,
            raw_line=f"{timestamp} WARN {component} {message}",
        )

    def _inject_cascade_failure(
        self, logs: List[LogLine], intensity: float
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """
        Inject cascade failure anomaly - service A fails, causing B and C to fail in sequence.
        This is the hardest anomaly type requiring multi-hop reasoning.
        """
        components = self._components(logs)
        if len(components) < 3:
            components = ["service_a", "service_b", "service_c"]

        # Select cascade chain; the first component is the root cause
        cascade_chain = self.rng.sample(components, 3)

        # The stages split one window between them, each starting where the last ended
        start_idx, end_idx = self._random_window(len(logs), 0.3, 0.6)
        bounds = [start_idx + (end_idx - start_idx) * k // 3 for k in range(4)]
        inserts: Dict[int, List[LogLine]] = {}
        cascade_stages = []

        for stage, component in enumerate(cascade_chain):
            stage_range = range(bounds[stage], bounds[stage + 1])
            hits = [i for i in stage_range if self.rng.random() < intensity * 0.7]
            hits = hits or [bounds[stage]]
            for i in hits:
                inserts[i] = [
                    self._generate_cascade_error(component, cascade_chain, stage, logs[i].timestamp)
                ]
            cascade_stages.append(
                {
                    "component": component,
                    "start_time": logs[hits[0]].timestamp,
                    "end_time": logs[hits[-1]].timestamp,
                }
            )

        return self._merge(logs, inserts), {
            "anomaly_type": AnomalyType.CASCADE_FAILURE.value,
            "component": cascade_chain[0],  # Primary component
            "cascade_chain": cascade_chain,
            **self._evidence_window(inserts),
            "intensity": intensity,
            "cascade_stages": cascade_stages,
        }

    def _generate_cascade_error(
        self, component: str, cascade_chain: List[str], stage: int, timestamp: str
    ) -> LogLine:
        """Generate cascade failure error message."""
        if stage == 0:
            messages = [
                f"Initial failure in {component}",
                f"{component} connection refused",
                f"Circuit breaker OPEN for {component}",
            ]
        else:
            upstream = cascade_chain[stage - 1]
            messages = [
                f"Cascaded failure from {upstream} to {component}",
                f"{component} timeout waiting for {upstream}",
                f"Dependency failure: {component} affected by {upstream} outage",
                f"{component} entering degraded mode due to {upstream} failure",
            ]

        severity = "ERROR" if stage == 0 else "WARN"
        message = self.rng.choice(messages)

        return LogLine(
            timestamp=timestamp,
            severity=severity,
            component=component,
            message=message,
            raw_line=f"{timestamp} {severity} {component} {message}",
        )

    def _inject_latency_degradation(
        self, logs: List[LogLine], intensity: float
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """
        Inject latency degradation anomaly - gradually increasing response times.
        Requires correlating timing patterns across the log.
        """
        target_component = self.rng.choice(self._components(logs) or ["api_gateway"])

        start_idx, end_idx = self._random_window(len(logs), 0.25, 0.6)
        inserts = {}
        latency_values = []

        for i in range(start_idx, end_idx):
            progress = (i - start_idx) / (end_idx - start_idx)
            base_latency = 50 + progress * 500 * intensity
            latency = base_latency + self.rng.gauss(0, base_latency * 0.1)
            latency_values.append(latency)
            inserts[i] = [
                self._generate_latency_log(target_component, logs[i].timestamp, latency, intensity)
            ]

        return self._merge(logs, inserts), {
            "anomaly_type": AnomalyType.LATENCY_DEGRADATION.value,
            "component": target_component,
            **self._evidence_window(inserts),
            "intensity": intensity,
            "peak_latency": max(latency_values),
            "avg_latency": sum(latency_values) / len(latency_values),
        }

    def _generate_latency_log(
        self, component: str, timestamp: str, latency_ms: float, intensity: float
    ) -> LogLine:
        """Generate latency-related log message."""
        severity = "WARN" if latency_ms < 300 else "ERROR"
        message = f"Request latency: {latency_ms:.1f}ms (threshold: 200ms)"

        return LogLine(
            timestamp=timestamp,
            severity=severity,
            component=component,
            message=message,
            raw_line=f"{timestamp} {severity} {component} [PERF] {message}",
        )

    def _inject_auth_anomaly(
        self, logs: List[LogLine], intensity: float
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """
        Inject authentication anomaly - repeated failed login attempts.
        Requires identifying patterns in auth logs.
        """
        # Prefer a component that sounds like it handles logins, if there is one
        components = self._components(logs) or ["auth_service"]
        auth_component = self.rng.choice(
            [c for c in components if "auth" in c.lower() or "login" in c.lower()] or components
        )

        start_idx, end_idx = self._random_window(len(logs), 0.25, 0.6)

        # Generate suspicious source
        attacker_ip = f"192.168.{self.rng.randint(1, 254)}.{self.rng.randint(1, 254)}"
        target_user = self.rng.choice(["admin", "root", "deploy", "service_account", "user_1"])

        # Failed attempts arrive at irregular intervals
        hits = [i for i in range(start_idx, end_idx) if self.rng.random() < intensity * 0.3]
        if len(hits) < 2:
            hits = [start_idx, end_idx - 1]
        inserts = {
            i: [
                self._generate_auth_failure(
                    auth_component, logs[i].timestamp, attacker_ip, target_user
                )
            ]
            for i in hits
        }

        return self._merge(logs, inserts), {
            "anomaly_type": AnomalyType.AUTH_ANOMALY.value,
            "component": auth_component,
            **self._evidence_window(inserts),
            "intensity": intensity,
            "source_ip": attacker_ip,
            "target_user": target_user,
            "failed_attempts": len(hits),
        }

    def _generate_auth_failure(
        self, component: str, timestamp: str, source_ip: str, target_user: str
    ) -> LogLine:
        """Generate authentication failure log message."""
        messages = [
            f"Authentication failed for {target_user} from {source_ip}",
            f"Invalid credentials for {target_user} from {source_ip}",
            f"Login attempt blocked for {target_user} from {source_ip}",
            f"Brute force detection triggered for {source_ip}",
        ]
        message = self.rng.choice(messages)

        return LogLine(
            timestamp=timestamp,
            severity="WARN",
            component=component,
            message=message,
            raw_line=f"{timestamp} WARN {component} [AUTH] {message}",
        )

    def inject_with_decoys(
        self,
        logs: List[LogLine],
        primary_anomaly: AnomalyType,
        num_decoys: int = 2,
        intensity: float = 0.5,
        seed: Optional[int] = None,
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """
        Inject primary anomaly plus decoy anomalies (hidden state).

        Decoys are designed to look suspicious but are NOT the target anomaly.
        They differ from the primary in either type or component, and have
        lower intensity to make them less prominent.

        This creates a more challenging task where the agent must identify
        the PRIMARY anomaly among multiple suspicious patterns.

        Args:
            logs: Original log lines
            primary_anomaly: Type of the primary (target) anomaly
            num_decoys: Number of decoy anomalies to inject (0-3)
            intensity: Primary anomaly intensity (0.0 to 1.0)
            seed: Optional seed for reproducibility

        Returns:
            Tuple of (modified logs, ground truth with decoy info)
        """
        if seed is not None:
            self.rng = random.Random(seed)

        if num_decoys <= 0:
            # No decoys, just inject primary
            return self.inject(logs, primary_anomaly, intensity, seed)

        components = self._components(logs)
        if len(components) < 2:
            components = [f"service_{chr(97 + i)}" for i in range(4)]

        # Get available anomaly types for decoys (excluding primary type)
        all_types = list(AnomalyType)
        decoy_types = [t for t in all_types if t != primary_anomaly]

        modified_logs, primary_ground_truth = self.inject(logs, primary_anomaly, intensity, seed)

        # Track decoy info for grading
        decoys = []

        # Select a different component for decoys when possible
        primary_component = primary_ground_truth.get("component", "")
        other_components = [c for c in components if c != primary_component]
        if not other_components:
            other_components = components

        # Inject decoys with lower intensity in different time windows
        for i in range(min(num_decoys, len(decoy_types))):
            decoy_type = self.rng.choice(decoy_types)
            decoy_component = self.rng.choice(other_components)

            # Lower intensity for decoys (30-60% of primary)
            decoy_intensity = intensity * (0.3 + self.rng.random() * 0.3)

            # Inject decoy (we use a separate seed to get different windows)
            decoy_seed = seed + i + 100 if seed is not None else None

            modified_logs, decoy_gt = self._inject_decoy(
                modified_logs,
                decoy_type,
                decoy_component,
                decoy_intensity,
                decoy_seed,
                primary_ground_truth,
            )
            decoys.append(decoy_gt)

            # Remove used type from pool to avoid duplicate decoy types
            decoy_types = [t for t in decoy_types if t != decoy_type]

        primary_ground_truth["decoys"] = decoys

        return modified_logs, primary_ground_truth

    def _inject_decoy(
        self,
        logs: List[LogLine],
        decoy_type: AnomalyType,
        target_component: str,
        intensity: float,
        seed: Optional[int],
        primary_gt: Dict[str, Any],
    ) -> Tuple[List[LogLine], Dict[str, Any]]:
        """
        Inject a decoy anomaly avoiding the primary anomaly's time window.

        The intensity should be lower than the primary's.
        """
        if seed is not None:
            self.rng = random.Random(seed)

        # Use the stretch before or after the primary window when there is room
        inside = [
            i
            for i, line in enumerate(logs)
            if primary_gt.get("start_time", "") <= line.timestamp <= primary_gt.get("end_time", "")
        ]
        first, last = (inside[0], inside[-1]) if inside else (len(logs) // 2, len(logs) // 2)
        regions = [r for r in (range(0, first), range(last + 1, len(logs))) if len(r) >= 20]
        region = self.rng.choice(regions or [range(len(logs))])

        count = max(2, int(len(region) * intensity * 0.1))
        ip = f"10.0.{self.rng.randint(1, 254)}.{self.rng.randint(1, 254)}"

        def make_line(timestamp: str) -> LogLine:
            if decoy_type == AnomalyType.ERROR_SPIKE:
                return self._generate_error_message(target_component, timestamp)
            if decoy_type == AnomalyType.LATENCY_DEGRADATION:
                latency_ms = 100 + self.rng.random() * 200  # Moderate, not climbing
                return self._generate_latency_log(
                    target_component, timestamp, latency_ms, intensity
                )
            if decoy_type == AnomalyType.MEMORY_LEAK:
                memory_mb = 500 + self.rng.randint(0, 300)  # Random, not increasing
                return self._generate_memory_log(target_component, timestamp, memory_mb)
            if decoy_type == AnomalyType.AUTH_ANOMALY:
                return self._generate_auth_failure(target_component, timestamp, ip, "user_test")
            message = f"Potential issue detected in {target_component}"
            return LogLine(
                timestamp=timestamp,
                severity="WARN",
                component=target_component,
                message=message,
                raw_line=f"{timestamp} WARN {target_component} {message}",
            )

        picks = sorted(self.rng.sample(region, min(count, len(region))))
        inserts = {i: [make_line(logs[i].timestamp)] for i in picks}
        return self._merge(logs, inserts), {
            "anomaly_type": decoy_type.value,
            "component": target_component,
            "intensity": intensity,
            **self._evidence_window(inserts),
        }


def generate_synthetic_log(
    num_lines: int = 1000,
    num_components: int = 5,
    seed: Optional[int] = None,
) -> Tuple[List[LogLine], Dict[str, Any]]:
    """Generate synthetic log data with ground truth."""
    rng = random.Random(seed)

    components = [f"service_{chr(97 + i)}" for i in range(num_components)]
    severities = ["DEBUG", "INFO", "INFO", "INFO", "WARN"]

    # Derived from the seed, not the clock, so a seed always gives the same bytes.
    clock = random.Random(f"clock:{seed}") if seed is not None else random.Random()
    base_time = datetime(2024, 1, 1) + timedelta(minutes=clock.randrange(366 * 24 * 60))

    logs = []
    for i in range(num_lines):
        timestamp = base_time + timedelta(seconds=i * 3.6)  # ~1000 lines per hour
        severity = rng.choice(severities)
        component = rng.choice(components)

        messages = [
            f"Processing request {i}",
            f"Connection established to {rng.choice(components)}",
            f"Checkpoint reached at block {i % 100}",
            "Heartbeat sent to coordinator",
            f"Data chunk {i} transferred successfully",
        ]
        message = rng.choice(messages)

        logs.append(
            LogLine(
                timestamp=timestamp.isoformat(),
                severity=severity,
                component=component,
                message=message,
                raw_line=f"{timestamp.isoformat()} {severity} {component} {message}",
            )
        )

    return logs, {"num_lines": num_lines, "components": components}
