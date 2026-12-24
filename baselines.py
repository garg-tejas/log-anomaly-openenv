"""
Scripted baselines: what can be scored without a language model?

An environment is only worth training on if effort pays. These policies bracket a
model's score from below:

- ``blind``        submits the best prior-only answer and never reads the log
- ``window_prior`` reads the first and last line, then guesses the middle of the log
- ``reference``    knows the log templates and follows a fixed grep/awk playbook, which
                   proves every task can be solved from the log alone

All of them act through the public action interface and see only what an agent sees.
No API key, GPU or network is needed.

Usage:
    python baselines.py                          # 100 seeds per difficulty
    python baselines.py --seeds 20 --json out.json
"""

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timedelta
from statistics import mean, stdev
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from config import parse_timestamp
from models import LogAction, LogObservation
from server.log_anomaly_environment import LogAnomalyEnvironment

STAMP = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?"
# The most likely type at each level; the task description gives this much away.
PRIOR_TYPE = {"easy": "error_spike", "medium": "memory_leak", "hard": "cascade_failure"}


class Shell:
    """Thin wrapper that runs commands and submits through env.step()."""

    def __init__(self, env: LogAnomalyEnvironment, difficulty: str):
        self.env = env
        self.difficulty = difficulty

    def run(self, command: str) -> List[str]:
        """Run a command, returning its output lines."""
        observation = self.env.step(LogAction(action_type="bash", command=command))
        if observation.exit_code > 1:
            raise RuntimeError(f"baseline command failed: {command}: {observation.stderr}")
        return observation.command_output.splitlines()

    def submit(self, kind: str, component: str, start: str, end: str) -> LogObservation:
        """Submit the final answer."""
        return self.env.step(
            LogAction(
                action_type="submit",
                anomaly_type=kind,
                component=component,
                start_time=start,
                end_time=end,
            )
        )


def blind(shell: Shell) -> LogObservation:
    """No investigation at all."""
    return shell.submit(PRIOR_TYPE[shell.difficulty], "service", "", "")


def window_prior(shell: Shell) -> LogObservation:
    """Bracket the log, then guess the middle half of it."""
    first = parse_timestamp(shell.run("head -1 log.txt")[0].split()[0])
    last = parse_timestamp(shell.run("tail -1 log.txt")[0].split()[0])
    assert first and last
    span = last - first
    return shell.submit(
        PRIOR_TYPE[shell.difficulty],
        "service_a",
        (first + span * 0.25).isoformat(),
        (first + span * 0.75).isoformat(),
    )


# Log text that identifies each anomaly type, most specific first
SIGNATURES = [
    ("cascade_failure", "Initial failure|connection refused|Circuit breaker|Cascaded failure|"
     "timeout waiting for|Dependency failure|degraded mode"),
    ("auth_anomaly", "[[]AUTH[]]"),
    ("memory_leak", "GC[[]ParNew"),
    ("latency_degradation", "[[]PERF[]]"),
    ("error_spike", "Connection timeout|Failed to process|Exception in|service unavailable|"
     "Timeout waiting|Resource exhaustion"),
]  # fmt: skip


def _largest_gap(lines: List[str]) -> Tuple[timedelta, str, str, str]:
    """Longest silence of any one component, from ``time component`` lines."""
    last_seen: Dict[str, str] = {}
    best = (timedelta(0), "", "", "")
    for line in lines:
        stamp, component = line.split()[:2]
        if component in last_seen:
            start = last_seen[component]
            gap = datetime.fromisoformat(stamp) - datetime.fromisoformat(start)
            best = max(best, (gap, component, start, stamp))
        last_seen[component] = stamp
    return best


def reference(shell: Shell) -> LogObservation:
    """A fixed playbook: count each signature, take the dominant one, find its extent."""
    counts: Dict[str, int] = {}
    for kind, pattern in SIGNATURES:
        counts[kind] = int(shell.run(f"grep -cE '{pattern}' log.txt")[0])
    kind = max(counts, key=lambda k: counts[k])

    # A planted decoy leaves a handful of lines. If nothing stands out, look for silence.
    if counts[kind] < 20:
        # Seconds are precise enough, and the full columns would exceed the output limit
        timeline = shell.run("awk '{print substr($1, 1, 19), $3}' log.txt | sed 's/service_//'")
        gap, component, start, end = _largest_gap(timeline)
        if gap > timedelta(minutes=2):
            return shell.submit("service_dropout", f"service_{component}", start, end)

    pattern = dict(SIGNATURES)[kind]
    hits = shell.run(f"grep -E '{pattern}' log.txt | awk '{{print $1, $3, $2}}'")
    rows = [line.split() for line in hits if re.match(STAMP, line)]
    if kind == "cascade_failure":
        # The root cause is the first component to fail, and the one logging ERROR
        component = Counter(r[1] for r in rows if r[2] == "ERROR").most_common(1)[0][0]
    else:
        component = Counter(r[1] for r in rows).most_common(1)[0][0]
        rows = [r for r in rows if r[1] == component]
    return shell.submit(kind, component, rows[0][0], rows[-1][0])


POLICIES: Dict[str, Callable[[Shell], LogObservation]] = {
    "blind": blind,
    "window_prior": window_prior,
    "reference": reference,
}


def run_baseline(policy: str, difficulties: Iterable[str], seeds: Iterable[int]) -> Dict[str, Any]:
    """Run one policy over a grid of seeds. Raises KeyError for an unknown policy."""
    act = POLICIES[policy]
    seeds = list(seeds)
    report: Dict[str, Any] = {"policy": policy, "seeds": len(seeds), "difficulties": {}}
    for difficulty in difficulties:
        env = LogAnomalyEnvironment()
        rewards, steps = [], []
        try:
            for seed in seeds:
                env.reset(difficulty=difficulty, seed=seed)
                rewards.append(act(Shell(env, difficulty)).reward or 0.0)
                steps.append(env.state.step_count)
        finally:
            env.close()
        report["difficulties"][difficulty] = {
            "mean": round(mean(rewards), 3),
            "std": round(stdev(rewards), 3) if len(rewards) > 1 else 0.0,
            "mean_steps": round(mean(steps), 1),
        }
    report["overall"] = round(mean(d["mean"] for d in report["difficulties"].values()), 3)
    return report


def main(argv: Optional[List[str]] = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Score the scripted baselines")
    parser.add_argument("--seeds", type=int, default=100, help="Seeds per difficulty")
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--json", help="Also write the full report to this file")
    args = parser.parse_args(argv)

    levels = ["easy", "medium", "hard"]
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    reports = [run_baseline(policy, levels, seeds) for policy in POLICIES]

    print(f"{'policy':14}" + "".join(f"{level:>8}" for level in levels) + f"{'overall':>9}")
    for r in reports:
        scores = "".join(f"{r['difficulties'][level]['mean']:8.2f}" for level in levels)
        print(f"{r['policy']:14}{scores}{r['overall']:9.2f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"first_seed": args.first_seed, "reports": reports}, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
