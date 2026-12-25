---
title: Log Anomaly Investigation Environment
emoji: "🔍"
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
tags:
  - openenv
  - log-analysis
  - anomaly-detection
  - real-world-evaluation
---

# Log Anomaly Investigation Environment

[![CI](https://github.com/garg-tejas/log-anomaly-openenv/actions/workflows/ci.yml/badge.svg)](https://github.com/garg-tejas/log-anomaly-openenv/actions/workflows/ci.yml)

A real-world OpenEnv environment for evaluating AI agents on log anomaly investigation with bash command exploration.

An agent gets a shell, a log file and 20 steps. It has to work out **what** broke, **which** service caused it and **when**, and it is graded on all three.

- **A sandbox built for hostile input.** Model-written commands never reach a shell. They are parsed, checked against an option-level allowlist, then run in a process confined by the Linux kernel (Landlock), without root or containers. 72 escape attempts are in the test suite.
- **Guessing does not pay.** A blind answer averages 0.14, a guess bracketed by the first and last log line 0.41, and solving the task from the log 1.00. All three are [measured](#scripted-baselines) over 300 episodes.
- **Reproducible to the byte.** A seed gives the same log and the same answer on every machine.
- **Ready for RL.** Concurrent WebSocket sessions, dense shaping rewards and a TRL/GRPO client with curriculum learning.

## Why This Matters

Site Reliability Engineers (SREs) spend a significant chunk of their time investigating production incidents by digging through logs. The process is tedious but follows a systematic pattern: grep for errors, identify affected components, find when things started going wrong, and correlate across services.

This is exactly the kind of task where AI agents could help, but training and evaluating them requires a realistic environment. Most existing benchmarks either use toy problems or require expensive infrastructure. This environment fills that gap by providing:

- Realistic log investigation tasks that mirror actual SRE workflows
- A safe sandbox where agents can run bash commands without risk
- Multi-dimensional grading that measures what actually matters in incident response
- Difficulty progression that genuinely challenges even frontier models (our hard tasks score 0.16 with Qwen3.5-9B)

The goal is simple: if an agent can reliably investigate log anomalies here, it's a meaningful step toward agents that can actually help with on-call work.

## Overview

This environment simulates a realistic log investigation scenario where an agent must identify anomalies in system logs using only read-only bash commands. It provides a sandboxed environment for multi-turn agent evaluation and baseline end-to-end validation.

### Key Features

- **Realistic Task**: Simulates actual DevOps/SRE log investigation workflows
- **Sandboxed Execution**: Safe bash command execution with security controls
- **Multiple Difficulty Levels**: Easy, Medium, and Hard tasks
- **Multi-axis Grading**: Component identification, type classification, window precision, efficiency
- **Baseline Inference**: ReAct + Qwen baseline included

## Sandbox Security

The agent is untrusted code with a shell, so every command passes through independent layers:

| Layer | What it does |
| ----- | ------------ |
| **Parse** | A small tokenizer handles quotes, pipes, `;`, `&&`, `\|\|` and globs. Substitution, variables, background jobs and file redirects are rejected. No shell is ever invoked. |
| **Validate** | Each program has its own allowlist of options (`sort` yes, `sort -o` no; `find` yes, `find -exec` no). Every file operand must resolve inside the episode directory. |
| **Rewrite** | `sed` always runs with `--sandbox`, and so does `awk` when gawk is installed. `xargs` is emulated so the commands it builds are validated too. |
| **Confine** | A fresh process drops the server's environment, sets CPU, memory and output limits, then restricts itself with [Landlock](https://docs.kernel.org/userspace-api/landlock.html): read only the episode directory and system libraries, execute only the allowlisted binaries, write nothing. On newer kernels it also blocks TCP. |

The suite in [`tests/test_sandbox.py`](tests/test_sandbox.py) runs every escape twice, with Landlock on and off, and separately hands forbidden commands straight to the kernel layer. Neither layer can hide a hole in the other.

On kernels without Landlock (before 5.13, or where it is disabled) the validator still applies and the server logs a warning. Set `LOG_ANOMALY_REQUIRE_LANDLOCK=1` to refuse to run commands instead.

**Known limits:** Landlock does not hide file metadata, and there is no separate PID or user namespace. For a public deployment, keep the container as the outer boundary.

## Architecture

![Architecture](docs/architecture.png)

The environment consists of:
- **Agent Side**: ReAct agent with LLM API integration
- **WebSocket Client**: Async client for communication with the environment server
- **HuggingFace Space**: FastAPI server with WebSocket endpoint and Gradio Web UI
- **Environment Core**: Investigation episodes with sandboxed log directories and command history
- **Support Components**: Investigation grader, log parser, task generator, and LogHub sampler

## Round 1 Scope

For OpenEnv Round 1, this repository focuses on:

- A working OpenEnv-compliant environment (`reset`, `step`, `state`)
- At least three graded tasks (easy/medium/hard)
- A reproducible baseline `inference.py` to demonstrate agent interaction

RL training is optional and not required for Round 1 submission.

## Installation

### Prerequisites

- Python 3.10 or higher
- [uv](https://docs.astral.sh/uv/)
- Linux with GNU coreutils, grep, sed, findutils and awk (gawk recommended). On macOS or Windows, use Docker.

### From Source

```bash
# Clone the repository
git clone https://github.com/garg-tejas/log-anomaly-openenv.git
cd log-anomaly-openenv

# Install dependencies
uv sync --extra all
source .venv/bin/activate
```

## Quick Start

### Using the Python API

```python
import asyncio
from client import LogAnomalyEnvClient
from models import LogAction

async def main() -> None:
    async with LogAnomalyEnvClient(base_url="http://localhost:8000") as env:
        # Reset and start episode
        result = await env.reset(difficulty="easy")
        print(f"Steps remaining: {result.observation.steps_remaining}")

        # Execute bash command
        result = await env.step(LogAction(action_type="bash", command="grep ERROR log.txt | head -20"))
        print(result.observation.command_output[:500])

        # Submit answer
        result = await env.step(
            LogAction(
                action_type="submit",
                anomaly_type="error_spike",
                component="service_a",
                start_time="2024-01-15T10:00:00",
                end_time="2024-01-15T10:15:00",
            )
        )
        print(f"Final reward: {result.reward}")

asyncio.run(main())
```

### Running the Server

```bash
# Start the server
uvicorn server.app:app --host 0.0.0.0 --port 8000

# Or with Docker
docker build -t log-anomaly-env:latest .
docker run -p 8000:8000 log-anomaly-env:latest
```

Web UI is enabled by default. Start the server and open the root URL:

```bash
uv run python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000 (redirects to /web)
```

The web app includes the default Playground and a custom Visualization tab for investigation-specific controls.

### Using HTTP Endpoints

`/reset` returns an `episode_id`, or 422 if an option such as `difficulty` has an unknown value. Pass it to `/step?episode_id=...` when running several episodes at once; without it, the most recently used HTTP episode is used.

```bash
# Start episode
curl -X POST http://localhost:8000/reset \
  -H "Content-Type: application/json" \
  -d '{"difficulty": "easy"}'

# Execute step
curl -X POST http://localhost:8000/step \
  -H "Content-Type: application/json" \
  -d '{
    "action_type": "bash",
    "command": "grep ERROR log.txt | head -20"
  }'

# Submit answer
curl -X POST http://localhost:8000/step \
  -H "Content-Type: application/json" \
  -d '{
    "action_type": "submit",
    "anomaly_type": "error_spike",
    "component": "service_a",
    "start_time": "2024-01-15T10:00:00",
    "end_time": "2024-01-15T10:15:00"
  }'

# Score breakdown (use the episode_id returned by /reset)
curl http://localhost:8000/grade/$EPISODE_ID
```

## Environment Details

### Request Flow

![Request Flow](docs/request-flow.png)

### Task Description

The agent must investigate a log file to identify anomalies. An anomaly is characterized by:

1. **Type**: What kind of anomaly (error spike, memory leak, service dropout, latency degradation, cascade failure, authentication attack)
2. **Component**: Which system component is affected
3. **Time Window**: When the anomaly occurred

### Action Space

| Action Type | Description                                     |
| ----------- | ----------------------------------------------- |
| `bash`      | Execute a read-only bash command in the sandbox |
| `submit`    | Submit the final answer                         |

Each episode generates normal traffic from four services and injects one anomaly at a random position, with a random length. Medium and hard add one and two **decoys**: weaker, unrelated symptoms on other services. A cascade failure spreads through three services, and the answer is the one that failed first.

The logs can also be [LogHub](https://github.com/logpai/loghub) data from HDFS, BGL, OpenStack or Apache (`data_source="loghub"`). Injected lines are written in the source's own format, and BGL's built-in alert labels are blanked. `python scripts/fetch_loghub.py` downloads the public samples; see [data/README.md](data/README.md).

### Allowed Bash Commands

- `grep`, `egrep`, `fgrep` - Pattern matching
- `awk`, `sed` - Text processing
- `sort`, `uniq`, `wc` - Counting/aggregation
- `head`, `tail`, `cut` - Line selection
- `cat`, `less`, `more` - File display
- `find`, `xargs` - File search
- `date`, `echo`, `ls`, `pwd` - Utilities
- `tr`, `tee`, `diff`, `comm`, `stat`, `file`, `printf` - Also available

Pipes, `;`, `&&`, `||`, globs, `< log.txt`, `2>&1` and `2>/dev/null` work as in bash.

### Observation Space

| Field              | Description                               |
| ------------------ | ----------------------------------------- |
| `command_output`   | Output from the last bash command         |
| `steps_remaining`  | Number of steps left (max 20)             |
| `answer_submitted` | Whether the answer has been submitted     |
| `task_difficulty`  | Current difficulty level                  |
| `done`             | Whether the episode has ended             |
| `reward`           | Reward from the last action               |

### Grading

Episodes are graded on four components:

| Component                | Weight | Description                               |
| ------------------------ | ------ | ----------------------------------------- |
| Component Identification | 0.25   | Correctly identify the affected component |
| Type Classification      | 0.25   | Correctly identify anomaly type           |
| Window Precision         | 0.35   | IoU of predicted vs actual time window    |
| Investigation Efficiency | 0.15   | Fewer steps = higher score                |

On top of the weighted sum:

- Efficiency counts in proportion to how correct the rest is, so a fast wrong answer earns nothing for speed.
- A wrong type or a wrong component costs 0.1 each, and naming a decoy costs another 0.1.
- An answer with the right type and component and a window score of at least 0.8 earns up to 0.2 extra for speed.
- A component name earns partial credit only if it points to a single service. `service` or `service_a service_b` scores zero.

**Two modes.** In `eval` mode (default), step rewards depend only on the command itself: novelty, repeats and errors. They never depend on the answer, because a reward that moves when the right service appears in the output tells the agent the answer. In `training` mode, step rewards also pay for evidence found in real log lines, and the answer is revealed after submission.

Step rewards are shaped during `/step` and may include small negative penalties.
The end-of-episode grader score used for evaluation is deterministic and normalized to `[0.0, 1.0]`.

### Difficulty Levels

| Level  | Intensity      | Anomaly Types    | Log Size    |
| ------ | -------------- | ---------------- | ----------- |
| Easy   | High (0.8)     | Error Spike only | ~500 lines  |
| Medium | Moderate (0.5) | All types        | ~1000 lines |
| Hard   | Low (0.6)      | Cascade Failure  | ~2000 lines |

## Baseline Scores

Baseline results using `Qwen/Qwen3.5-9B:together` with ReAct prompting (6 episodes, 2 per difficulty):

| Difficulty  | Mean Final Score |
| ----------- | ---------------- |
| **Easy**    | 0.93             |
| **Medium**  | 0.51             |
| **Hard**    | 0.16             |
| **Overall** | **0.53**         |

_Scores above use episode-end grader score (normalized to `[0,1]`), not average step reward._

_Recorded on environment v1.0 (commit `9c33423`), where the agent script could fall back to heuristics when the model's reply was unusable. v1.1 randomizes anomaly windows, tightens the grader and turns that fallback off by default, so rerun the model before comparing it with the table below._

### Scripted Baselines

What can be scored without a language model? 100 seeds per difficulty, environment v1.1:

| Policy | Easy | Medium | Hard | Overall |
| ------ | ---- | ------ | ---- | ------- |
| `blind`: best guess, never opens the log | 0.19 | 0.03 | 0.19 | **0.14** |
| `window_prior`: reads the first and last line, guesses the middle | 0.48 | 0.20 | 0.56 | **0.41** |
| `reference`: fixed grep/awk playbook | 1.00 | 0.99 | 1.00 | **1.00** |

`reference` is written with knowledge of the log templates. It shows that every task type can be solved from the log alone and that the answer key is right; it is a ceiling, not a competitor. A model is doing real work when it lands clearly above `window_prior`.

```bash
python baselines.py --json results/scripted_baselines.json   # no API key or GPU needed
```

Full results with standard deviations: [`results/scripted_baselines.json`](results/scripted_baselines.json).

### What the Scores Tell Us

Easy tasks are solvable with basic log exploration. The model consistently finds obvious error spikes and scores above 0.9.

Medium tasks require more careful investigation. The model gets partial credit, typically identifying the right component but missing the exact time window or anomaly type.

Hard tasks involve cascade failures where one service failure triggers others. These require multi-hop reasoning across service dependencies and temporal correlation. The 0.16 score shows this genuinely challenges the model. It often identifies symptoms but fails to trace back to the root cause or gets confused by the decoy anomalies we inject.

This difficulty curve is intentional. We want easy tasks to validate basic agent capabilities, while hard tasks remain unsolved enough to drive meaningful research.

## Baseline Inference

Run the ReAct + Qwen baseline agent. The script connects to the HuggingFace Space via WebSocket and outputs structured logs for hackathon evaluation.

### Quick Start

```bash
# Just run it - all defaults work out of the box
export HF_TOKEN="your-huggingface-token"
python inference.py

# Customize difficulty and episodes
python inference.py --difficulty easy --episodes 1
python inference.py --difficulty medium --episodes 3
python inference.py --difficulty all --episodes 2  # default: 2 per difficulty

# Save every episode with its settings, for a result others can check
python inference.py --episodes 20 --json results/my_model.json --summary-to-stderr
```

A failed LLM call or a lost environment ends the episode and is reported separately from the scores. By default nothing answers on the model's behalf; `--assist` turns the scripted fallbacks back on.

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `HF_TOKEN` | HuggingFace token for LLM API | Required |
| `MODEL_NAME` | Model to use | `Qwen/Qwen3.5-4B` |
| `API_BASE_URL` | LLM endpoint | HuggingFace Router |

### Output Format

The script outputs structured logs compatible with hackathon evaluation:

```
[START] task=easy_1 env=log-anomaly model=Qwen/Qwen3-4B
[STEP] step=1 action=bash(grep ERROR log.txt) reward=0.00 done=false error=null
[STEP] step=2 action=submit(error_spike,service_a) reward=0.75 done=true error=null
[END] success=true steps=2 score=0.750 rewards=0.00,0.75
```

### Using a Local Environment

```bash
# Start local server
uvicorn server.app:app --host 0.0.0.0 --port 8000

# Point inference to local server
python inference.py --url http://localhost:8000 --difficulty easy
```

### Using Local LLMs (Ollama/vLLM)

```bash
# With Ollama
ollama pull qwen2.5:7b
export API_BASE_URL="http://localhost:11434/v1"
export MODEL_NAME="qwen2.5:7b"
python inference.py

# With vLLM
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-7B-Instruct --port 8080
export API_BASE_URL="http://localhost:8080/v1"
export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
python inference.py
```

## Optional: Training with TRL/GRPO

This environment supports reinforcement learning training with TRL's GRPOTrainer.
Train your own log investigation agent using Group Relative Policy Optimization.

### Training Installation

```bash
# Install training dependencies
uv sync --extra training

# Or with vLLM for faster inference
uv sync --extra training-vllm
```

### Quick Start Training

```bash
# Basic training with curriculum learning (recommended)
python train_grpo.py --model Qwen/Qwen3-4B --curriculum

# Quick test with small model
python train_grpo.py --model Qwen/Qwen3-0.6B --num-samples 20 --no-vllm

# Train on specific difficulty
python train_grpo.py --model Qwen/Qwen3-4B --difficulty easy --num-samples 100
```

### Curriculum Learning

The environment supports progressive difficulty training:

| Phase       | Episodes | Success Rate | Difficulty |
| ----------- | -------- | ------------ | ---------- |
| Warmup      | 0-20     | -            | Easy       |
| Learning    | 20+      | < 40%        | Easy       |
| Progression | 20+      | 40-70%       | Medium     |
| Advanced    | 20+      | > 70%        | Hard       |

Enable with `--curriculum` flag or use `CurriculumLogAnomalyEnv` directly.

Each dataset row carries a `seed`, so all generations for one prompt investigate the same log and GRPO compares answers to the same question. The curriculum is shared by every environment in the process and picks one difficulty per batch, so this also holds with `--curriculum`.

### vLLM Integration

For faster training, use vLLM in colocate or server mode:

```bash
# Colocate mode (single GPU, recommended for getting started)
python train_grpo.py --model Qwen/Qwen3-4B --vllm-mode colocate

# Server mode (multi-GPU setup)
# Terminal 1: Start vLLM server
CUDA_VISIBLE_DEVICES=0 trl vllm-serve --model Qwen/Qwen3-4B --port 8000
# Terminal 2: Run training
CUDA_VISIBLE_DEVICES=1 python train_grpo.py --vllm-mode server --vllm-server-url http://localhost:8000
```

### Custom Training Scripts

Use the environment factory directly in your training code:

```python
from training_client import LogAnomalyTrainingEnv, CurriculumLogAnomalyEnv
from training_prompts import create_curriculum_dataset_dict, create_training_dataset_dict
from trl import GRPOTrainer, GRPOConfig
from datasets import Dataset

# Create dataset: difficulty is "auto", so the curriculum decides
data = create_curriculum_dataset_dict(300)
# Fixed difficulties, for LogAnomalyTrainingEnv:
# data = create_training_dataset_dict(num_easy=100, num_medium=100, num_hard=100)
dataset = Dataset.from_dict(data)

# Define reward function
def reward_func(environments, **kwargs):
    return [env.reward for env in environments]

# Create trainer
trainer = GRPOTrainer(
    model="Qwen/Qwen3-4B",
    train_dataset=dataset,
    reward_funcs=reward_func,
    environment_factory=CurriculumLogAnomalyEnv,  # or LogAnomalyTrainingEnv
    args=GRPOConfig(
        output_dir="./outputs",
        num_generations=4,
        max_completion_length=4096,
    ),
)

trainer.train()
```

### Training Environment API

The training environment exposes two tool methods for TRL:

| Method                                                 | Description                       |
| ------------------------------------------------------ | --------------------------------- |
| `bash(command)`                                        | Execute bash command on log.txt   |
| `submit(anomaly_type, component, start_time, end_time)` | Submit final answer               |

After each episode, read `env.reward` (0.0-1.0) for the grading result.

## API Reference

### Endpoints

| Endpoint              | Method | Description            |
| --------------------- | ------ | ---------------------- |
| `/health`             | GET    | Health check           |
| `/reset`              | POST   | Start new episode      |
| `/step`               | POST   | Execute action         |
| `/state`              | GET    | Get current state      |
| `/ws`                 | WS     | Isolated session, used by the Python client |
| `/tasks`              | GET    | List available tasks   |
| `/grade/{episode_id}` | GET    | Get episode grading    |
| `/baseline`           | POST   | Run baseline inference |

### Models

#### LogAction

```python
{
    "action_type": "bash" | "submit",
    "command": "string",  # for bash
    "anomaly_type": "error_spike" | "memory_leak" | "service_dropout" | "latency_degradation" | "cascade_failure" | "auth_anomaly",
    "component": "string",  # for submit
    "start_time": "ISO timestamp",  # for submit
    "end_time": "ISO timestamp",  # for submit
    "confidence": 1.0
}
```

#### LogObservation

```python
{
    "command_output": "string",
    "stderr": "string",
    "exit_code": 0,
    "steps_remaining": 20,
    "total_steps": 20,
    "answer_submitted": false,
    "task_difficulty": "easy" | "medium" | "hard",
    "done": false,
    "reward": 0.0,
    "metadata": {}
}
```

## Development

### Running Tests

```bash
# Install dev dependencies
uv sync --extra dev
source .venv/bin/activate

# Run tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=. --cov-report=html
```

### Project Structure

```
log-anomaly-openenv/
├── server/
│   ├── sandbox.py                  # Parser, validator and Landlock runner
│   ├── log_anomaly_environment.py  # Episodes, shaping rewards, reset/step/state
│   ├── http_sessions.py            # curl-friendly HTTP episodes, /tasks, /grade, /baseline
│   ├── registry.py                 # Finished results for /grade
│   ├── custom_web_ui.py            # Investigation tab in the web UI
│   └── app.py                      # FastAPI server
├── log_utils.py          # Synthetic logs, anomaly and decoy injection
├── loghub_parser.py      # HDFS, BGL, OpenStack and Apache formats
├── grader.py             # Grading system
├── baselines.py          # Scripted policies, no LLM needed
├── inference.py          # Baseline inference script
├── client.py             # WebSocket client
├── models.py             # Data models
├── config.py             # Every tunable in one place
├── training_client.py    # TRL environment and curriculum
├── train_grpo.py         # GRPO training script
├── scripts/fetch_loghub.py
├── tests/                # Sandbox, integrity, server, LogHub and agent tests
├── results/              # Committed benchmark output
├── openenv.yaml          # OpenEnv config
└── Dockerfile
```

## Deployment

### HuggingFace Spaces

```bash
# Install the project, which includes the OpenEnv and Hugging Face CLIs
uv sync

# Login to HuggingFace
uv run hf auth login

# Push to Spaces
uv run openenv push --repo-id your-username/log-anomaly-env
```

### Docker

```bash
# Build image
docker build -t log-anomaly-env:latest .

# Run container
docker run -p 8000:8000 log-anomaly-env:latest

# With GPU support (for baseline)
docker run --gpus all -p 8000:8000 log-anomaly-env:latest
```

## Acknowledgments

- Built on [OpenEnv](https://github.com/meta-pytorch/OpenEnv) framework
- Inspired by real-world DevOps/SRE workflows
- Part of OpenEnv AI Hackathon
