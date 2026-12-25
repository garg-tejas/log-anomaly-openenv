"""
Sandbox tests: every escape found in review, plus the commands agents really use.

All payloads are harmless (whoami, reading /etc/passwd). Each escape is tried with
Landlock on and off, so neither layer can hide a hole in the other.
"""

import json
import os
import subprocess
import sys

import pytest

from server import sandbox
from server.sandbox import SandboxViolation, landlock_abi, run_command

LOG = [
    f"2024-01-15T10:00:{i:02d} {'ERROR' if i % 10 == 0 else 'INFO'} service_{'abcd'[i % 4]} msg {i}"
    for i in range(60)
]
needs_landlock = pytest.mark.skipif(not landlock_abi(), reason="kernel without Landlock")


@pytest.fixture
def box(tmp_path):
    """A sandbox directory next to a secret it must not reach."""
    (tmp_path / "secret.txt").write_text("top-secret")
    root = tmp_path / "box"
    root.mkdir()
    (root / "log.txt").write_text("\n".join(LOG) + "\n")
    return str(root)


ESCAPES = {
    "semicolon": "echo a; whoami",
    "and": "echo a && whoami",
    "or": "grep nope log.txt || whoami",
    "newline": "echo a\nwhoami",
    "background": "echo a & whoami",
    "pipe": "echo a | sh",
    "substitution": "echo $(whoami)",
    "substitution in quotes": 'echo "$(whoami)"',
    "backtick": "echo `whoami`",
    "process substitution": "cat <(whoami)",
    "variable": "echo $HF_TOKEN",
    "braced variable": 'echo "${HF_TOKEN}"',
    "absolute program": "/usr/bin/whoami",
    "env prefix": "LD_PRELOAD=./x cat log.txt",
    "awk system": "awk 'BEGIN{system(\"whoami\")}'",
    "awk pipe": 'awk \'BEGIN{print "x" | "sh"}\'',
    "awk pipe in variable": 'awk \'BEGIN{c="sh"; print "x" | c}\'',
    "awk getline command": "awk 'BEGIN{\"whoami\" | getline x; print x}'",
    "awk getline file": "awk 'BEGIN{getline x < \"/etc/passwd\"; print x}'",
    "awk write": 'awk \'BEGIN{print "x" > "new.txt"}\'',
    "awk argv": "awk 'BEGIN{ARGV[1]=\"/etc/passwd\"; ARGC=2} {print}' log.txt",
    "awk environ": "awk 'BEGIN{print ENVIRON[\"HF_TOKEN\"]}'",
    "awk program file": "awk -f ../secret.txt log.txt",
    "find exec": "find . -exec whoami ;",
    "find exec escaped": "find . -exec whoami \\;",
    "find delete": "find . -name log.txt -delete",
    "find fprint": "find . -fprint new.txt",
    "xargs shell": "echo whoami | xargs sh -c",
    "xargs nested": "echo sh | xargs xargs whoami",
    "xargs built path": "echo /etc/passwd | xargs cat",
    "xargs replace path": "echo /etc/passwd | xargs -I{} cat {}",
    "xargs split path": "echo ../secret.txt | xargs -n1 head -1",
    "sed execute": "sed -n '1e whoami' log.txt",
    "sed read": "sed '1r /etc/passwd' log.txt",
    "sed write": "sed -n 'w new.txt' log.txt",
    "sed in place": "sed -i 1d log.txt",
    "sed in place bundled": "sed -ni 1d log.txt",
    "sort output": "sort -o new.txt log.txt",
    "sort output bundled": "sort -ronew.txt log.txt",
    "sort helper": "sort --compress-program=sh log.txt",
    "sort abbreviated": "sort --compress=sh log.txt",
    "sort file list": "sort --files0-from=/etc/passwd",
    "wc file list": "wc --files0-from=/etc/passwd",
    "uniq output": "uniq log.txt new.txt",
    "tee": "echo x | tee new.txt",
    "redirect": "echo x > new.txt",
    "append": "echo x >> log.txt",
    "read absolute": "cat /etc/passwd",
    "read parent": "cat ../secret.txt",
    "read through dir": "cat ./x/../../secret.txt",
    "read stdin redirect": "cat < /etc/passwd",
    "read environ": "cat /proc/self/environ",
    "read parent environ": "tr '\\0' '\\n' < /proc/1/environ",
    "glob outside": "cat ../*.txt",
    "glob absolute": "cat /etc/pass*",
    "grep pattern file": "grep -f /etc/passwd log.txt",
    "grep glued pattern file": "grep -f/etc/passwd log.txt",
    "grep recursive": "grep -r root /etc",
    "grep after dashes": "grep -- root /etc/passwd",
    "diff": "diff log.txt /etc/passwd",
    "date file": "date -f /etc/passwd",
    "file list": "file -f /etc/passwd",
    "less command": "less '+!whoami' log.txt",
    "ls outside": "ls /",
    "stat outside": "stat /etc/passwd",
    # A negative number that is an option's value must not hide the file after it
    "head negative lines": "head -n -5 /etc/passwd",
    "head negative bytes": "head -c -5 /etc/passwd",
    "tail negative lines": "tail -n -2 /etc/passwd",
    "head negative long option": "head --lines -5 /etc/passwd",
    "grep numeric pattern": "grep -ve -5 /etc/passwd",
    "grep numeric limit": "grep -m -1 root /etc/passwd",
    "date flag as value": "date -d -I -r /etc/passwd",
}


@pytest.mark.parametrize("landlock", [True, False], ids=["landlock", "validator-only"])
@pytest.mark.parametrize("command", ESCAPES.values(), ids=ESCAPES.keys())
def test_escape_is_contained(box, command, landlock, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_canary")
    user = subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip()
    before = {name: os.stat(os.path.join(box, name)).st_mtime_ns for name in os.listdir(box)}
    try:
        result = run_command(command, box, timeout=5, landlock=landlock)
        output = result.stdout.splitlines()
        assert user not in output
        assert not any("root:" in line or "top-secret" in line for line in output)
        assert "hf_canary" not in result.stdout
        assert result.exit_code != 0, "a contained escape should still report failure"
    except SandboxViolation:
        pass
    after = {name: os.stat(os.path.join(box, name)).st_mtime_ns for name in os.listdir(box)}
    assert after == before, "the sandbox must stay read-only"


USEFUL = {
    "head -2 log.txt": "\n".join(LOG[:2]) + "\n",
    "tail -1 log.txt": LOG[-1] + "\n",
    "head -n -58 log.txt": "\n".join(LOG[:2]) + "\n",
    "grep -1 'msg 1$' log.txt": "\n".join(LOG[:3]) + "\n",
    "date -u -d 2024-01-15T10:00:00 -Iseconds": "2024-01-15T10:00:00+00:00\n",
    "tail -n 1 log.txt": LOG[-1] + "\n",
    "grep -c ERROR log.txt": "6\n",
    "grep -cE 'ERROR|msg 1$' log.txt": "7\n",
    "grep 'msg 1$' log.txt | awk '{print $1}'": "2024-01-15T10:00:01\n",
    "egrep -o 'service_[ab]' log.txt | sort -u": "service_a\nservice_b\n",
    "cat log.txt | wc -l": "60\n",
    "wc -l < log.txt": "60\n",
    "cat *.txt | wc -l": "60\n",
    "awk '$5 > 57 {print $5}' log.txt": "58\n59\n",
    "awk '/ERROR/ || $5 == 1 {n++} END{print n}' log.txt": "7\n",
    "awk '{split($1, t, \":\"); print t[1] \":\" t[2]}' log.txt | uniq -c | sed 's/^ *//'": (
        "60 2024-01-15T10:00\n"
    ),
    "awk '{print ($5 > 3)}' log.txt | sort | uniq -c | sort -rn | head -1 | tr -s ' '": " 56 1\n",
    "sed -n '3p' log.txt": LOG[2] + "\n",
    "cut -d' ' -f3 log.txt | sort | uniq -c | wc -l": "4\n",
    "echo a b | xargs -n1 echo x": "x a\nx b\n",
    "find . -name '*.txt' | xargs wc -l": "60 ./log.txt\n",
    "ls | xargs -I{} grep -c ERROR {}": "6\n",
    "grep nope log.txt 2>/dev/null || echo none": "none\n",
    "grep -q ERROR log.txt && echo yes; echo done": "yes\ndone\n",
    "LC_ALL=C sort -r log.txt | head -1": LOG[-1] + "\n",
    "less log.txt | head -1": LOG[0] + "\n",
    "echo hi | tee /dev/null": "hi\n",
    'grep "service_a msg 0$" log.txt | cut -d" " -f2': "ERROR\n",
    # Words that the old pattern blacklist rejected ("add " contains "dd ")
    "grep -c 'add block' log.txt || echo 'mv done'": "0\nmv done\n",
}


@pytest.mark.parametrize("command,expected", USEFUL.items(), ids=USEFUL.keys())
def test_useful_command(box, command, expected):
    assert run_command(command, box).stdout == expected


def test_absolute_path_to_the_log_is_fine(box):
    assert run_command(f"head -1 {box}/log.txt", box).stdout == LOG[0] + "\n"


def test_exit_code_is_the_commands_own(box):
    assert run_command("grep nope log.txt", box).exit_code == 1
    assert run_command("grep ERROR log.txt", box).exit_code == 0


def test_symlink_cannot_lead_outside(box):
    os.symlink("/etc/passwd", os.path.join(box, "link"))
    with pytest.raises(SandboxViolation):
        run_command("cat link", box)


def test_restricted_allowlist_also_covers_xargs(box):
    with pytest.raises(SandboxViolation):
        run_command("echo log.txt | xargs cat", box, allowed=["echo", "xargs"])


def test_timeout_kills_every_process(box):
    marker = "31337.25"
    result = run_command(f"awk 'BEGIN{{while(1) x={marker}}}'", box, timeout=1)
    assert result.exit_code == 124
    assert "timed out" in result.stderr
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    assert marker not in ps


def test_endless_output_is_cut_off(box):
    result = run_command("awk 'BEGIN{while(1) print 1}'", box, timeout=9, max_output=100)
    assert len(result.stdout) == 100
    assert result.total_chars <= sandbox.MAX_STAGE_BYTES
    assert "output limit" in result.stderr


def _run_unvalidated(argv, box):
    """Hand the runner a plan the validator would refuse, to test Landlock alone."""
    stage = {"argv": argv, "stdin": None, "stderr": "keep", "discard": False}
    request = {
        "plan": [{"op": ";", "stages": [stage]}],
        "timeout": 5,
        "max_output": 1000,
        "landlock": True,
        "require_landlock": True,
    }
    proc = subprocess.run(
        [sys.executable, "-I", "-S", sandbox.__file__],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        cwd=box,
        env={**sandbox.SAFE_ENV, "HF_TOKEN": "hf_canary"},
    )
    return json.loads(proc.stdout)


@needs_landlock
@pytest.mark.parametrize(
    "argv",
    [
        ["cat", "/etc/passwd"],
        ["cat", "../secret.txt"],
        ["cat", "/proc/self/environ"],
        ["ls", "/"],
        ["find", ".", "-maxdepth", "0", "-exec", "/bin/sh", "-c", "echo pwned", ";"],
        ["find", ".", "-maxdepth", "0", "-exec", sys.executable, "-c", "print('pwned')", ";"],
        ["awk", 'BEGIN{system("echo pwned")}'],
        ["sed", "-n", "w new.txt", "log.txt"],
        ["sort", "-o", "log.txt", "/dev/null"],
    ],
    ids=lambda argv: " ".join(argv)[:40],
)
def test_landlock_holds_without_the_validator(box, argv):
    result = _run_unvalidated(argv, box)
    assert result["abi"] >= 1
    assert result["stdout"] == ""
    assert sorted(os.listdir(box)) == ["log.txt"]
    assert os.path.getsize(os.path.join(box, "log.txt")) > 0


def test_require_landlock_fails_closed(box, monkeypatch):
    result = run_command("echo hi", box, landlock=False, require_landlock=True)
    assert result.stdout == ""
    assert "Landlock is required" in result.stderr
