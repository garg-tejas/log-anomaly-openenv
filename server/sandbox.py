"""
Sandbox for untrusted, model-written shell commands.

Agents send arbitrary strings. Nothing here ever hands one to a shell. A command
goes through independent layers, so a gap in one is covered by the next:

1. Parse   - a small tokenizer understands quotes, pipes, ``;``, ``&&``, ``||``
             and a few harmless redirects. Substitution, backgrounding, file
             redirects and variables are rejected.
2. Validate - every stage must be an allowlisted program using allowlisted
             options, and every file operand must resolve inside the sandbox.
3. Rewrite - awk and sed run in their own ``--sandbox`` modes where available,
             and ``xargs`` is emulated so the arguments it builds are validated
             like any others.
4. Confine - a short-lived runner process drops the environment, sets rlimits and
             restricts itself with Landlock (Linux 5.13+, no root needed): it can
             read the episode directory, execute only the allowlisted binaries,
             write nowhere, and open no TCP connections.

This file is standard-library only because it is also the runner's entry point
(``python -I -S sandbox.py``).
"""

from __future__ import annotations

import ctypes
import getopt
import glob
import json
import os
import re
import resource
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SEARCH_PATH = "/usr/bin:/bin:/usr/local/bin"
SAFE_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "TZ": "UTC"}
MAX_COMMAND_LENGTH = 8192
MAX_STAGE_BYTES = 16 * 1024 * 1024  # per pipeline stage, enforced by RLIMIT_FSIZE
MAX_MEMORY_BYTES = 1024 * 1024 * 1024
MAX_STDERR_CHARS = 4000
MAX_XARGS_RUNS = 200


class SandboxViolation(ValueError):
    """The command is not something the sandbox will run."""


@dataclass
class SandboxResult:
    """Outcome of one command."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    total_chars: int = 0
    landlock_abi: int = 0


# =============================================================================
# 1. Parsing
# =============================================================================

Stage = Dict[str, Any]  # {"argv": [...], "stdin": path|None, "stderr": "keep"|"drop"|"merge", ...}
Pipeline = Dict[str, Any]  # {"op": ";"|"&&"|"||", "stages": [Stage, ...]}

_OPERATORS = ("&&", "||", "|", ";", "\n")
_GLOB_CHARS = "*?["


def _tokenize(command: str) -> List[Tuple[str, str]]:
    """Split a command into ("op" | "redir" | "glob" | "word", text) tokens."""
    tokens: List[Tuple[str, str]] = []
    word: Optional[List[str]] = None
    has_glob = False
    i, n = 0, len(command)

    def flush() -> None:
        nonlocal word, has_glob
        if word is not None:
            tokens.append(("glob" if has_glob else "word", "".join(word)))
        word, has_glob = None, False

    def check_expansion(pos: int) -> None:
        nxt = command[pos + 1 : pos + 2]
        if nxt and (nxt in "({_" or nxt.isalpha()):
            raise SandboxViolation("Shell expansion with $ is not allowed; use single quotes")

    while i < n:
        c = command[i]
        if c == "'":
            end = command.find("'", i + 1)
            if end < 0:
                raise SandboxViolation("Unterminated single quote")
            word = (word or []) + [command[i + 1 : end]]
            i = end + 1
        elif c == '"':
            word = word or []
            i += 1
            while i < n and command[i] != '"':
                if command[i] == "\\" and command[i + 1 : i + 2] in ("$", "`", '"', "\\", "\n"):
                    word.append("" if command[i + 1] == "\n" else command[i + 1])
                    i += 2
                    continue
                if command[i] == "`":
                    raise SandboxViolation("Command substitution is not allowed")
                if command[i] == "$":
                    check_expansion(i)
                word.append(command[i])
                i += 1
            if i >= n:
                raise SandboxViolation("Unterminated double quote")
            i += 1
        elif c == "\\":
            if i + 1 >= n:
                raise SandboxViolation("Trailing backslash")
            if command[i + 1] != "\n":
                word = (word or []) + [command[i + 1]]
            i += 2
        elif c == "`":
            raise SandboxViolation("Command substitution is not allowed")
        elif c == "$":
            check_expansion(i)
            word = (word or []) + [c]
            i += 1
        elif c in " \t\r":
            flush()
            i += 1
        elif c == "#" and word is None:
            while i < n and command[i] != "\n":
                i += 1
        elif c in "|&;\n":
            two = command[i : i + 2]
            if two == "|&" or (c == "&" and two != "&&"):
                raise SandboxViolation("Background jobs and |& are not allowed")
            op = two if two in _OPERATORS else c
            flush()
            tokens.append(("op", op))
            i += len(op)
        elif c in "<>":
            fd = ""
            if c == ">" and word is not None and word in (["1"], ["2"]):
                fd, word = word[0], None
            flush()
            match = re.match(r">&\s*([12])(?=\s|[|;&]|$)|(>>|>|<)(?![<>(&])", command[i:])
            if not match:
                raise SandboxViolation("This redirect is not allowed")
            tokens.append(("redir", f"{fd}{match.group(0).replace(' ', '')}"))
            i += match.end()
        elif c in "()":
            raise SandboxViolation("Subshells are not allowed")
        else:
            if c in _GLOB_CHARS:
                has_glob = True
            word = (word or []) + [c]
            i += 1
    flush()
    return tokens


def parse(command: str, cwd: str) -> List[Pipeline]:
    """Parse a command line into pipelines. Raises SandboxViolation."""
    if not command or not command.strip():
        raise SandboxViolation("Empty command")
    if len(command) > MAX_COMMAND_LENGTH:
        raise SandboxViolation("Command is too long")
    if "\0" in command:
        raise SandboxViolation("NUL bytes are not allowed")

    pipelines: List[Pipeline] = []
    stage: Stage = {}
    stages: List[Stage] = []
    next_op = ";"
    tokens = _tokenize(command)

    def new_stage() -> Stage:
        return {"argv": [], "stdin": None, "stderr": "keep", "discard": False}

    def end_stage() -> None:
        if not stage["argv"]:
            raise SandboxViolation("Syntax error: empty command")
        stages.append(stage)

    stage = new_stage()
    pos = 0
    while pos < len(tokens):
        kind, text = tokens[pos]
        pos += 1
        if kind == "op":
            if text == "|":
                end_stage()
                stage = new_stage()
            else:
                if stage["argv"] or stages:
                    end_stage()
                    pipelines.append({"op": next_op, "stages": stages})
                    next_op = ";"
                elif text in ("&&", "||"):
                    raise SandboxViolation(f"Syntax error near {text}")
                stage, stages = new_stage(), []
                if text in ("&&", "||"):
                    next_op = text
        elif kind == "redir":
            if text == "2>&1":
                stage["stderr"] = "merge"
                continue
            if ">&" in text:
                raise SandboxViolation("This redirect is not allowed")
            if pos >= len(tokens) or tokens[pos][0] == "op":
                raise SandboxViolation("Syntax error: redirect without a target")
            target = tokens[pos][1]
            pos += 1
            if text == "<":
                _check_path(target, cwd)
                stage["stdin"] = target
            elif target != "/dev/null":
                raise SandboxViolation("Writing to files is not allowed: the sandbox is read-only")
            elif text.startswith("2"):
                stage["stderr"] = "drop"
            else:
                stage["discard"] = True
        elif kind == "glob" and not text.startswith(("/", "-")) and ".." not in text:
            stage["argv"] += sorted(glob.glob(text, root_dir=cwd)) or [text]
        else:
            stage["argv"].append(text)

    if stage["argv"] or stages:
        end_stage()
        pipelines.append({"op": next_op, "stages": stages})
    elif next_op != ";":
        raise SandboxViolation(f"Syntax error: nothing after {next_op}")
    if not pipelines:
        raise SandboxViolation("Empty command")

    for pipeline in pipelines:
        for item in pipeline["stages"]:
            # `LC_ALL=C sort ...` is a common idiom; the locale is fixed, so drop it.
            while item["argv"] and re.fullmatch(r"(LC_ALL|LANG|LC_COLLATE)=\S*", item["argv"][0]):
                item["argv"].pop(0)
            if not item["argv"]:
                raise SandboxViolation("Syntax error: empty command")
    return pipelines


# =============================================================================
# 2. Validation
# =============================================================================


def _check_path(path: str, cwd: str) -> None:
    """Reject any file operand that resolves outside the sandbox directory."""
    if path in ("-", "/dev/null"):
        return
    root = os.path.realpath(cwd)
    real = os.path.realpath(os.path.join(root, path))
    if real != root and not real.startswith(root + os.sep):
        raise SandboxViolation(f"Path not allowed: {path} is outside the sandbox")


def _options(
    name: str, args: Sequence[str], short: str, long: Sequence[str] = (), permute: bool = True
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Parse args against an option allowlist. Unknown options are rejected."""
    exact = {o.rstrip("=") for o in long}
    for arg in args:
        if arg == "--":
            break
        # getopt and GNU both accept abbreviations; requiring exact names keeps
        # the two parsers from ever disagreeing about what an option means.
        if arg.startswith("--") and arg[2:].split("=", 1)[0] not in exact:
            raise SandboxViolation(f"Option not allowed for {name}: {arg.split('=', 1)[0]}")
    parser = getopt.gnu_getopt if permute else getopt.getopt
    try:
        opts, operands = parser(list(args), short, list(long))
    except getopt.GetoptError as e:
        raise SandboxViolation(f"Option not allowed for {name}: {e}") from None
    return opts, operands


def _simple(short: str, long: Sequence[str] = (), max_files: Optional[int] = None) -> Callable:
    """Validator for programs whose operands are all input files."""

    def check(name: str, args: List[str], cwd: str) -> List[str]:
        if name in ("head", "tail") and args and re.fullmatch(r"-\d+", args[0]):
            # `head -20 log.txt` is the historic spelling of `head -n 20 log.txt`.
            args = ["-n", args[0][1:], *args[1:]]
        _, files = _options(name, args, short, long)
        if max_files is not None and len(files) > max_files:
            raise SandboxViolation(f"{name} cannot write to files: the sandbox is read-only")
        for f in files:
            _check_path(f, cwd)
        return [name, *args]

    return check


def _check_grep(name: str, args: List[str], cwd: str) -> List[str]:
    args = [a for a in args if not re.fullmatch(r"--colou?r(=\w*)?", a)]
    opts, rest = _options(
        name,
        args,
        "EFGPe:f:iyvwxzcLlm:oqsbHhnTUZaIrRA:B:C:0123456789",  # `-5` means `-C 5`
        "extended-regexp fixed-strings basic-regexp perl-regexp regexp= file= ignore-case "
        "invert-match word-regexp line-regexp count files-with-matches files-without-match "
        "max-count= only-matching quiet silent no-messages byte-offset with-filename no-filename "
        "line-number null null-data after-context= before-context= context= text include= "
        "exclude= recursive line-buffered".split(),
    )
    flags = dict(opts)
    for flag, value in opts:
        if flag in ("-f", "--file"):
            _check_path(value, cwd)
    if not {"-e", "--regexp", "-f", "--file"} & set(flags):
        if not rest:
            raise SandboxViolation("grep needs a pattern")
        rest = rest[1:]
    for f in rest:
        _check_path(f, cwd)
    # egrep and fgrep are shell scripts on modern distributions; call grep directly.
    mode = {"egrep": ["-E"], "fgrep": ["-F"]}.get(name, [])
    return ["grep", *mode, *args]


def _strip_awk_literals(program: str) -> str:
    """Blank out awk strings, regexes and comments so operators can be inspected."""
    out: List[str] = []
    i, prev = 0, ""
    while i < len(program):
        c = program[i]
        if c == '"' or (c == "/" and not re.match(r"[\w)\]$]", prev or "(")):
            j = i + 1
            while j < len(program) and program[j] != c:
                j += 2 if program[j] == "\\" else 1
            out.append(" 0 ")
            i, prev = j + 1, "0"
            continue
        if c == "#":
            while i < len(program) and program[i] != "\n":
                i += 1
            continue
        out.append(c)
        if not c.isspace():
            prev = c
        i += 1
    return "".join(out)


_AWK_BANNED = re.compile(
    r"\bsystem\s*\(|\bgetline\b|\bARG[VC]\b|\bENVIRON\b|\bPROCINFO\b|\bfflush\b|@\s*(include|load)"
    r"|@\w+\s*\(|/inet"
)


def _check_awk(name: str, args: List[str], cwd: str) -> List[str]:
    opts, rest = _options(name, args, "F:v:", permute=False)
    if not rest:
        raise SandboxViolation("awk needs a program")
    program, operands = rest[0], rest[1:]
    for text in [program, *(value for _, value in opts)]:
        if _AWK_BANNED.search(text):
            raise SandboxViolation("awk may not use system(), getline, ENVIRON or ARGV")
    code = _strip_awk_literals(program)
    if "|" in code.replace("||", ""):
        raise SandboxViolation("awk pipes are not allowed")
    for statement in re.split(r"[;}\n]", code):
        printing = re.search(r"\bprintf?\b(.*)", statement)
        # `print a > b` is a redirect in awk; a comparison there needs parentheses.
        flat = printing.group(1) if printing else ""
        while re.search(r"\([^()]*\)", flat):
            flat = re.sub(r"\([^()]*\)", "", flat)
        if ">" in flat:
            raise SandboxViolation("awk may not write to files: the sandbox is read-only")
    for operand in operands:
        if not re.match(r"[A-Za-z_]\w*=", operand):
            _check_path(operand, cwd)
    if shutil.which("gawk", path=SEARCH_PATH):
        return ["gawk", "--sandbox", *args]
    return ["awk", *args]


def _check_sed(name: str, args: List[str], cwd: str) -> List[str]:
    if any(re.match(r"-[a-zA-Z]*i|--in-place", a) for a in args if a.startswith("-")):
        raise SandboxViolation("sed -i is not allowed: the sandbox is read-only")
    opts, rest = _options(
        name,
        args,
        "nEre:suz",
        "quiet silent regexp-extended expression= separate unbuffered null-data".split(),
    )
    if not any(flag in ("-e", "--expression") for flag, _ in opts):
        if not rest:
            raise SandboxViolation("sed needs a script")
        rest = rest[1:]
    for f in rest:
        _check_path(f, cwd)
    # GNU sed's own sandbox rejects the e, r and w commands.
    return ["sed", "--sandbox", *args]


_FIND_FLAGS = set("-print -print0 -ls -empty -a -o -and -or -not ! ( ) -prune -depth".split())
_FIND_VALUES = set(
    "-name -iname -path -ipath -regex -iregex -type -size -mtime -mmin -maxdepth -mindepth "
    "-printf -regextype".split()
)


def _check_find(name: str, args: List[str], cwd: str) -> List[str]:
    i = 0
    while i < len(args) and not args[i].startswith(("-", "!", "(")):
        _check_path(args[i], cwd)
        i += 1
    while i < len(args):
        if args[i] in _FIND_FLAGS:
            i += 1
        elif args[i] in _FIND_VALUES and i + 1 < len(args):
            i += 2
        else:
            raise SandboxViolation(f"Option not allowed for find: {args[i]}")
    return ["find", *args]


def _check_pager(name: str, args: List[str], cwd: str) -> List[str]:
    # Without a terminal a pager is just cat, and less can spawn programs.
    _, files = _options(name, args, "NSRFXEei")
    for f in files:
        _check_path(f, cwd)
    return ["cat", *files]


def _check_tee(name: str, args: List[str], cwd: str) -> List[str]:
    _, files = _options(name, args, "ai")
    if any(f != "/dev/null" for f in files):
        raise SandboxViolation("tee cannot write to files: the sandbox is read-only")
    return ["cat"]


def _check_date(name: str, args: List[str], cwd: str) -> List[str]:
    # getopt cannot express the optional value of -I. Set those flags aside, unless the
    # previous option consumes one as its value.
    view = [
        a
        for previous, a in zip(["", *args], args)
        if not re.fullmatch(r"-I\w*|--iso-8601(=\w+)?", a)
        or re.fullmatch(r"-[uR]*d|--date|--rfc-3339", previous)
    ]
    _, operands = _options(name, view, "d:uR", ["date=", "utc", "rfc-3339="])
    if any(not o.startswith("+") for o in operands):
        raise SandboxViolation("date may only format times, not set them")
    return ["date", *args]


def _check_text(name: str, args: List[str], cwd: str) -> List[str]:
    return [name, *args]


def _check_pwd(name: str, args: List[str], cwd: str) -> List[str]:
    if any(a not in ("-L", "-P") for a in args):
        raise SandboxViolation("pwd takes no arguments")
    return ["pwd", *args]


def _check_tr(name: str, args: List[str], cwd: str) -> List[str]:
    _options(name, args, "cCdst", ["complement", "delete", "squeeze-repeats", "truncate-set1"])
    return ["tr", *args]


def _xargs_spec(args: List[str]) -> Tuple[Dict[str, Any], List[str]]:
    """Split xargs arguments into the supported options and the inner command."""
    opts, inner = _options("xargs", args, "0rtn:I:d:L:P:", ["null", "no-run-if-empty"], False)
    spec: Dict[str, Any] = {"n": None, "replace": None, "delimiter": None, "lines": None}
    for flag, value in opts:
        if flag in ("-0", "--null"):
            spec["delimiter"] = "\0"
        elif flag == "-d":
            spec["delimiter"] = {"\\n": "\n", "\\t": "\t", "\\0": "\0"}.get(value, value)
            if len(spec["delimiter"]) != 1:
                raise SandboxViolation("xargs -d needs a single character")
        elif flag == "-I":
            if not value:
                raise SandboxViolation("xargs -I needs a placeholder")
            spec["replace"] = value
        elif flag in ("-n", "-L"):
            if not value.isdigit() or int(value) < 1:
                raise SandboxViolation(f"xargs {flag} needs a positive number")
            spec["n" if flag == "-n" else "lines"] = int(value)
    return spec, inner or ["echo"]


def _check_xargs(name: str, args: List[str], cwd: str) -> List[str]:
    _, inner = _xargs_spec(args)
    program = inner[0]
    if program == "xargs" or program not in VALIDATORS:
        raise SandboxViolation(f"Command not allowed: xargs {program}")
    return ["xargs", *args]


VALIDATORS: Dict[str, Callable[[str, List[str], str], List[str]]] = {
    "grep": _check_grep,
    "egrep": _check_grep,
    "fgrep": _check_grep,
    "awk": _check_awk,
    "sed": _check_sed,
    "cat": _simple("AbeEnstTuv", ["number", "number-nonblank", "show-all", "squeeze-blank"]),
    "head": _simple("c:n:qvz", ["lines=", "bytes=", "quiet", "silent", "verbose"]),
    "tail": _simple("c:n:qvz", ["lines=", "bytes=", "quiet", "silent", "verbose"]),
    "less": _check_pager,
    "more": _check_pager,
    "sort": _simple(
        "bcCdfghiMmnrRsuVzk:t:S:",
        "reverse numeric-sort key= field-separator= unique human-numeric-sort version-sort "
        "general-numeric-sort month-sort ignore-case stable check ignore-leading-blanks".split(),
    ),
    "uniq": _simple(
        "cdDiuzf:s:w:",
        "count repeated unique ignore-case skip-fields= skip-chars= check-chars=".split(),
        max_files=1,
    ),
    "wc": _simple("clmwL", ["bytes", "chars", "lines", "words", "max-line-length"]),
    "cut": _simple(
        "b:c:d:f:nsz",
        "bytes= characters= delimiter= fields= complement only-delimited output-delimiter=".split(),
    ),
    "tr": _check_tr,
    "tee": _check_tee,
    "diff": _simple("abBcdeEiNqrstuwyU:C:W:", ["unified", "brief", "side-by-side"]),
    "comm": _simple("123z", ["check-order", "nocheck-order", "total"]),
    "xargs": _check_xargs,
    "find": _check_find,
    "ls": _simple("aAbBcCdfFgGhHiklLmnNopqQrRsStuUvxXZ1", ["all", "human-readable", "reverse"]),
    "stat": _simple("Ltc:", ["format=", "printf=", "terse", "dereference"]),
    "file": _simple("bikLNnpr", ["brief", "mime", "mime-type", "mime-encoding"]),
    "echo": _check_text,
    "printf": _check_text,
    "date": _check_date,
    "pwd": _check_pwd,
}


def validate(command: str, cwd: str, allowed: Optional[Sequence[str]] = None) -> List[Pipeline]:
    """Parse and validate a command. Returns the plan the runner executes."""
    permitted = set(VALIDATORS) if allowed is None else set(allowed) & set(VALIDATORS)
    plan = parse(command, cwd)
    for pipeline in plan:
        for stage in pipeline["stages"]:
            name, args = stage["argv"][0], stage["argv"][1:]
            if name not in permitted:
                raise SandboxViolation(
                    f"Command not allowed: {name}. Use: {', '.join(sorted(permitted))}"
                )
            stage["argv"] = VALIDATORS[name](name, args, cwd)
            if name == "xargs" and _xargs_spec(args)[1][0] not in permitted:
                raise SandboxViolation(f"Command not allowed: xargs {_xargs_spec(args)[1][0]}")
    return plan


# =============================================================================
# 4. Confinement (runs inside the runner process)
# =============================================================================

_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_PR_SET_NO_NEW_PRIVS = 38

_FS_EXECUTE, _FS_WRITE_FILE, _FS_READ_FILE, _FS_READ_DIR = 1, 2, 4, 8


def landlock_abi() -> int:
    """Landlock ABI version offered by the kernel, or 0 if unavailable."""
    if not sys.platform.startswith("linux"):
        return 0
    libc = ctypes.CDLL(None, use_errno=True)
    return max(0, libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, None, ctypes.c_size_t(0), 1))


def _binaries() -> Dict[str, str]:
    """Resolve every program the validators can emit to a real path."""
    found = {}
    for name in [*VALIDATORS, "gawk"]:
        path = shutil.which(name, path=SEARCH_PATH)
        if path:
            found[name] = os.path.realpath(path)
    return found


def _apply_landlock(cwd: str, binaries: Sequence[str]) -> int:
    """Confine this process and its children. Returns the ABI used (0 = none)."""
    abi = landlock_abi()
    if abi < 1:
        return 0
    libc = ctypes.CDLL(None, use_errno=True)

    fs_bits = 13 if abi == 1 else 14 if abi == 2 else 15 if abi < 5 else 16
    handled_fs = (1 << fs_bits) - 1
    fields = [handled_fs]
    if abi >= 4:
        fields.append(0b11)  # TCP bind and connect: no rule is added, so both are denied
    if abi >= 6:
        fields.append(0b11)  # abstract unix sockets and signals stay inside the sandbox
    attr = struct.pack(f"={len(fields)}Q", *fields)
    ruleset = libc.syscall(
        _SYS_LANDLOCK_CREATE_RULESET, ctypes.c_char_p(attr), ctypes.c_size_t(len(attr)), 0
    )
    if ruleset < 0:
        return 0

    def allow(path: str, access: int) -> None:
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        try:
            if not os.path.isdir(path):
                access &= ~_FS_READ_DIR
            rule = struct.pack("=Qi", access, fd)
            if libc.syscall(_SYS_LANDLOCK_ADD_RULE, ruleset, 1, ctypes.c_char_p(rule), 0):
                raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for {path}")
        finally:
            os.close(fd)

    allow(cwd, _FS_READ_FILE | _FS_READ_DIR)
    for binary in binaries:
        allow(binary, _FS_EXECUTE | _FS_READ_FILE)
    for pattern in ("/lib*/ld-*.so*", "/lib/*/ld-*.so*", "/usr/lib*/ld-*.so*"):
        for loader in glob.glob(pattern):
            allow(os.path.realpath(loader), _FS_EXECUTE | _FS_READ_FILE)
    for shared in (
        "/lib",
        "/lib64",
        "/usr/lib",
        "/usr/lib64",
        "/usr/share/misc",
        "/usr/share/file",
    ):
        allow(shared, _FS_READ_FILE | _FS_READ_DIR)
    for data in ("/etc/ld.so.cache", "/etc/magic", "/usr/share/zoneinfo", "/dev/null"):
        allow(data, _FS_READ_FILE | _FS_READ_DIR)

    try:
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
            return 0
        if libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ruleset, 0):
            return 0
    finally:
        os.close(ruleset)
    return abi


def _anonymous_file():
    """A file with no name, so stage output never touches a readable path."""
    if hasattr(os, "memfd_create"):
        return os.fdopen(os.memfd_create("stage"), "w+b")
    return tempfile.TemporaryFile()


class _Executor:
    """Runs a validated plan one stage at a time."""

    def __init__(self, cwd: str, binaries: Dict[str, str]):
        self.cwd = cwd
        self.binaries = binaries
        self.devnull = open(os.devnull, "rb")

    def spawn(self, argv: List[str], stdin: Any, stdout: Any, stderr: Any) -> int:
        path = self.binaries.get(argv[0])
        if path is None:
            stderr.write(f"{argv[0]}: not installed in this environment\n".encode())
            stderr.flush()
            return 127
        proc = subprocess.run(
            argv, executable=path, stdin=stdin, stdout=stdout, stderr=stderr, env=SAFE_ENV
        )
        if proc.returncode == -signal.SIGXFSZ:
            os.lseek(stderr.fileno(), 0, os.SEEK_END)
            os.write(stderr.fileno(), f"{argv[0]}: output limit exceeded\n".encode())
        return proc.returncode if proc.returncode >= 0 else 128 - proc.returncode

    def xargs(self, args: List[str], stdin: Any, stdout: Any, stderr: Any) -> int:
        """xargs, with every constructed command validated before it runs."""
        spec, inner = _xargs_spec(args)
        text = stdin.read().decode("utf-8", "replace")
        if spec["delimiter"] is not None:
            items = [t for t in text.split(spec["delimiter"]) if t]
        elif spec["replace"] or spec["lines"]:
            items = [line.strip() for line in text.splitlines() if line.strip()]
        else:
            items = shlex.split(text)

        if spec["replace"]:
            commands = [[a.replace(spec["replace"], item) for a in inner] for item in items]
        else:
            size = spec["n"] or spec["lines"] or 1000
            batches = [items[i : i + size] for i in range(0, len(items), size)]
            if spec["lines"]:
                batches = [[w for line in b for w in shlex.split(line)] for b in batches]
            commands = [[*inner, *batch] for batch in batches]
        if len(commands) > MAX_XARGS_RUNS:
            raise SandboxViolation(f"xargs would run more than {MAX_XARGS_RUNS} commands")

        status = 0
        for command in commands:
            argv = VALIDATORS[command[0]](command[0], command[1:], self.cwd)
            if self.spawn(argv, self.devnull, stdout, stderr):
                status = 123
        return status

    def run(self, plan: List[Pipeline]) -> Tuple[bytes, bytes, int]:
        out, status = b"", 0
        with _anonymous_file() as errors:
            for pipeline in plan:
                if (pipeline["op"] == "&&" and status) or (pipeline["op"] == "||" and not status):
                    continue
                source = self.devnull
                for stage in pipeline["stages"]:
                    if stage["stdin"]:
                        source = open(os.path.join(self.cwd, stage["stdin"]), "rb")
                    sink = _anonymous_file()
                    dropped = _anonymous_file()
                    err = {"keep": errors, "merge": sink, "drop": dropped}[stage["stderr"]]
                    argv = stage["argv"]
                    if argv[0] == "xargs":
                        status = self.xargs(argv[1:], source, sink, err)
                    else:
                        status = self.spawn(argv, source, sink, err)
                    if stage["discard"]:
                        sink = _anonymous_file()
                    sink.seek(0)
                    source = sink
                out += source.read(MAX_STAGE_BYTES)
            errors.seek(0)
            return out, errors.read(), status


def _runner() -> None:
    """Entry point of the confined process: plan on stdin, result on stdout."""
    request = json.load(sys.stdin)
    cwd = os.path.realpath(os.getcwd())
    timeout = int(request["timeout"]) + 1
    limits = {
        resource.RLIMIT_CPU: timeout,
        resource.RLIMIT_FSIZE: MAX_STAGE_BYTES,
        resource.RLIMIT_CORE: 0,
        resource.RLIMIT_NOFILE: 128,
        resource.RLIMIT_AS: MAX_MEMORY_BYTES,
    }
    for limit, value in limits.items():
        try:
            resource.setrlimit(limit, (value, value))
        except (ValueError, OSError):
            pass

    binaries = _binaries()
    executor = _Executor(cwd, binaries)
    "".encode("utf-8", "replace").decode("utf-8", "replace")
    abi = _apply_landlock(cwd, list(binaries.values())) if request["landlock"] else 0
    if request["require_landlock"] and not abi:
        result = {"error": "Landlock is required but this kernel does not provide it"}
    else:
        try:
            out, err, status = executor.run(request["plan"])
            text = out.decode("utf-8", "replace")
            result = {
                "stdout": text[: request["max_output"]],
                "total": len(text),
                "stderr": err.decode("utf-8", "replace")[:MAX_STDERR_CHARS],
                "status": status,
                "abi": abi,
            }
        except (SandboxViolation, OSError, ValueError) as e:
            result = {"error": str(e)}
    json.dump(result, sys.stdout)


# =============================================================================
# Public API
# =============================================================================


def run_command(
    command: str,
    cwd: str,
    timeout: float = 10,
    max_output: int = 32000,
    allowed: Optional[Sequence[str]] = None,
    landlock: bool = True,
    require_landlock: Optional[bool] = None,
) -> SandboxResult:
    """
    Validate and run one agent command.

    Raises SandboxViolation if the command is rejected before anything runs.
    ``landlock=False`` exists so tests can prove the validator stands on its own.
    """
    if require_landlock is None:
        require_landlock = os.getenv("LOG_ANOMALY_REQUIRE_LANDLOCK", "0").lower() in ("1", "true")
    plan = validate(command, cwd, allowed)
    request = json.dumps(
        {
            "plan": plan,
            "timeout": timeout,
            "max_output": max_output,
            "landlock": landlock,
            "require_landlock": require_landlock,
        }
    )
    proc = subprocess.Popen(
        [sys.executable, "-I", "-S", os.path.abspath(__file__)],
        cwd=cwd,
        env=SAFE_ENV,  # no API keys or tokens from the server's environment
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        raw, runner_err = proc.communicate(request.encode(), timeout=timeout)
    except subprocess.TimeoutExpired:
        # Kill the whole group: killing only the leader would orphan its children.
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return SandboxResult(stderr=f"Command timed out ({timeout:g}s limit)", exit_code=124)
    try:
        data = json.loads(raw)
    except ValueError:
        detail = runner_err.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no output"]
        return SandboxResult(stderr=f"Sandbox runner failed: {detail[0]}", exit_code=125)
    if "error" in data:
        return SandboxResult(stderr=data["error"], exit_code=126)
    return SandboxResult(
        stdout=data["stdout"],
        stderr=data["stderr"],
        exit_code=data["status"],
        total_chars=data["total"],
        landlock_abi=data["abi"],
    )


if __name__ == "__main__":
    _runner()
