#!/usr/bin/env python3
"""Does a change touch anything except comments in Scala files?

    comments_only.py BASE HEAD

Prints `code=false` when every changed file is an existing `.scala` file whose text is the same once comments are
removed, and `code=true` otherwise. CI uses it to skip the build for documentation pull requests. Anything it does not
understand counts as code, so a mistake here costs a CI run rather than hiding a change.
"""

import re
import subprocess
import sys

CHAR = re.compile(r"'(?:\\u[0-9a-fA-F]{4}|\\.|[^\\'\n])'")
IDENT = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")


class Unreadable(Exception):
    pass


def comment_end(s, i):
    """Index after the block comment that starts at `i`. Scala's block comments nest."""
    depth = 0
    while i < len(s):
        if s.startswith("/*", i):
            depth += 1
            i += 2
        elif s.startswith("*/", i):
            depth -= 1
            i += 2
            if depth == 0:
                return i
        else:
            i += 1
    raise Unreadable("unclosed comment")


def string_end(s, i, interpolated):
    """Index after the string literal whose opening quote is at `i`."""
    triple = s.startswith('"""', i)
    i += 3 if triple else 1
    while i < len(s):
        if interpolated and s.startswith("$$", i):
            i += 2
        elif interpolated and s.startswith("${", i):
            i = scan(s, i + 2, None, in_block=True)
        elif triple and s.startswith('"""', i):
            i += 3
            while s.startswith('"', i):  # """a"""" ends with a quote that belongs to the string
                i += 1
            return i
        elif not triple and s[i] == "\\":
            i += 2
        elif not triple and s[i] == '"':
            return i + 1
        elif not triple and s[i] == "\n":
            raise Unreadable("unclosed string")
        else:
            i += 1
    raise Unreadable("unclosed string")


def scan(s, i, out, in_block=False):
    """Walks code from `i`, adding everything but comments to `out`. Stops after the `}` closing an interpolation."""
    keep = out.append if out is not None else lambda _: None
    depth = 0
    while i < len(s):
        c = s[i]
        if s.startswith("//", i):
            end = s.find("\n", i)
            end = len(s) if end < 0 else end
            if s.startswith("//>", i):  # a scala-cli directive, which is code
                keep(s[i:end])
            i = end
        elif s.startswith("/*", i):
            i = comment_end(s, i)
            keep(" ")
        elif c == '"':
            end = string_end(s, i, interpolated=False)
            keep(repr(s[i:end]))  # on one line, so that blank lines inside it still count
            i = end
        elif c == "`":
            end = s.find("`", i + 1)
            if end < 0:
                raise Unreadable("unclosed backtick")
            keep(s[i : end + 1])
            i = end + 1
        elif c == "'" and (m := CHAR.match(s, i)):
            keep(m.group())
            i = m.end()
        elif m := IDENT.match(s, i):
            keep(m.group())
            i = m.end()
            if s.startswith('"', i):
                end = string_end(s, i, interpolated=True)
                keep(repr(s[i:end]))
                i = end
        else:
            if in_block and c == "{":
                depth += 1
            elif in_block and c == "}":
                if depth == 0:
                    return i + 1
                depth -= 1
            keep(c)
            i += 1
    if in_block:
        raise Unreadable("unclosed interpolation")
    return i


def code(source):
    """The lines of `source` without comments and blank lines. Indentation stays, because Scala 3 gives it meaning."""
    out = []
    scan(source, 0, out)
    return [line.rstrip() for line in "".join(out).split("\n") if line.strip()]


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout.decode("utf-8")


def first_code_change(base, head):
    """Why this is not a comment-only change, or None if it is one."""
    changes = git("diff", "--raw", "--no-renames", "-z", base, head).split("\0")[:-1]
    if not changes:
        return "nothing changed"
    for meta, path in zip(changes[::2], changes[1::2]):
        old_mode, new_mode, _, _, status = meta.lstrip(":").split()
        if status != "M" or old_mode != new_mode:
            return f"{path}: added, removed or changed mode"
        if not path.endswith(".scala"):
            return f"{path}: not a Scala file"
        try:
            if code(git("show", f"{base}:{path}")) != code(git("show", f"{head}:{path}")):
                return f"{path}: code changed"
        except (Unreadable, UnicodeDecodeError) as e:
            return f"{path}: {e}"
    return None


if __name__ == "__main__":
    reason = first_code_change(sys.argv[1], sys.argv[2])
    print(f"Running CI. {reason}" if reason else "Only comments changed, so CI is skipped.", file=sys.stderr)
    print(f"code={'true' if reason else 'false'}")
