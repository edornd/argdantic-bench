"""A fake real CLI for the wrapper tests. Each argument is one step: `kind:value`."""

import os
import signal
import sys
import time
from pathlib import Path


def main() -> int:
    for step in sys.argv[1:]:
        kind, _, value = step.partition(":")
        if kind == "out":
            sys.stdout.write(value + "\n")
            sys.stdout.flush()
        elif kind == "err":
            sys.stderr.write(value + "\n")
            sys.stderr.flush()
        elif kind == "big":
            sys.stdout.write("x" * int(value) + "\n")
            sys.stdout.flush()
        elif kind == "bytes":
            sys.stdout.buffer.write(bytes.fromhex(value))
            sys.stdout.flush()
        elif kind == "kill":
            os.kill(os.getpid(), signal.Signals[value])
        elif kind == "stdin":
            sys.stdout.write(sys.stdin.read())
            sys.stdout.flush()
        elif kind == "touch":
            Path(value).touch()
        elif kind == "sleep":
            time.sleep(float(value))
        elif kind == "exit":
            return int(value)
    return 0


if __name__ == "__main__":
    sys.exit(main())
