"""Check a fresh Pi 4B boot over a POSIX serial port."""

from contextlib import contextmanager
import os
import re
import select
import sys
import termios
import time
import tty

PROMPT = b"d3os> "


@contextmanager
def serial_port(path):
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        original = termios.tcgetattr(fd)
        try:
            tty.setraw(fd, termios.TCSANOW)
            settings = termios.tcgetattr(fd)
            settings[2] |= termios.CLOCAL | termios.CREAD
            settings[2] &= ~getattr(termios, "CRTSCTS", 0)
            settings[4] = settings[5] = termios.B115200
            termios.tcsetattr(fd, termios.TCSAFLUSH, settings)
            yield fd
        finally:
            termios.tcsetattr(fd, termios.TCSANOW, original)
    finally:
        os.close(fd)


def read_prompt(fd, timeout, stage):
    deadline = time.monotonic() + timeout
    output = bytearray()
    while not output.endswith(PROMPT):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            raise TimeoutError(f"No prompt during {stage}. Last bytes: {output[-512:]!r}")
        chunk = os.read(fd, 4096)
        if not chunk:
            raise ConnectionError(f"Console disconnected during {stage}")
        output.extend(chunk)
        if b"--- Panic ---" in output or b"Exception vector" in output:
            raise RuntimeError(f"Kernel failure during {stage}. Last bytes: {output[-512:]!r}")
        if len(output) > 65536:
            raise RuntimeError(f"Too much output during {stage} without a prompt")
    text = output[:-len(PROMPT)].decode(errors="replace").replace("\r\n", "\n")
    print(text, end="", flush=True)
    if PROMPT.decode() in text:
        raise RuntimeError(f"Unexpected console output during {stage}")
    return text


def check_boot(fd, timeout=60, expected_lba=None):
    boot = read_prompt(fd, timeout, "boot")
    if "Board: Raspberry Pi 4B (FDT)" in boot and expected_lba is None:
        if not re.search(r"^Initrd: 0x8000000\.\.", boot, re.MULTILINE):
            print("The firmware loaded the initrd outside the default address. Check config.txt.")
    for marker in ("D3OS aarch64: booted on Raspberry Pi 4", "Exception level: EL1",
                   "RAM (FDT):", "MMU and caches enabled, page permissions verified",
                   "SD host: Emmc2",
                   "Loaded bin/hello from initrd", "D3OS shell"):
        if marker not in boot:
            raise RuntimeError(f"Missing boot message: {marker}")
    mount = re.search(r"FAT32 mounted at /sd \(LBA (\d+)\)", boot)
    if not mount or (expected_lba is not None and int(mount[1]) != expected_lba):
        raise RuntimeError("Missing or unexpected FAT32 data partition")
    if boot.count("Hello from Rust in D3OS EL0!") != 2 or "EL0 fault" in boot:
        raise RuntimeError("The two EL0 startup programs did not finish normally")

    def command(line):
        data = line.encode() + b"\r"
        if os.write(fd, data) != len(data):
            raise ConnectionError(f"Incomplete UART write for {line}")
        response = read_prompt(fd, 5, line)
        if not response.startswith(line + "\n") or "EL0 fault" in response:
            raise RuntimeError(f"Unexpected response to {line}")
        return response[len(line) + 1:]

    def counters():
        report = command("threads")
        patterns = [r"Timer tick: (\d+)", r"Thread 1: (\d+) runs", r"Thread 2: (\d+) runs"]
        values = []
        for pattern in patterns:
            match = re.search(pattern, report)
            if not match:
                raise RuntimeError("Incomplete thread report")
            values.append(int(match[1]))
        return values

    before = counters()
    time.sleep(0.25)
    for name, old, new in zip(("Timer", "Worker 1", "Worker 2"), before, counters()):
        if new <= old:
            raise RuntimeError(f"{name} counter did not advance")
    if "Welcome to D3OS" not in command("cat /etc/motd"):
        raise RuntimeError("Cannot read the initrd welcome message")
    if "sd/" not in command("ls /").splitlines():
        raise RuntimeError("Missing /sd directory")
    if "/sd: " in command("ls /sd"):
        raise RuntimeError("Cannot list the SD data partition")
    if not re.fullmatch(r"Uptime: \d+\.\d{3} s\nEL0 process \d+ exited\n", command("run uptime")):
        raise RuntimeError("The uptime program did not exit normally")
    print("Pi 4B UART boot checks passed.")


if __name__ == "__main__":
    path = os.environ.get("D3OS_UART")
    if not path:
        sys.exit("Set D3OS_UART to the serial device for the Pi 4B.")
    try:
        with serial_port(path) as port:
            print(f"Listening on {path} at 115200 baud. Start the Pi within 60 seconds.", flush=True)
            check_boot(port)
    except (OSError, RuntimeError, termios.error) as error:
        sys.exit(f"UART test failed on {path}: {error}")
