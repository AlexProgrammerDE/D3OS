"""Drive the Pi serial console and check each response before sending more input."""

import os
import re
import select
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

image, initrd = sys.argv[1:]
hello = "Hello from Rust in D3OS EL0!"
prompt = b"d3os> "


def exchange(vm, data=b""):
    if data:
        vm.stdin.write(data)
        vm.stdin.flush()
    deadline = time.monotonic() + 5
    output = bytearray()
    while not output.endswith(prompt):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([vm.stdout], [], [], remaining)[0]:
            raise TimeoutError(f"No prompt after {data!r}: {output!r}")
        chunk = os.read(vm.stdout.fileno(), 4096)
        if not chunk:
            raise RuntimeError(f"QEMU stopped: {output!r}")
        output.extend(chunk)
    text = output[:-len(prompt)].decode().replace("\r\n", "\n")
    print(text, end="", flush=True)
    assert not re.search("Panic|Exception vector|EL0 fault|d3os> ", text)
    return text


def check_boot(vm, source, heap):
    boot = exchange(vm)
    assert "Exception level: EL1\n" in boot
    assert f"RAM ({source}): 960 MiB\n" in boot
    assert "MMU and caches enabled, page permissions verified\n" in boot
    assert f"Kernel heap at {heap}\n" in boot
    assert re.search(r"Loaded bin/hello from initrd at entry 0x[0-9a-f]+\n", boot)
    assert boot.count(hello) == boot.count("EL0 process") == 2
    assert f"{hello}\nEL0 process 1 exited\n{hello}\nEL0 process 2 exited\n" in boot

    previous = 0
    for _ in range(3):
        time.sleep(0.15)
        report = exchange(vm, b"threads\r")
        tick = int(re.search(r"Timer tick: (\d+)", report)[1])
        # Two boot processes take one slice each. Each round then takes three.
        assert tick > previous and (tick - 2) % 3 == 0
        previous = tick
        for worker in (1, 2):
            assert f"Thread {worker}: {(tick - 2) // 3} runs, last tick {tick - 3 + worker}\n" in report

    assert "run NAME" in exchange(vm, b"helx\x7fp\r\n")
    assert exchange(vm, b"ls\n") == "ls\nhello\nuptime\n"
    assert "missing executable" in exchange(vm, b"missing\r")
    assert "Usage: run NAME" in exchange(vm, b"run\r")
    result = exchange(vm, b"hello" + b" " * 124 + b"\r")
    assert "Command too long" in result and hello not in result
    for pid, command in enumerate((b"hello\r", b"run hello\n"), 3):
        assert exchange(vm, command).endswith(f"{hello}\nEL0 process {pid} exited\n")
    uptime = exchange(vm, b"run uptime\r")
    assert re.search(r"Uptime: \d+\.\d{3} s\nEL0 process 5 exited\n$", uptime)


def test(check, *args):
    command = ["qemu-system-aarch64", "-machine", "raspi4b", "-kernel", image,
               "-display", "none", "-serial", "stdio", *args]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as vm:
        try:
            check(vm)
        finally:
            vm.terminate()
            try:
                vm.wait(timeout=2)
            except subprocess.TimeoutExpired:
                vm.kill()


def invalid_entry(vm):
    boot = exchange(vm)
    assert "Cannot load bin/hello: invalid entry point" in boot and "EL0" not in boot
    assert "Thread 2:" in exchange(vm, b"threads\r")
    assert "Cannot run hello: invalid entry point" in exchange(vm, b"hello\r")
    assert "EL0 process 1 exited" in exchange(vm, b"uptime\r")


def no_archive(vm):
    assert "Missing or invalid initrd" in exchange(vm)
    assert "No initrd available" in exchange(vm, b"ls\r")
    assert "Thread 2:" in exchange(vm, b"threads\r")


with tempfile.TemporaryDirectory(dir="target") as directory:
    dtb = Path(directory) / "memory.dtb"
    subprocess.run(["dtc", "-I", "dts", "-O", "dtb", "-o", dtb,
                    Path(__file__).with_name("memory.dts")], check=True)
    test(lambda vm: check_boot(vm, "ATAG", "0x200000"), "-initrd", initrd)
    # The fixture reserves part of each of the next two 2 MiB blocks.
    test(lambda vm: check_boot(vm, "FDT", "0x600000"), "-initrd", initrd, "-dtb", dtb)
    bad = Path(directory) / "invalid.tar"
    with tarfile.open(initrd) as archive:
        entry = archive.getmember("bin/hello").offset_data + 24
    data = bytearray(Path(initrd).read_bytes())
    data[entry:entry + 8] = bytes(8)
    bad.write_bytes(data)
    test(invalid_entry, "-initrd", bad)
    test(no_archive)
