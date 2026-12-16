"""Drive the Pi serial console and check each response before sending more input."""

import hashlib
import os
import re
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import emmc2
import uart
from emmc2 import sd_image

hello = "Hello from Rust in D3OS EL0!"


def exchange(vm, data=b"", *, expect_fault=False):
    if data:
        vm.stdin.write(data)
        vm.stdin.flush()
    text = uart.read_prompt(vm.stdout.fileno(), 5, repr(data))
    assert ("EL0 fault" in text) == expect_fault
    return text


def ram_files(vm):
    def command(line, output=""):
        assert exchange(vm, line.encode() + b"\r") == line + "\n" + output

    command("ls /tmp")
    command("mkdir /tmp/demo")
    assert "Already exists" in exchange(vm, b"mkdir /tmp/demo\r")
    command("touch /tmp/demo/note")
    command("cat /tmp/demo/note")
    command("ls /tmp/demo", "note\n")
    command("write /tmp/demo/note Hello world")
    command("touch /tmp/demo/note")
    command("seek /tmp/demo/note 6", "world\n")
    command("seek /tmp/demo/note 6 D3OS!")
    command("cat /tmp/demo/note", "Hello D3OS!\n")
    assert "Directory not empty" in exchange(vm, b"rm /tmp/demo\r")
    assert "Invalid path" in exchange(vm, b"seek /tmp/demo/note -1\r")
    assert "limit reached" in exchange(vm, b"seek /tmp/demo/note 4096 x\r")
    command("cat /tmp/demo/note", "Hello D3OS!\n")
    command("write /tmp/demo/note ok")
    command("cat /tmp/demo/note", "ok\n")
    command("seek /tmp/demo/note 5 x")
    command("cat /tmp/demo/note", "ok\n\0\0x")
    command("rm /tmp/demo/note")
    assert "No such file" in exchange(vm, b"cat /tmp/demo/note\r")
    command("rm /tmp/demo")
    command("ls /tmp")
    command("write /tmp/session keep")
    assert "Read-only" in exchange(vm, b"write /etc/motd forbidden\r")
    assert "Read-only" in exchange(vm, b"rm /bin/hello\r")
    assert "Read-only" in exchange(vm, b"rm /tmp\r")
    assert "Invalid path" in exchange(vm, b"touch /tmp/../escape\r")


def check_boot(vm, source, heap):
    boot = exchange(vm)
    assert "Exception level: EL1\n" in boot
    assert "D3OS HDMI 800x600" in boot
    assert f"RAM ({source}): 960 MiB\n" in boot
    assert "MMU and caches enabled, page permissions verified\n" in boot
    assert f"Kernel heap at {heap}\n" in boot
    assert re.search(r"Loaded bin/hello from initrd at entry 0x[0-9a-f]+\n", boot)
    assert boot.count(hello) == boot.count("EL0 process") == 2
    # Both processes must finish before the shell starts. A timer interrupt
    # can switch between their greeting and exit syscalls.
    for pid in (1, 2):
        assert boot.index(hello) < boot.index(f"EL0 process {pid} exited\n") < boot.index("D3OS shell")

    assert "D3OS shell (PID 3)" in boot
    assert exchange(vm, b"ps\r") == "ps\nPID  Process\n3    shell\n"
    for mode, value in [("high", 1), ("low", 0), ("in", 0)]:
        assert f"GPIO5 = {value}" in exchange(vm, f"gpio 5 {mode}\r".encode())
    assert "unavailable" in exchange(vm, b"gpio 14 high\r")
    assert "unavailable" in exchange(vm, b"gpio 32\r")
    assert "Raspberry Pi 4 Model B revision" in exchange(vm, b"board\r")
    assert "xHCI unavailable" in exchange(vm, b"usb\r")
    assert "No such file" in exchange(vm, b"ls /usb\r")
    assert "GENET unavailable" in exchange(vm, b"ip\r")
    assert "TCP loopback passed" in exchange(vm,b"nettest\r")
    assert "Network unavailable" in exchange(vm,b"remote on\r")
    if source == "ATAG":
        assert "4 CPUs, 1229 primes" in exchange(vm,b"cores\r")
    for page in ("system","tasks","network"):
        assert "HDMI desktop" in exchange(vm, f"desktop {page}\r".encode())
    assert "HDMI console" in exchange(vm, b"desktop off\r")
    previous = 0
    previous_runs = [0, 0]
    for _ in range(3):
        time.sleep(0.15)
        report = exchange(vm, b"threads\r")
        tick = int(re.search(r"Timer tick: (\d+)", report)[1])
        # The shell can yield early on an empty FIFO or use a full timer slice.
        assert tick > previous
        previous = tick
        workers = re.findall(r"Thread (\d+): (\d+) runs, last tick (\d+)", report)
        assert len(workers) == 2
        # A worker can lose its first slice before it updates its counter.
        # Check each counter independently and keep the round-robin order check.
        for index, (worker, runs, last_tick) in enumerate(workers):
            assert int(worker) == index + 1
            assert int(runs) > previous_runs[index]
            previous_runs[index] = int(runs)
            assert int(last_tick) == tick - 2 + index

    assert "run NAME" in exchange(vm, b"helx\x7fp\r\n")
    assert exchange(vm, b"ls\n") == "ls\nhello\nuptime\nps\nip\nabout\nls\ncat\n"
    assert exchange(vm, b"ls /\r") == "ls /\nbin/\netc/\ntmp/\n"
    assert exchange(vm, b"ls etc/\r") == "ls etc/\nmotd\n"
    motd = (Path(__file__).parents[1] / "initrd/etc/motd").read_text()
    for path in ("/etc/motd", "etc/motd"):
        command = f"cat {path}"
        assert exchange(vm, command.encode() + b"\r") == command + "\n" + motd
    assert "No such file or directory" in exchange(vm, b"cat /missing\r")
    assert "Not a directory" in exchange(vm, b"ls /etc/motd\r")
    assert "Is a directory" in exchange(vm, b"cat /etc\r")
    assert "Invalid path" in exchange(vm, b"cat ../etc/motd\r")
    assert "missing executable" in exchange(vm, b"missing\r")
    assert "Usage: run NAME" in exchange(vm, b"run\r")
    result = exchange(vm, b"hello" + b" " * 124 + b"\r")
    assert "Command too long" in result and hello not in result
    for pid, command in enumerate((b"hello\r", b"run hello\n"), 4):
        assert exchange(vm, command).endswith(f"{hello}\nEL0 process {pid} exited\n")
    uptime = exchange(vm, b"run uptime\r")
    assert re.search(r"Uptime: \d+\.\d{3} s\nEL0 process 6 exited\n$", uptime)

    assert exchange(vm, b"ps\r") == "ps\nPID  Process\n3    shell\n"
    ram_files(vm)
    restart = exchange(vm, b"exit\r")
    assert "EL0 process 3 exited\nRestarting shell\nD3OS shell (PID 7)" in restart
    assert exchange(vm, b"cat /tmp/session\r") == "cat /tmp/session\nkeep\n"
    assert "EL0 process 8 exited" in exchange(vm, b"hello\r")
    assert exchange(vm,b"run hello private message\r").endswith("exited\nprivate message\n")
    assert "private message" not in exchange(vm,b"hello\r")
    assert "Processes: 2" in exchange(vm,b"run about\r")
    assert "    ps\n" in exchange(vm,b"run ps\r")
    assert "GENET unavailable" in exchange(vm,b"run ip\r")
    assert "motd\n" in exchange(vm,b"run ls /etc\r")
    assert "Welcome to D3OS" in exchange(vm,b"run cat /etc/motd\r")


def test(check, *args, console=subprocess.PIPE):
    command = ["qemu-system-aarch64", "-machine", "raspi4b", "-kernel", image,
               "-display", "none", "-serial", "stdio", *args]
    with subprocess.Popen(command, stdin=console, stdout=console) as vm:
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
    assert "Cannot run hello: invalid executable" in exchange(vm, b"hello\r")
    assert "EL0 process 2 exited" in exchange(vm, b"uptime\r")


def child_fault(vm):
    assert "D3OS shell (PID 3)" in exchange(vm)
    assert "EL0 fault in process 4" in exchange(vm, b"uptime\r", expect_fault=True)
    assert "3    shell" in exchange(vm, b"ps\r")
    assert "EL0 process 5 exited" in exchange(vm, b"hello\r")


def no_archive(vm):
    assert "Missing or invalid initrd" in exchange(vm)
    assert exchange(vm, b"write /tmp/file hello\r") == "write /tmp/file hello\n"
    assert exchange(vm, b"cat /tmp/file\r") == "cat /tmp/file\nhello\n"
    assert "No initrd available" in exchange(vm, b"ls\r")
    assert "No initrd available" in exchange(vm, b"cat /etc/motd\r")
    assert "Thread 2:" in exchange(vm, b"threads\r")


def sd_files(directory):
    card = Path(directory) / "sd.img"
    drive = ("-drive", f"if=sd,format=raw,file={card}")
    # mkfs.fat -C only creates new images. Never pass it a host device.
    subprocess.run(["mkfs.fat", "-C", "-F", "32", "-n", "D3OSDATA", card, "65536"], check=True)
    seed = Path(directory) / "seed.txt"
    seed.write_bytes(b"a" * 510 + b"12345678" + b"b" * 600 + b"\n")
    subprocess.run(["mcopy", "-i", card, seed, "::/seed.txt"], check=True)

    def first_boot(vm):
        assert "FAT32 mounted at /sd" in exchange(vm)
        assert "sd/\n" in exchange(vm, b"ls /\r")
        assert "Invalid path" in exchange(vm, b"cat /sd/../etc/motd\r")
        assert exchange(vm, b"mkdir /sd/demo\r") == "mkdir /sd/demo\n"
        assert exchange(vm, b"write /sd/demo/note.txt Hello world\r") == "write /sd/demo/note.txt Hello world\n"
        assert exchange(vm, b"seek /sd/seed.txt 510 ABCDEFGH\r") == "seek /sd/seed.txt 510 ABCDEFGH\n"
        assert "Directory not empty" in exchange(vm, b"rm /sd/demo\r")
        assert "note.txt" in exchange(vm, b"ls /sd/demo\r")

    def second_boot(vm):
        assert "FAT32 mounted at /sd" in exchange(vm)
        assert exchange(vm, b"cat /sd/demo/note.txt\r") == "cat /sd/demo/note.txt\nHello world\n"
        assert exchange(vm, b"cat /sd/seed.txt\r") == "cat /sd/seed.txt\n" + expected.decode()
        assert exchange(vm, b"write /sd/demo/note.txt ok\r") == "write /sd/demo/note.txt ok\n"
        assert exchange(vm, b"cat /sd/demo/note.txt\r") == "cat /sd/demo/note.txt\nok\n"
        assert exchange(vm, b"rm /sd/demo/note.txt\r") == "rm /sd/demo/note.txt\n"
        assert exchange(vm, b"rm /sd/demo\r") == "rm /sd/demo\n"

    test(first_boot, "-initrd", initrd, *drive)
    expected = seed.read_bytes().replace(b"12345678", b"ABCDEFGH")
    assert subprocess.check_output(["mtype", "-i", card, "::/seed.txt"]) == expected
    assert subprocess.check_output(["mtype", "-i", card, "::/demo/note.txt"]) == b"Hello world\n"
    subprocess.run(["fsck.fat", "-n", card], check=True)
    test(second_boot, *drive)
    subprocess.run(["fsck.fat", "-n", card], check=True)

    def other_volume(vm):
        assert "FAT32 mounted" not in exchange(vm)
        assert "No such file" in exchange(vm, b"write /sd/unwanted.txt x\r")
        assert "sd/" not in exchange(vm, b"ls /\r")

    other = Path(directory) / "other.img"
    subprocess.run(["mkfs.fat", "-C", "-F", "32", "-n", "OTHER", other, "65536"], check=True)
    def checksum():
        with other.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()

    before = checksum()
    test(other_volume, "-initrd", initrd, "-drive", f"if=sd,format=raw,file={other}")
    assert checksum() == before


def partitioned_card(directory):
    card, dtb = emmc2.prepare(directory)
    args = emmc2.arguments(card, dtb)
    start = sd_image.DATA_START * sd_image.SECTOR
    size = sd_image.DATA_COUNT * sd_image.SECTOR

    def protected_hash():
        digest = hashlib.sha256()
        with card.open("rb") as stream:
            for _ in range(start // (1024 * 1024)):
                digest.update(stream.read(1024 * 1024))
            stream.seek(start + size)
            digest.update(stream.read())
        return digest.digest()

    def save(vm):
        boot = exchange(vm)
        assert "SD host: Emmc2" in boot
        assert f"FAT32 mounted at /sd (LBA {sd_image.DATA_START})" in boot
        assert exchange(vm, b"write /sd/keep.txt persistent\r") == "write /sd/keep.txt persistent\n"

    def restore(vm):
        assert "SD host: Emmc2" in exchange(vm)
        assert exchange(vm, b"cat /sd/keep.txt\r") == "cat /sd/keep.txt\npersistent\n"

    def reject(vm):
        assert "FAT32 mounted" not in exchange(vm)
        assert "sd/" not in exchange(vm, b"ls /\r")

    before = protected_hash()
    test(save, "-initrd", initrd, *args)
    test(restore, *args)
    assert protected_hash() == before
    assert subprocess.check_output(["mtype", "-i", f"{card}@@{start}", "::/keep.txt"]) == b"persistent\n"
    volume = directory / "data.fat"
    with card.open("rb") as source, volume.open("xb") as out:
        source.seek(start)
        for _ in range(size // (1024 * 1024)):
            out.write(source.read(1024 * 1024))
    subprocess.run(["fsck.fat", "-n", volume], check=True)

    # A sparse 4 GiB image switches QEMU to SDHC block addressing and CSD v2.
    with card.open("r+b") as stream:
        stream.truncate(4 * 1024**3)
    test(restore, *args)

    disabled = directory / "disabled.dtb"
    source = Path(emmc2.__file__).with_suffix(".dts").read_text()
    subprocess.run(["dtc", "-I", "dts", "-O", "dtb", "-o", disabled],
                   input=source.replace('"okay"', '"disabled"'), text=True, check=True)
    test(reject, *emmc2.arguments(card, disabled))

    # Keep a valid FAT boot sector but make the partition too small,
    # overlap its neighbour, exceed the card, or mark it active.
    with card.open("rb") as stream:
        mbr = stream.read(512)
    for offset, value in [(462 + 12, 2048), (446 + 12, sd_image.DATA_START),
                          (462 + 12, 0xffffffff), (462, 0x80)]:
        invalid = bytearray(mbr)
        struct.pack_into("<I", invalid, offset, value)
        with card.open("r+b") as stream:
            stream.write(invalid)
        test(reject, *args)


def check_card(card, directory):
    boot = f"{card}@@{sd_image.BOOT_START * sd_image.SECTOR}"
    subprocess.run(["mcopy", "-s", "-i", boot, "::/*", directory], check=True)
    for name, digest in sd_image.FIRMWARE.items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest, name
    config = (directory / "config.txt").read_text().splitlines()
    assert "arm_64bit=1" in config and "enable_uart=1" in config
    assert "kernel=kernel8.img" in config and "initramfs initrd-rpi4.tar 0x08000000" in config
    assert "dtoverlay=disable-bt" in config
    dtb = directory / "combined.dtb"
    subprocess.run(["fdtoverlay", "-i", directory / "bcm2711-rpi-4-b.dtb", "-o", dtb,
                    directory / "overlays/disable-bt.dtbo"], check=True)

    # Connect QEMU to the master and use the hardware test on the slave.
    master, slave = os.openpty()
    try:
        with uart.serial_port(os.ttyname(slave)) as port:
            test(lambda _: uart.check_boot(port, timeout=5, expected_lba=sd_image.DATA_START), "-snapshot",
                 "-initrd", directory / "initrd-rpi4.tar",
                 *emmc2.arguments(card, dtb), console=master)
    finally:
        os.close(slave)
        os.close(master)


with tempfile.TemporaryDirectory(dir="target") as directory:
    if sys.argv[1] == "--card":
        image = Path(directory) / "kernel8.img"
        os.environ["TMPDIR"] = str(Path(directory).resolve())
        check_card(Path(sys.argv[2]), Path(directory))
        sys.exit(0)

    image, initrd = sys.argv[1:]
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
    # Replace the first instruction of uptime with BRK #0 to exercise EL0 fault recovery.
    with tarfile.open(initrd) as archive:
        base = archive.getmember("bin/uptime").offset_data
    data = bytearray(Path(initrd).read_bytes())
    entry, headers = struct.unpack_from("<QQ", data, base + 24)
    offset, address = struct.unpack_from("<QQ", data, base + headers + 8)
    struct.pack_into("<I", data, base + offset + entry - address, 0xD4200000)
    bad.write_bytes(data)
    test(child_fault, "-initrd", bad)
    test(no_archive)
    sd_files(directory)
    partitioned_card(Path(directory))
