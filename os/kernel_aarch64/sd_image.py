"""Build a Pi 4B SD image in a temporary directory on the output filesystem."""

import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from urllib.request import urlopen

REVISION = "65b6a5a78b5b8e9e9f1832ade0bb8749bca72c98"
FIRMWARE = {
    "start4.elf": "b9c512d0dd89c294a019e648ae9d6c7651177de151e0a72be5ffb157a6cbdcd7",
    "fixup4.dat": "c7ef88436750a443456256b3565341032969dfc985e141def01c87db3821beea",
    "bcm2711-rpi-4-b.dtb": "9b572c00662cd3acab6a2b1ae5187bfb30faa78c3d3f0ded17e6910a5541d8fb",
    "overlays/disable-bt.dtbo": "ea69d22dedc607fee75eec57d8a4cc0f0eab93cd75393e61a64c49fbac912d02",
    "LICENCE.broadcom": "c7283ff51f863d93a275c66e3b4cb08021a5dd4d8c1e7acc47d872fbe52d3d6b",
    "COPYING.linux": "af8067302947c01fd9eee72befa54c7e3ef8a48fecde7fd71277f2290b2bf0f7",
}

SECTOR = 512
BOOT_START = 2048
DATA_START = 63 * 2048
DATA_COUNT = 64 * 2048


def create_image(path, boot=None):
    mbr = bytearray(SECTOR)
    mbr[510:] = b"\x55\xaa"
    partitions = [
        (0x80, BOOT_START, DATA_START - BOOT_START, "BOOT"),
        (0, DATA_START, DATA_COUNT, "D3OSDATA"),
    ]
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        image = Path(temp) / "card.img"
        with image.open("xb") as out:
            out.truncate(128 * 1024 * 1024)
            for i, (active, start, count, label) in enumerate(partitions):
                struct.pack_into("<B3xB3xII", mbr, 446 + 16 * i, active, 0x0C, start, count)
                volume = Path(temp) / label
                subprocess.run(["mkfs.fat", "-C", "-F", "32", "-h", str(start),
                                "-n", label, volume, str(count // 2)], check=True)
                if start == BOOT_START and boot is not None:
                    subprocess.run(["mcopy", "-s", "-i", volume, *sorted(boot.iterdir()), "::/"], check=True)
                if boot is not None:
                    subprocess.run(["fsck.fat", "-n", volume], check=True)
                out.seek(start * SECTOR)
                with volume.open("rb") as source:
                    shutil.copyfileobj(source, out)
            out.seek(0)
            out.write(mbr)
        # Publish only a complete image, without replacing an existing one.
        path.hardlink_to(image)


def stage_firmware(boot, cache):
    for name, digest in FIRMWARE.items():
        source = cache / name
        if not source.exists():
            url = f"https://raw.githubusercontent.com/raspberrypi/firmware/{REVISION}/boot/{name}"
            with urlopen(url, timeout=30) as response:
                data = response.read()
        else:
            data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Firmware checksum mismatch for {name}")
        if not source.exists():
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(data)
        dest = boot / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def build(kernel, initrd, output, cache=None):
    if output.exists():
        sys.exit(f"Move {output} before building another SD image.")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        boot = Path(temp)
        stage_firmware(boot, (cache or output.parent / "rpi4-firmware") / REVISION)
        shutil.copyfile(kernel, boot / "kernel8.img")
        shutil.copyfile(initrd, boot / "initrd-rpi4.tar")
        shutil.copyfile(Path(__file__).with_name("config.txt"), boot / "config.txt")
        create_image(output, boot)
    print(f"Created {output}")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
