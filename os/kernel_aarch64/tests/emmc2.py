"""Build a partitioned QEMU card without opening any existing disk for writing."""

from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

SECTOR = 512
DATA_START = 63 * 2048
DATA_COUNT = 64 * 2048


def create_image(path):
    mbr = bytearray(SECTOR)
    mbr[510:] = b"\x55\xaa"
    partitions = [
        (0x80, 2048, DATA_START - 2048, "BOOT"),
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
                out.seek(start * SECTOR)
                with volume.open("rb") as source:
                    shutil.copyfileobj(source, out)
            out.seek(0)
            out.write(mbr)
        # Publish only a complete image, without replacing an existing one.
        path.hardlink_to(image)


def prepare(directory):
    image = directory / "rpi4-emmc2.img"
    if not image.exists():
        create_image(image)
    dtb = directory / "emmc2.dtb"
    subprocess.run(["dtc", "-I", "dts", "-O", "dtb", "-o", dtb,
                    Path(__file__).with_suffix(".dts")], check=True)
    return image, dtb


def arguments(image, dtb):
    return ["-dtb", dtb, "-drive", f"if=none,id=sd2,format=raw,file={image}",
            "-device", "sd-card,bus=/generic-sdhci/sd-bus,drive=sd2"]


if __name__ == "__main__":
    import os
    image, dtb = prepare(Path("target"))
    os.execvp("qemu-system-aarch64", ["qemu-system-aarch64", "-machine", "raspi4b",
              "-kernel", sys.argv[1], "-initrd", sys.argv[2], "-display", "none",
              "-serial", "stdio", *arguments(image, dtb)])
