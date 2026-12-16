"""Run QEMU with a partitioned card on EMMC2."""

from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sd_image


def prepare(directory):
    image = directory / "rpi4-emmc2.img"
    if not image.exists():
        sd_image.create_image(image)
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
