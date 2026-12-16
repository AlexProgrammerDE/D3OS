"""Publish a local preview only after filesystem checks and a QEMU boot."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import sd_image


def release(kernel, initrd):
    output = Path("target/d3os-rpi4-preview.img")
    checksum = output.with_suffix(".img.sha256")
    if output.exists() or checksum.exists():
        sys.exit(f"Move {output} and {checksum} before building a new preview.")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        image = Path(temp) / output.name
        sd_image.build(kernel, initrd, image, output.parent / "rpi4-firmware")
        test = Path(__file__).parent / "tests" / "boot.py"
        subprocess.run([sys.executable, "-B", test, "--card", image], check=True)
        with image.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        manifest = Path(temp) / checksum.name
        manifest.write_text(f"{digest}  {output.name}\n")
        output.hardlink_to(image)
        checksum.hardlink_to(manifest)
        print(f"Verified {output} (SHA-256 {digest})")


if __name__ == "__main__":
    release(*map(Path, sys.argv[1:]))
