<p align="center">
  <a href="https://www.uni-duesseldorf.de/home/en/home.html"><img src="media/d3os.png" width=460></a>
</p>

**A new distributed operating system for data centers, developed by the [operating systems group](https://www.cs.hhu.de/en/research-groups/operating-systems.html) of the department of computer science at [Heinrich Heine University Düsseldorf](https://www.hhu.de)**

<p align="center">
  <a href="https://www.uni-duesseldorf.de/home/en/home.html"><img src="media/hhu.svg" width=300></a>
</p>

<p align="center">
  <a href="https://github.com/hhu-bsinfo/D3OS/actions/workflows/build.yml"><img src="https://github.com/hhu-bsinfo/D3OS/actions/workflows/build.yml/badge.svg"></a>
  <img src="https://img.shields.io/badge/Rust-2024-blue.svg">
  <img src="https://img.shields.io/badge/license-GPLv3-orange.svg">
</p>

## Requirements

For building D3OS, the following packages for Debian/Ubuntu based systems (or their equivalent packages on other distributions) need to be installed:
```bash
apt install rustup build-essential nasm dosfstools fdisk wget qemu-system-x86
```

This has been tested on Ubuntu 24.04.

For macOS, the same can be achieved with:
```bash
xcode-select --install
brew install rustup dosfstools nasm x86_64-elf-gcc gnu-tar wget qemu
brew link --force rustup
```

This has been tested on macOS 14.

[rustup](https://rustup.rs/) will download a _rust nightly_ toolchain on the first compile.

To run the build, the commands _cargo-make_ and _cargo-license_ are required. Install them with:
```bash
cargo install --no-default-features cargo-make cargo-license
```


## Build and Run

To build D3OS and run it in QEMU, just execute:
```bash
cargo make --no-workspace
```

To build a release version of D3OS (much faster) and run it in QEMU, just execute:
```bash
cargo make --no-workspace --profile production
```


To only build the bootable image _d3os.img_, run:
```bash
cargo make --no-workspace image
```

## Raspberry Pi 4B (AArch64 preview)

The port to the Raspberry Pi 4 lives in `os/kernel_aarch64`. The kernel starts on core 0 and runs at exception level 1 (EL1). The timer interrupts the CPU 30 times per second. Each interrupt switches to the next runnable thread in round-robin order. Two workers each have a 64 KiB stack and keep their own counters. The boot thread starts the serial shell as a separate user process at exception level 0 (EL0).

To build it and run it in QEMU, install `qemu-system-aarch64` (on Debian/Ubuntu: `qemu-system-arm`) and execute:
```bash
cargo make --no-workspace qemu-rpi4
```

To test Internet access, run this separate demo with Python 3 and QEMU with the `socket` and `user` network backends.

```bash
cargo make --no-workspace qemu-rpi4-checkip
```

D3OS gets a DHCP lease, resolves `checkip.amazonaws.com`, and sends an unencrypted HTTP request over TCP port 80. The demo prints your public IPv4 address and exits when the shell starts. To keep the QEMU window open, run `cargo make --no-workspace qemu-rpi4-checkip-window` instead. A normal boot skips this request.

QEMU connects the emulated mini UART to its network hub. The warning `hub 0 with no nics` is expected. This test bypasses the physical GENET driver.

Wait for the `d3os> ` prompt before you type. Use `help` to list commands and `threads` to check the timer and both worker counters. Type `hello` or `run uptime` to start a program. The prompt returns when the program exits or faults. Use `ps` to see the active user processes. Use `exit` to close the shell. The kernel starts a new shell with a new process ID.

Use `board` to read the board revision and firmware details. Use `cores` to run a prime count across the available CPUs. The secondary cores run kernel jobs. User processes stay on CPU 0.

The HDMI console mirrors the serial output. Type `desktop`, `desktop tasks`, or `desktop network` to see the system, process, or network view. Select a tab with the mouse or use the serial shell. Type `desktop off` to return to the console.

The following features still need tests on a physical Pi 4B. QEMU disables the Pi PCIe and GENET devices.

- Use `gpio 5` to read BCM GPIO5. Only change pin modes on pins that are safe to drive. The shell limits output to BCM 5, 6, 12, 13, 16, and 26.
- Connect USB devices before startup. Use `usb` to check detection. The driver supports boot protocol keyboards (US layout), mice, and bulk-only storage with 512-byte sectors. The first compatible disk can supply a writable `/usb` volume with the same FAT32 requirements as `/sd`.
- Use `ip` to check the Ethernet link and DHCP lease. Enter `dns NAME`, then use `ip` to see the result. The shell polls the network while it waits for input. Use `nettest` for a local TCP loopback test.

**Use remote diagnostics only on an isolated test network.** Anyone who can reach the port can read the replies. The service has no authentication or encryption. It starts disabled. Type `remote on` to open TCP port 8023 for up to 60 seconds or `remote off` to close it. The service accepts only `help`, `version`, `uptime`, and `quit`.

The kernel mounts the initial RAM disk as a read-only file system. Use `ls` to list programs in `/bin`, `ls /` to list the root directory, and `cat /etc/motd` to read the welcome message. Relative paths start at the root. The file system rejects `..` components.

Use `/tmp` for writable files. It works even if the initial RAM disk is missing. All processes share its contents. Files survive a shell restart but disappear when the kernel restarts. The kernel limits `/tmp` to 64 entries, including subdirectories, and 4096 bytes per file.

Try these commands at the serial prompt.

```text
mkdir /tmp/demo
touch /tmp/demo/note
write /tmp/demo/note Hello world
seek /tmp/demo/note 6 D3OS!
cat /tmp/demo/note
rm /tmp/demo/note
rm /tmp/demo
```

The example prints `Hello D3OS!`. The `write` command replaces the file contents and adds a newline. The `seek` command counts bytes from zero. With text, it overwrites bytes at that position. Without text, it prints the rest of the file. Use `rm` for closed files and empty directories.

For persistent storage in QEMU, install `dosfstools` and run the following task.

```bash
cargo make --no-workspace qemu-rpi4-sd
```

On the first run, the task creates a 64 MiB FAT32 image at `target/rpi4-sd.img`. Later runs reuse it. Back up this image before you run `cargo clean`. The standard `qemu-rpi4` task starts without an SD image.

At the prompt, type `write /sd/note.txt Hello D3OS`. Wait for the prompt to return before you stop QEMU. Run the same task again and type `cat /sd/note.txt` to read the saved text.

To test the Pi 4 EMMC2 controller with a partitioned card, install Python 3.11 or later and the device tree compiler (`dtc`) as well. Run the following task.

```bash
cargo make --no-workspace qemu-rpi4-emmc2
```

The task creates a 128 MiB image at `target/rpi4-emmc2.img` and reuses it on later runs. Back it up before you run `cargo clean`. QEMU loads the kernel directly. The first partition contains an empty FAT32 volume for boot partition tests. The second partition holds the files under `/sd`.

On a BCM2711 device tree, the kernel uses EMMC2 only if the device tree enables it. QEMU boots with ATAGs use the legacy controller. Both paths have only been tested in QEMU.

The kernel mounts a FAT32 volume with 512-byte sectors and the label `D3OSDATA` in its boot sector. The volume can start at sector zero or occupy one inactive primary MBR partition of type `0x0B` or `0x0C`. The kernel skips active partitions and rejects overlapping partitions, multiple matching volumes, and protective GPT entries. It never formats the disk.

Use ASCII paths with up to four components below `/sd`. A write must start at or before the end of the file. Close all SD handles before you remove an SD file or directory. This setup has only been tested in QEMU.

Each process can open up to eight files or directories. Each handle has its own position. The shell uses `Open`, `Read`, `Write`, `Seek`, `Readdir`, `Close`, `MkDir`, `Touch`, and `Unlink`. A read returns zero bytes at the end of a file.

The shell reads UART0 and USB keyboard input through `TerminalReadInput` in raw mode. If no byte is ready, the shell yields its time slice. It accepts up to 128 printable ASCII characters per line. Use Backspace to correct a typo. The shell runs one foreground program at a time. Try `run hello test message` to send text to a child process and read its reply.

The kernel enables the memory management unit (MMU) and both instruction and data caches. It maps kernel memory and device registers at their physical addresses. Code and constants are read-only. A guard page below the stack blocks access.

The kernel reads the RAM layout from the firmware device tree or from QEMU boot tags (ATAGs). It uses only complete, unreserved 2 MiB blocks in the first GiB of RAM. The page allocator supplies 4 KiB pages and reserves 1 MiB for the kernel heap.

The build compiles the shell and seven Rust programs in `os/application/hello_aarch64`. The `compile-rpi4` task sets `D3OS_SHELL` to the path of the stripped shell ELF file. The kernel embeds this file in `kernel8.img`. The build packs the programs (`hello`, `uptime`, `about`, `ps`, `ip`, `ls`, and `cat`) under `bin/` and the welcome message under `etc/motd` in an uncompressed TAR archive. QEMU passes the archive to the kernel with `-initrd`. The loader accepts static, little-endian AArch64 ELF executables with separate pages for code, constants, and writable data.

At startup, the kernel runs two copies of `bin/hello` at EL0. Each process has private page tables, data, and a 64 KiB stack. After both processes exit, the shell uses `ProcessExecuteBinary` to start a child and `ThreadJoin` to wait for it. Each process has one thread. If the archive is missing, the shell still accepts built-in commands. If one executable is invalid, you can still run the other.

Install Python 3.11 or later, the device tree compiler (`dtc`), `dosfstools`, and `mtools` to run the QEMU test. It checks both boot paths, memory protection, process isolation, and scheduling. It checks directory listings, file reads across buffer boundaries, independent file positions, shell restarts, and recovery after a child process faults. It also tests an invalid entry point and a boot without an archive. The SD tests start QEMU twice with a temporary image, compare file contents with `mtype`, and check the volume with `fsck.fat`. They also check that the MBR, boot partition, space after the data partition, and a volume with a different label stay unchanged.
```bash
cargo make --no-workspace test-rpi4
```

To build a 128 MiB SD card image for the Raspberry Pi 4B, install Python 3.11 or later, `dosfstools`, and `mtools`. Run the following command.

```bash
cargo make --no-workspace --profile production sd-image-rpi4
```

The first build downloads files from a [fixed Raspberry Pi firmware revision](https://github.com/raspberrypi/firmware/tree/65b6a5a78b5b8e9e9f1832ade0bb8749bca72c98/boot). The task caches them under `target/rpi4-firmware` and checks their SHA-256 hashes on each build. It creates `target/d3os-rpi4.img` with a boot partition and a 64 MiB `D3OSDATA` partition. Move the image before you build another one or run `cargo clean`.

To test the existing image, install QEMU and `fdtoverlay` from the device tree compiler package. Run the following command.

```bash
cargo make --no-workspace test-rpi4-card
```

The test extracts the kernel, initial RAM disk, device tree, and Bluetooth overlay from the boot partition. It applies the overlay and starts QEMU with a temporary snapshot of the card. It runs the UART boot test through a virtual serial port. QEMU loads the kernel directly. Booting through the Pi firmware still needs a hardware test.

To build a local preview, run the following commands. The task checks both FAT partitions and boots the image in QEMU before it saves the image and checksum. Move both files before you repeat the build. The task leaves `target/d3os-rpi4.img` unchanged.

```bash
cargo make --no-workspace --profile production release-rpi4
(cd target && sha256sum -c d3os-rpi4-preview.img.sha256)
```

To build only `loader/kernel8.img` and `loader/initrd-rpi4.tar`, run `cargo make --no-workspace image-rpi4`. For an existing test card with Pi firmware, copy both files to its boot partition. Use the settings in [config.txt](os/kernel_aarch64/config.txt). The [initramfs directive](https://www.raspberrypi.com/documentation/computers/config_txt.html#initramfs) loads the archive at 128 MiB.

The shell uses UART0 (GPIO14 TXD on pin 8, GPIO15 RXD on pin 10) at 115200 baud.

To test a physical Pi 4B on a POSIX host, connect its UART to a bidirectional serial adapter. Close any terminal that uses the adapter. Replace `/dev/ttyUSB0` with the device path for your adapter.

```bash
D3OS_UART=/dev/ttyUSB0 cargo make --no-workspace test-rpi4-uart
```

Wait for `Listening`, then start the Pi with the D3OS card. The test waits up to 60 seconds for the boot messages and the first shell prompt. It checks that the timer and both workers advance. It reads `/etc/motd`, lists `/sd`, and runs `uptime`. It sends no commands that change files. The test does not reset the Pi.

## Debugging 

### In a terminal with gdb

Open a terminal and compile and start D3OS in `qemu` halted by `gdb` with the following commands:
```bash
cargo make --no-workspace clean
cargo make --no-workspace debug
```

Open another terminal and start `gdb` with:
```bash
cargo make --no-workspace gdb
```
This will fire booting D3OS and stop in `boot.rs::start`.

Setting a breakpoint in `gdb`:
```bash
break kernel::naming::api::init
```

This way, a single application can also be debugged:

```bash
add-symbol-file loader/initrd/bin/hello
break main
```

For further commands check [GDB Quick Reference](docs/gdb-commands.pdf).

### In your editor

The repository contains debug configurations for RustRover, Visual Studio Code and Zed.
To debug userspace applications, you might need to modify them.

#### Visual Studio Code

A rustgdb launch configuration for visual studio code is provided.

To debug a userspace application, you need to adjust the .vscode/launch.json file. Here, the line 
```bash
{"text": "add-symbol-file ${workspaceRoot}/loader/initrd/bin/hello"}
```
needs to be adjusted for the specific application, by changing 'hello' to the desired application name.


## Creating a bootable USB stick

### Using towboot
D3OS uses [towboot](https://github.com/hhuOS/towboot) which is already installed after you have successfully compiled D3OS. 

Use following command (in the D3OS directory) to create a bootable media for the device referenced by `/mnt/external`

`$ towbootctl install /mnt/external --removable -- -config towboot.toml`

### Using balenaEtcher
Write the file `d3os.img` using [balenaEtcher](https://etcher.balena.io) to your USB stick.

## Repeatedly booting on a physical device

If you're trying to fix a bug, the workflow of "building D3OS, plugging a USB stick into your development device, flashing it, plugging the USB stick into your target device, boot" can get annoying.

If you do have a working network connection between these devices, this can get easier:

1. grab `towboot.efi` (from the [GitHub releases](https://github.com/hhuOS/towboot/releases) or with `./towbootctl extract --x86-64 loader/towboot.efi`) and place it into `loader/towboot.efi`
2. grab [`ipxe.efi`](https://boot.ipxe.org/ipxe.efi) and place it on a USB stick under `/BOOT/EFI/BOOTX64.EFI` (or on a FAT partition on the target device)
3. put the following into `/autoexec.ipxe`:
```sh
#!ipxe
dhcp
chain http://IP_OF_YOUR_HOST:8000/command.ipxe
```
4. `cd loader/; python3 -m http.server`
5. compile D3OS and boot with the created stick

This way, you only need to recompile and reboot the target, no need to re-flash.

## Passing an existing PCI device to the VM

To use a real device with QEMU, change the Makefile so that it uses `${CARGO_MAKE_WORKSPACE_WORKING_DIRECTORY}/qemu-pci.sh` instead of `qemu-system-x86_64`.
Also take a look at that script and fill in the constants at the top.

If you want to run D3OS on a different device, build with `cargo make --no-workspace image` and copy over `qemu-pci.sh`, `RELEASEX64_OVMF.fd` and `d3os.img`.
Run it with `./qemu-pci.sh -bios RELEASEX64_OVMF.fd -hda d3os.img`.
