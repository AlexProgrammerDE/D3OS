#!/bin/sh
set -eu

image=$1
initrd=$2
dtb=$(mktemp target/rpi4-test.XXXXXX)
bad=$(mktemp target/rpi4-invalid.XXXXXX)
trap 'rm -f "$dtb" "$bad"' EXIT
dtc -I dts -O dtb -o "$dtb" os/kernel_aarch64/tests/memory.dts

test_boot() {
    source_name=$1
    heap=$2
    shift 2
    # The kernel runs indefinitely. Only a timeout is a normal exit.
    status=0
    output=$(timeout 5s qemu-system-aarch64 -machine raspi4b -kernel "$image" -initrd "$initrd" -display none -serial stdio "$@") || status=$?
    printf '%s\n' "$output"
    [ "$status" -eq 124 ] || exit 1
    printf '%s\n' "$output" | tr -d '\r' | awk -v source_name="$source_name" -v heap="$heap" '
        /^Exception level: EL1$/ { el1 = 1 }
        $0 == "RAM (" source_name "): 960 MiB" { ram = 1 }
        /^MMU and caches enabled, page permissions verified$/ { mmu = 1 }
        $0 == "Kernel heap at " heap { ready = 1 }
        /^Loaded bin\/hello from initrd at entry 0x[0-9a-f]+$/ { loaded = 1 }
        /^Hello from Rust in D3OS EL0!$/ { greetings++ }
        /^EL0 process / {
            exits++
            if (greetings != exits || $0 != "EL0 process " exits " exited") failed = 1
        }
        /^Timer tick:/ {
            if (!el1 || !ram || !mmu || !ready || !loaded || exits != 2 || pending) failed = 1
            # Each EL0 process consumes one timer slice before it exits.
            tick = (reports + 1) * 30 + exits
            if ($0 != "Timer tick: " tick) failed = 1
            pending = 1
        }
        /^Thread / {
            # Each round runs both workers, then the reporting boot thread.
            expected = "Thread " pending ": " ((tick - exits) / 3) " runs, last tick " (tick - 3 + pending)
            if (!pending || $0 != expected) failed = 1
            if (pending == 2) {
                reports++
                pending = 0
            } else {
                pending++
            }
        }
        /Panic|Exception vector|EL0 fault/ { failed = 1 }
        END { exit (failed || reports < 3 || greetings != 2 || exits != 2) }
    '
}

test_boot ATAG 0x200000
# The fixture reserves part of each of the next two 2 MiB blocks.
test_boot FDT 0x600000 -dtb "$dtb"

# The first TAR payload starts at byte 512. Clear the ELF entry point
# without changing the archive header. The kernel workers must still run.
cp "$initrd" "$bad"
dd if=/dev/zero of="$bad" bs=1 seek=$((512 + 24)) count=8 conv=notrunc 2>/dev/null
status=0
output=$(timeout 3s qemu-system-aarch64 -machine raspi4b -kernel "$image" -initrd "$bad" -display none -serial stdio) || status=$?
printf '%s\n' "$output"
[ "$status" -eq 124 ] || exit 1
printf '%s\n' "$output" | awk '
    /Cannot load bin\/hello: invalid entry point/ { rejected = 1 }
    /Thread 2: 10 runs, last tick 29/ { running = 1 }
    /Panic|Exception vector|EL0/ { failed = 1 }
    END { exit (failed || !rejected || !running) }
'
