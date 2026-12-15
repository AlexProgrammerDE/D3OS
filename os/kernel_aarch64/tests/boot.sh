#!/bin/sh
set -eu

image=$1
dtb=$(mktemp target/rpi4-test.XXXXXX)
trap 'rm -f "$dtb"' EXIT
dtc -I dts -O dtb -o "$dtb" os/kernel_aarch64/tests/memory.dts

test_boot() {
    source_name=$1
    heap=$2
    shift 2
    # The kernel runs indefinitely. Only a timeout is a normal exit.
    status=0
    output=$(timeout 5s qemu-system-aarch64 -machine raspi4b -kernel "$image" -display none -serial stdio "$@") || status=$?
    printf '%s\n' "$output"
    [ "$status" -eq 124 ] || exit 1
    printf '%s\n' "$output" | tr -d '\r' | awk -v source_name="$source_name" -v heap="$heap" '
        /^Exception level: EL1$/ { el1 = 1 }
        $0 == "RAM (" source_name "): 960 MiB" { ram = 1 }
        /^MMU and caches enabled, page permissions verified$/ { mmu = 1 }
        $0 == "Kernel heap at " heap { ready = 1 }
        /^Timer tick:/ {
            ticks++
            if (!el1 || !ram || !mmu || !ready || $0 != "Timer tick: " ticks) failed = 1
        }
        /Panic|Exception vector/ { failed = 1 }
        END { exit (failed || ticks < 3) }
    '
}

test_boot ATAG 0x200000
# The fixture reserves part of each of the next two 2 MiB blocks.
test_boot FDT 0x600000 -dtb "$dtb"
