//! D3OS kernel for aarch64, currently targeting the Raspberry Pi 4.

#![no_std]
#![no_main]

extern crate alloc;

mod bcm2711;
mod boot;
mod exceptions;
mod frames;
mod memory;
mod mmu;
mod scheduler;
mod timer;
mod user;

use bcm2711::Uart;
use core::fmt::Write;
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Called by the boot code on core 0, with the firmware boot data in x0.
#[unsafe(no_mangle)]
extern "C" fn kernel_main(boot_data: usize) -> ! {
    let mut uart = Uart::init();
    let _ = writeln!(uart, "D3OS aarch64: booted on Raspberry Pi 4");
    let _ = writeln!(uart, "Exception level: EL{}", current_el());
    let map = unsafe { memory::MemoryMap::read(boot_data) };
    let _ = writeln!(uart, "RAM ({}): {} MiB", map.source, map.ram_bytes >> 20);

    // Only core 0 runs here, with interrupts masked and translation off.
    unsafe { mmu::enable(&map) };
    let _ = writeln!(uart, "MMU and caches enabled, page permissions verified");

    let heap = unsafe { frames::init(&map) };
    frames::verify();
    let _ = writeln!(uart, "Kernel heap at {heap:#x}");

    // The boot thread reports progress after the user programs run.
    unsafe { scheduler::init(&[worker as extern "C" fn(usize) -> !; WORKERS.len()]) };
    timer::start();
    let mut last_report = 0;
    loop {
        unsafe { core::arch::asm!("wfi", options(nostack)) };
        let tick = timer::ticks();
        if tick - last_report >= timer::HZ {
            last_report = tick;
            let _ = writeln!(uart, "Timer tick: {tick}");
            for (index, progress) in WORKERS.iter().enumerate() {
                let _ = writeln!(
                    uart,
                    "Thread {}: {} runs, last tick {}",
                    index + 1,
                    progress.runs.load(Relaxed),
                    progress.tick.load(Relaxed)
                );
            }
        }
    }
}

struct Progress {
    runs: AtomicU64,
    tick: AtomicU64,
}

static WORKERS: [Progress; 2] = [const {
    Progress {
        runs: AtomicU64::new(0),
        tick: AtomicU64::new(0),
    }
}; 2];

/// Keep the count local to each thread across preemptions. WFI waits for
/// an interrupt without calling the scheduler or giving up the CPU.
extern "C" fn worker(id: usize) -> ! {
    let progress = &WORKERS[id - 1];
    let mut runs = 0;
    let mut previous = 0;
    loop {
        let tick = timer::ticks();
        if tick != previous {
            previous = tick;
            runs += 1;
            progress.runs.store(runs, Relaxed);
            progress.tick.store(tick, Relaxed);
        }
        unsafe { core::arch::asm!("wfi", options(nostack)) };
    }
}

/// Returns the exception level the CPU currently runs in (0 to 3).
fn current_el() -> u64 {
    let el: u64;
    unsafe { core::arch::asm!("mrs {}, CurrentEL", out(reg) el, options(nomem, nostack, preserves_flags)) };
    (el >> 2) & 0b11
}

fn halt() -> ! {
    loop {
        unsafe { core::arch::asm!("wfe", options(nomem, nostack, preserves_flags)) };
    }
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    unsafe { core::arch::asm!("msr daifset, #2", options(nostack)) };
    let _ = writeln!(Uart::get(), "--- Panic ---\n{info}");
    halt();
}
