//! D3OS kernel for aarch64, currently targeting the Raspberry Pi 4.

#![no_std]
#![no_main]

extern crate alloc;

mod bcm2711;
mod boot;
mod display;
mod exceptions;
mod frames;
mod hid;
mod loader;
mod memory;
mod mmu;
mod network;
mod scheduler;
mod sd;
mod smp;
mod timer;
mod usb;
mod user;
mod vfs;
mod volume;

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

    if map.pi4b {
        let _ = writeln!(uart, "Board: Raspberry Pi 4B (FDT)");
    }
    if let Some(range) = &map.initrd {
        let _ = writeln!(uart, "Initrd: {:#x}..{:#x}", range.start, range.end);
    }
    // Only core 0 runs here, with interrupts masked and translation off.
    unsafe { mmu::enable(&map) };
    let _ = writeln!(uart, "MMU and caches enabled, page permissions verified");

    if let Ok(revision) = bcm2711_hal::mailbox::board_revision() {
        let _ = writeln!(uart, "Mailbox: {} PCB {} ({:#x})", revision.board_name(), revision.pcb_revision(), revision.0);
    }
    let heap = unsafe { frames::init(&map) };
    frames::verify();
    if let Some((w, h)) = display::init() {
        let _ = writeln!(uart, "D3OS HDMI {w}x{h}");
    }
    let _ = writeln!(uart, "Kernel heap at {heap:#x}");

    if map.checkip {
        network::checkip::run(&mut uart);
    }
    if map.genet {
        network::init();
        let _ = write!(uart, "{}", network::status());
    }
    if map.pcie {
        match usb::init() {
            Ok(()) => {
                let _ = writeln!(uart, "{}", usb::status());
            }
            Err(reason) => {
                let _ = writeln!(uart, "USB: {reason}");
            }
        }
    }
    if map.spin_table {
        smp::start();
        let _ = writeln!(uart, "CPUs online: {}", smp::online());
    }
    let archive = map.initrd.as_ref().and_then(|range| {
        // The boot mapping keeps the reserved archive read-only.
        let archive = unsafe { core::slice::from_raw_parts(range.start as *const u8, range.len()) };
        tar_no_std::TarArchiveRef::new(archive).ok()
    });
    let sd = map.sd_host.and_then(|host| {
        let _ = writeln!(uart, "SD host: {host:?}");
        volume::mount(host)
    });
    if let Some(start) = sd {
        let _ = writeln!(uart, "FAT32 mounted at /sd (LBA {start})");
    } else if map.sd_host.is_none() {
        let _ = writeln!(uart, "SD disabled by device tree");
    } else {
        let _ = writeln!(uart, "No usable D3OSDATA volume");
    }
    let program = if vfs::mount(archive, sd.is_some()) {
        match vfs::binary("hello").map_err(|_| "missing executable").and_then(loader::Program::parse) {
            Ok(program) => {
                let _ = writeln!(uart, "Loaded bin/hello from initrd at entry {:#x}", program.entry);
                Some(program)
            }
            Err(reason) => {
                let _ = writeln!(uart, "Cannot load bin/hello: {reason}");
                None
            }
        }
    } else {
        let _ = writeln!(uart, "Missing or invalid initrd");
        None
    };
    unsafe { scheduler::init(program.as_ref(), &[worker as extern "C" fn(usize) -> !; WORKERS.len()]) };
    drop(program);
    timer::start();
    scheduler::wait_for_users();
    let shell = loader::Program::parse(include_bytes!(env!("D3OS_SHELL", "Build with cargo make --no-workspace compile-rpi4"))).expect("Invalid shell ELF");
    loop {
        scheduler::run_shell(&shell).expect("Cannot start shell");
        let _ = writeln!(uart, "Restarting shell");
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
