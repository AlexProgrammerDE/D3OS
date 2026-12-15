//! D3OS kernel for aarch64, currently targeting the Raspberry Pi 4.

#![no_std]
#![no_main]

mod bcm2711;
mod boot;
mod exceptions;
mod mmu;
mod timer;

use bcm2711::Uart;
use core::fmt::Write;
use core::panic::PanicInfo;

/// Called by the boot code on core 0, with the address of the device tree from the firmware.
#[unsafe(no_mangle)]
extern "C" fn kernel_main(device_tree: usize) -> ! {
    let mut uart = Uart::init();
    let _ = writeln!(uart, "D3OS aarch64: booted on Raspberry Pi 4");
    let _ = writeln!(uart, "Exception level: EL{}", current_el());
    let _ = writeln!(uart, "Device tree at: {device_tree:#x}");

    // Only core 0 runs here, with interrupts masked and translation off.
    unsafe { mmu::enable() };
    let _ = writeln!(uart, "MMU and caches enabled, page permissions verified");

    timer::start();
    let mut last_tick = 0;
    loop {
        unsafe { core::arch::asm!("wfi", options(nostack)) };
        let tick = timer::ticks();
        if tick != last_tick {
            let _ = writeln!(uart, "Timer tick: {tick}");
            last_tick = tick;
        }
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
    let _ = writeln!(Uart::get(), "--- Panic ---\n{info}");
    halt();
}
