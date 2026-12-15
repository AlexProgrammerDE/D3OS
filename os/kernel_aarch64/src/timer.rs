//! One virtual timer interrupt per second on core 0.

use crate::bcm2711::gic;
use core::arch::asm;
use core::sync::atomic::{AtomicU64, Ordering};

// Only the IRQ handler writes this counter. Use aligned loads and stores
// because exclusive accesses need normal memory.
static TICKS: AtomicU64 = AtomicU64::new(0);

pub fn ticks() -> u64 {
    TICKS.load(Ordering::Relaxed)
}

fn rearm() {
    unsafe {
        asm!(
            "mrs {freq}, cntfrq_el0",
            "msr cntv_tval_el0, {freq}",
            "isb",
            freq = out(reg) _,
            options(nostack)
        );
    }
}

pub fn start() {
    gic::init();
    rearm();
    unsafe {
        asm!("msr cntv_ctl_el0, {}", "isb", "msr daifclr, #2", in(reg) 1u64, options(nostack));
    }
}

#[unsafe(no_mangle)]
extern "C" fn handle_irq() {
    let ack = gic::acknowledge();
    match ack & 0x3ff {
        gic::VIRTUAL_TIMER => {
            rearm();
            TICKS.store(ticks() + 1, Ordering::Relaxed);
        }
        1020..=1023 => return, // Special IDs do not need an end-of-interrupt write.
        id => panic!("Unexpected interrupt {id}"),
    }
    gic::end(ack);
}
