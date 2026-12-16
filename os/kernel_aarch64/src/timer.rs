//! The EL1 virtual timer drives the scheduler on core 0.

use crate::bcm2711::gic;
use core::arch::asm;
use core::sync::atomic::{AtomicU64, Ordering};

pub const HZ: u64 = 30;

// Only the IRQ handler writes this counter.
static TICKS: AtomicU64 = AtomicU64::new(0);

pub fn ticks() -> u64 {
    TICKS.load(Ordering::Relaxed)
}

fn rearm() {
    let frequency: u64;
    unsafe {
        asm!("mrs {}, cntfrq_el0", out(reg) frequency, options(nostack));
        asm!("msr cntv_tval_el0, {}", "isb", in(reg) frequency / HZ, options(nostack));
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
extern "C" fn handle_irq(sp: usize) -> usize {
    let ack = gic::acknowledge();
    match ack & 0x3ff {
        gic::VIRTUAL_TIMER => {
            rearm();
            TICKS.fetch_add(1, Ordering::Relaxed);
        }
        1020..=1023 => return sp, // Special IDs do not need an end-of-interrupt write.
        id => panic!("Unexpected interrupt {id}"),
    }
    gic::end(ack);
    crate::scheduler::switch(sp)
}
