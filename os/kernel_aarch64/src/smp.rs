//! Secondary cores run bounded kernel jobs. EL0 scheduling stays on CPU 0.

use crate::{frames, memory::PAGE, mmu};
use core::arch::asm;
use core::sync::atomic::{
    AtomicUsize,
    Ordering::{Acquire, Release},
};

#[unsafe(no_mangle)]
static secondary_stacks: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static ONLINE: AtomicUsize = AtomicUsize::new(1);
static REQUEST: AtomicUsize = AtomicUsize::new(0);
static RESULT: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static DONE: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

unsafe extern "C" {
    fn secondary_entry();
}

fn wait_until(ready: impl Fn() -> bool) -> bool {
    use bcm2711_hal::arch_timer::{now, programmed_frequency};
    let start = now().ticks();
    while !ready() {
        if now().ticks().wrapping_sub(start) > programmed_frequency() / 4 {
            return false;
        }
        core::hint::spin_loop();
    }
    true
}

pub fn start() {
    let Some(stacks) = frames::allocate(12) else { return };
    for (cpu, stack) in secondary_stacks.iter().enumerate().skip(1) {
        stack.store(stacks.address() + cpu * 4 * PAGE, Release);
        unsafe { asm!("dc cvac, {}", in(reg) stack, options(nostack)) };
    }
    core::mem::forget(stacks);
    unsafe {
        asm!("dsb sy", options(nostack));
        mmu::release_cpus(secondary_entry as *const () as usize);
    }
    wait_until(|| online() == 4);
}

pub fn online() -> u32 {
    ONLINE.load(Acquire).count_ones()
}

fn primes(cpu: usize) -> usize {
    let first = (cpu * 2500).max(2);
    (first..(cpu + 1) * 2500)
        .filter(|n| {
            let mut d = 2;
            while d * d <= *n {
                if n.is_multiple_of(d) {
                    return false;
                }
                d += 1;
            }
            true
        })
        .count()
}

#[unsafe(no_mangle)]
extern "C" fn secondary_main(cpu: usize) -> ! {
    unsafe { mmu::activate_kernel() };
    ONLINE.fetch_or(1 << cpu, Release);
    let mut previous = 0;
    loop {
        let request = REQUEST.load(Acquire);
        if request != previous {
            RESULT[cpu].store(primes(cpu), Release);
            DONE[cpu].store(request, Release);
            previous = request;
        }
        unsafe { asm!("wfe", options(nostack)) };
    }
}

pub fn check() -> alloc::string::String {
    if online() != 4 {
        return alloc::format!("{} CPUs online, four required\n", online());
    }
    let id = REQUEST.fetch_add(1, Release) + 1;
    unsafe { asm!("dsb ishst", "sev", options(nostack)) };
    let local = primes(0);
    if !wait_until(|| DONE[1..].iter().all(|d| d.load(Acquire) == id)) {
        return "CPU job timed out\n".into();
    }
    let count = local + RESULT[1..].iter().map(|r| r.load(Acquire)).sum::<usize>();
    alloc::format!("4 CPUs, {count} primes below 10000\n")
}
