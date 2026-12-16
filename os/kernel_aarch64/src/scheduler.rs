//! Single-core round-robin scheduling. The front thread owns the live stack.

use crate::exceptions::ExceptionFrame;
use crate::frames::{self, Frames};
use crate::loader::Program;
use crate::memory::PAGE;
use crate::mmu::{self, AddressSpace};
use alloc::collections::VecDeque;
use core::arch::asm;
use core::sync::atomic::{AtomicUsize, Ordering};
use spin::Mutex;

const STACK_PAGES: usize = 16;

struct Thread {
    sp: usize,
    // Keep the allocation alive. The boot stack belongs to the linker.
    stack: Option<Frames>,
    process: Option<Process>,
}

struct Process {
    id: usize,
    space: AddressSpace,
}

impl Thread {
    fn new(frame: ExceptionFrame, process: Option<Process>) -> Option<Self> {
        let stack = frames::allocate(STACK_PAGES)?;
        let top = stack.address() + STACK_PAGES * PAGE;
        let sp = top - size_of::<ExceptionFrame>();
        unsafe { (sp as *mut ExceptionFrame).write(frame) };
        Some(Thread {
            sp,
            stack: Some(stack),
            process,
        })
    }

    fn user(program: &Program<'_>) -> Option<Self> {
        static NEXT_PID: AtomicUsize = AtomicUsize::new(1);
        let process = Process {
            space: AddressSpace::new(program)?,
            id: NEXT_PID.fetch_add(1, Ordering::Relaxed),
        };
        Self::new(ExceptionFrame::user(program.entry), Some(process))
    }
}

// Always mask IRQs before locking the queue on the boot core.
static RUN_QUEUE: Mutex<VecDeque<Thread>> = Mutex::new(VecDeque::new());
// An exiting thread still uses its kernel stack until the exception return.
static RETIRED: Mutex<Option<Thread>> = Mutex::new(None);

/// # Safety
/// Call once on core 0 before enabling IRQs. Entry points must never return.
pub unsafe fn init(program: Option<&Program<'_>>, entries: &[extern "C" fn(usize) -> !]) {
    let mut queue = RUN_QUEUE.lock();
    assert!(queue.is_empty());
    queue.push_back(Thread {
        sp: 0,
        stack: None,
        process: None,
    });
    if let Some(program) = program {
        for _ in 0..2 {
            queue.push_back(Thread::user(program).expect("Cannot allocate boot process"));
        }
    }
    for (index, &entry) in entries.iter().enumerate() {
        queue.push_back(Thread::new(ExceptionFrame::new(entry, index + 1), None).expect("Cannot allocate kernel thread"));
    }
}

// The boot thread must release the lock before the timer can preempt it.
fn with_queue<R>(f: impl FnOnce(&mut VecDeque<Thread>) -> R) -> R {
    let mask: u64;
    unsafe { asm!("mrs {}, daif", "msr daifset, #2", out(reg) mask, options(nostack)) };
    let result = f(&mut RUN_QUEUE.lock());
    unsafe { asm!("msr daif, {}", in(reg) mask, options(nostack)) };
    result
}

/// Wait for the foreground processes before returning control of UART to the shell.
pub fn wait_for_users() {
    while with_queue(|queue| queue.iter().any(|thread| thread.process.is_some())) {
        unsafe { asm!("wfi", options(nostack)) };
    }
    // We are back on the boot stack. Reclaim the last user thread here
    // so the timer never interrupts an allocation and takes the same lock.
    RETIRED.lock().take();
}

pub fn run(program: &Program<'_>) -> Result<(), &'static str> {
    let thread = Thread::user(program).ok_or("Not enough memory")?;
    with_queue(|queue| queue.push_back(thread));
    wait_for_users();
    Ok(())
}

pub fn process_id() -> usize {
    RUN_QUEUE.lock()[0].process.as_ref().expect("Expected EL0 caller").id
}

fn resume(next: &Thread, from_user: bool) -> usize {
    if from_user || next.process.is_some() {
        unsafe { mmu::activate(next.process.as_ref().map(|p| &p.space)) };
    }
    next.sp
}

pub fn exit() -> usize {
    let mut queue = RUN_QUEUE.lock();
    assert!(queue[0].process.is_some());
    *RETIRED.lock() = queue.pop_front();
    resume(&queue[0], true)
}

/// Save the interrupted thread and return the frame to restore on this IRQ.
pub fn switch(sp: usize) -> usize {
    let mut queue = RUN_QUEUE.lock();
    let current = queue.front_mut().unwrap();
    if let Some(stack) = &current.stack {
        let base = stack.address();
        assert!(
            sp >= base && sp + size_of::<ExceptionFrame>() <= base + STACK_PAGES * PAGE,
            "Invalid kernel stack"
        );
    }
    current.sp = sp;
    let from_user = current.process.is_some();
    queue.rotate_left(1);
    resume(&queue[0], from_user)
}
