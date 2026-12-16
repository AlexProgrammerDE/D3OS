//! Single-core round-robin scheduling. The front thread owns the live stack.

use crate::exceptions::ExceptionFrame;
use crate::frames::{self, Frames};
use crate::memory::PAGE;
use crate::mmu::{self, AddressSpace};
use alloc::collections::VecDeque;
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
    fn new(frame: ExceptionFrame, process: Option<Process>) -> Self {
        let stack = frames::allocate(STACK_PAGES).expect("Cannot allocate kernel stack");
        let top = stack.address() + STACK_PAGES * PAGE;
        let sp = top - size_of::<ExceptionFrame>();
        unsafe { (sp as *mut ExceptionFrame).write(frame) };
        Thread {
            sp,
            stack: Some(stack),
            process,
        }
    }
}

// Access only during boot or exception handling, with IRQs masked.
static RUN_QUEUE: Mutex<VecDeque<Thread>> = Mutex::new(VecDeque::new());
// An exiting thread still uses its kernel stack until the exception return.
static RETIRED: Mutex<Option<Thread>> = Mutex::new(None);

/// # Safety
/// Call once on core 0 before enabling IRQs. Entry points must never return.
pub unsafe fn init(program: Option<&crate::loader::Program<'_>>, entries: &[extern "C" fn(usize) -> !]) {
    let mut queue = RUN_QUEUE.lock();
    assert!(queue.is_empty());
    queue.push_back(Thread {
        sp: 0,
        stack: None,
        process: None,
    });
    if let Some(program) = program {
        for id in 1..=2 {
            let process = Process {
                id,
                space: AddressSpace::new(program),
            };
            queue.push_back(Thread::new(ExceptionFrame::user(program.entry), Some(process)));
        }
    }
    for (index, &entry) in entries.iter().enumerate() {
        queue.push_back(Thread::new(ExceptionFrame::new(entry, index + 1), None));
    }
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
    RETIRED.lock().take();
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
