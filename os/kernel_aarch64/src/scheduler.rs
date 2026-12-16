//! Single-core round-robin scheduling. The front thread owns the live stack.

use crate::exceptions::IrqFrame;
use crate::frames::{self, Frames};
use crate::memory::PAGE;
use alloc::collections::VecDeque;
use spin::Mutex;

const STACK_PAGES: usize = 16;

struct Thread {
    sp: usize,
    // Keep the allocation alive. The boot stack belongs to the linker.
    stack: Option<Frames>,
}

// Access only during boot or in the IRQ handler, with IRQs masked.
static RUN_QUEUE: Mutex<VecDeque<Thread>> = Mutex::new(VecDeque::new());

/// # Safety
/// Call once on core 0 before enabling IRQs. Entry points must never return.
pub unsafe fn init(entries: &[extern "C" fn(usize) -> !]) {
    let mut queue = RUN_QUEUE.lock();
    assert!(queue.is_empty());
    queue.push_back(Thread { sp: 0, stack: None });

    for (index, &entry) in entries.iter().enumerate() {
        let stack = frames::allocate(STACK_PAGES).expect("Cannot allocate kernel stack");
        let top = stack.address() + STACK_PAGES * PAGE;
        let sp = top - size_of::<IrqFrame>();
        // The first exception return starts the thread with its ID in x0.
        unsafe { (sp as *mut IrqFrame).write(IrqFrame::new(entry, index + 1)) };
        queue.push_back(Thread { sp, stack: Some(stack) });
    }
}

/// Save the interrupted thread and return the frame to restore on this IRQ.
pub fn switch(sp: usize) -> usize {
    let mut queue = RUN_QUEUE.lock();
    let current = queue.front_mut().unwrap();
    if let Some(stack) = &current.stack {
        let base = stack.address();
        assert!(sp >= base && sp + size_of::<IrqFrame>() <= base + STACK_PAGES * PAGE, "Invalid kernel stack");
    }
    current.sp = sp;
    queue.rotate_left(1);
    queue.front().unwrap().sp
}
