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
use syscall::return_vals::{Errno, SyscallResult};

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
    files: crate::vfs::Files,
    child: Option<usize>,
    waiting: bool,
    shell: bool,
    name: alloc::string::String,
    inbox: alloc::vec::Vec<u8>,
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
            files: Default::default(),
            child: None,
            waiting: false,
            shell: false,
            name: "hello".into(),
            inbox: alloc::vec::Vec::new(),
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

pub fn run_shell(program: &Program<'_>) -> Result<(), &'static str> {
    let mut thread = Thread::user(program).ok_or("Not enough memory")?;
    thread.process.as_mut().unwrap().shell = true;
    with_queue(|queue| queue.push_back(thread));
    wait_for_users();
    Ok(())
}

pub fn with_files<T>(f: impl FnOnce(&mut crate::vfs::Files) -> T) -> T {
    f(&mut RUN_QUEUE.lock()[0].process.as_mut().unwrap().files)
}

pub fn process_id() -> usize {
    RUN_QUEUE.lock()[0].process.as_ref().expect("Expected EL0 caller").id
}

/// Each EL0 process has one thread. Only the shell can start a foreground child.
pub fn spawn(program: &Program<'_>, name: &str, message: &[u8]) -> SyscallResult {
    let mut queue = RUN_QUEUE.lock();
    let parent = queue[0].process.as_mut().unwrap();
    if !parent.shell {
        return Err(Errno::EACCES);
    }
    if parent.child.is_some() {
        return Err(Errno::EBUSY);
    }
    // A previous child may have exited directly into the shell.
    RETIRED.lock().take();
    let mut thread = Thread::user(program).ok_or(Errno::ENOMEM)?;
    let child = thread.process.as_mut().unwrap();
    child.name = name.into();
    child.inbox.extend_from_slice(message);
    parent.inbox.clear();
    let id = child.id;
    parent.child = Some(id);
    queue.push_back(thread);
    Ok(id)
}

/// Keep the saved SVC frame on the parent's stack until the child exits.
pub fn join(frame: &mut ExceptionFrame, id: usize) -> usize {
    let mut queue = RUN_QUEUE.lock();
    let sp = frame as *mut ExceptionFrame as usize;
    let running = queue.iter().any(|t| t.process.as_ref().is_some_and(|p| p.id == id));
    let parent = queue[0].process.as_mut().unwrap();
    if parent.child != Some(id) {
        frame.x[0] = Errno::ESRCH as u64;
        return sp;
    }
    frame.x[0] = 0;
    if !running {
        parent.child = None;
        return sp;
    }
    parent.waiting = true;
    queue[0].sp = sp;
    queue.rotate_left(1);
    resume(&queue[0], true)
}

pub fn count() -> usize {
    RUN_QUEUE.lock().iter().filter(|t| t.process.is_some()).count()
}

pub fn receive(buffer: &mut [u8]) -> SyscallResult {
    let mut queue = RUN_QUEUE.lock();
    let inbox = &mut queue[0].process.as_mut().unwrap().inbox;
    if inbox.len() > buffer.len() {
        return Err(Errno::EINVAL);
    }
    let n = inbox.len();
    buffer[..n].copy_from_slice(inbox);
    inbox.clear();
    Ok(n)
}

pub fn reply(message: &[u8]) -> SyscallResult {
    let mut queue = RUN_QUEUE.lock();
    let id = queue[0].process.as_ref().unwrap().id;
    let parent = queue
        .iter_mut()
        .filter_map(|t| t.process.as_mut())
        .find(|p| p.child == Some(id))
        .ok_or(Errno::ESRCH)?;
    if !parent.inbox.is_empty() {
        return Err(Errno::EBUSY);
    }
    parent.inbox.extend_from_slice(message);
    Ok(message.len())
}

pub fn status() -> alloc::string::String {
    use core::fmt::Write;
    let mut text = alloc::string::String::from("PID  Process\n");
    for process in RUN_QUEUE.lock().iter().filter_map(|t| t.process.as_ref()) {
        let _ = writeln!(text, "{}    {}", process.id, if process.shell { "shell" } else { &process.name });
    }
    text
}

fn resume(next: &Thread, from_user: bool) -> usize {
    if from_user || next.process.is_some() {
        unsafe { mmu::activate(next.process.as_ref().map(|p| &p.space)) };
    }
    next.sp
}

pub fn exit() -> usize {
    let mut queue = RUN_QUEUE.lock();
    let exiting = queue[0].process.as_mut().unwrap();
    // Close handles before waking the parent, even if the kernel stack
    // must stay allocated until after the exception return.
    exiting.files = Default::default();
    let id = exiting.id;
    for parent in queue.iter_mut().filter_map(|thread| thread.process.as_mut()) {
        if parent.waiting && parent.child == Some(id) {
            parent.waiting = false;
            parent.child = None;
        }
    }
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
    while queue[0].process.as_ref().is_some_and(|p| p.waiting) {
        queue.rotate_left(1);
    }
    resume(&queue[0], from_user)
}
