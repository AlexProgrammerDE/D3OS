//! Exercise the D3OS syscall ABI and private EL0 memory across preemption.
#![no_std]
#![no_main]

use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use naming::shared_types::{OpenOptions, SeekOrigin};
use syscall::{SystemCall::*, return_vals::Errno, syscall};

static OWNER: AtomicUsize = AtomicUsize::new(0);

#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    let mut id = 0u128;
    syscall(ProcessId, &[&raw mut id as usize]).unwrap();
    assert_ne!(id, 0);
    assert_eq!(OWNER.swap(id as usize, Relaxed), 0);

    // Both boot processes keep their first descriptor open across preemption.
    let path = c"/bin/hello".as_ptr() as usize;
    let flags = OpenOptions::READONLY.bits();
    let fd = syscall(Open, &[path, flags]).unwrap();
    assert_eq!(fd, 0);
    let mut magic = [0u8; 4];
    let ptr = magic.as_mut_ptr() as usize;
    assert_eq!(syscall(Read, &[fd, ptr, 2]), Ok(2));

    let start = syscall(GetSystemTime, &[]).unwrap();
    while syscall(GetSystemTime, &[]).unwrap() == start {}
    assert_eq!(OWNER.load(Relaxed), id as usize);

    assert_eq!(syscall(Read, &[fd, 0x80000, 2]), Err(Errno::EINVAL));
    assert_eq!(syscall(Read, &[fd, ptr + 2, 2]), Ok(2));
    assert_eq!(&magic, b"\x7fELF");
    assert_eq!(syscall(Seek, &[fd, (-2isize) as usize, SeekOrigin::Current as usize]), Ok(2));
    assert_eq!(syscall(Seek, &[fd, (-3isize) as usize, SeekOrigin::Current as usize]), Err(Errno::EINVAL));
    assert_eq!(syscall(Read, &[fd, ptr, 2]), Ok(2));
    assert_eq!(&magic[..2], b"LF");
    let end = syscall(Seek, &[fd, 0, SeekOrigin::End as usize]).unwrap();
    assert!(end > 4);
    assert_eq!(syscall(Read, &[fd, ptr, 4]), Ok(0));
    assert_eq!(syscall(Write, &[fd, ptr, 4]), Err(Errno::ERDONLY));
    assert_eq!(syscall(Close, &[fd]), Ok(0));
    assert_eq!(syscall(Read, &[fd, ptr, 4]), Err(Errno::EBADF));
    assert_eq!(syscall(Close, &[fd]), Err(Errno::EBADF));
    assert_eq!(syscall(Open, &[path, OpenOptions::READWRITE.bits()]), Err(Errno::ERDONLY));
    assert_eq!(syscall(Open, &[usize::MAX, flags]), Err(Errno::EINVAL));

    assert_eq!(syscall(ProcessId, &[usize::MAX - 7]), Err(Errno::EINVAL));
    assert_eq!(syscall(TerminalWriteOutput, &[0x80000, 1]), Err(Errno::EINVAL));
    assert_eq!(syscall(TerminalReadInput, &[0x80000, 1, 2]), Err(Errno::EINVAL));
    assert_eq!(syscall(ProcessExecuteBinary, &[usize::MAX, 5]), Err(Errno::EINVAL));
    assert_eq!(syscall(ThreadJoin, &[id as usize]), Err(Errno::ESRCH));
    assert_eq!(syscall(ProcessStatus, &[0x80000, 64]), Err(Errno::EINVAL));
    assert!(syscall(ProcessCount, &[]).unwrap() >= 1);
    assert_eq!(syscall(ReceiveMessage, &[0x80000, 1]), Err(Errno::EINVAL));
    let mut payload = [0u8; 128];
    let len = syscall(ReceiveMessage, &[payload.as_mut_ptr() as usize, 128]).unwrap();
    if len > 0 {
        assert_eq!(syscall(Reply, &[payload.as_ptr() as usize, len]), Ok(len));
        assert_eq!(syscall(Reply, &[payload.as_ptr() as usize, len]), Err(Errno::EBUSY));
    }

    let message = b"Hello from Rust in D3OS EL0!\r\n";
    assert_eq!(syscall(ProcessId, &[message.as_ptr() as usize]), Err(Errno::EINVAL));
    let written = syscall(TerminalWriteOutput, &[message.as_ptr() as usize, message.len()]).unwrap();
    assert_eq!(written, message.len());
    syscall(ProcessExit, &[]).unwrap();
    unreachable!()
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { core::arch::asm!("brk #0", options(noreturn)) }
}
