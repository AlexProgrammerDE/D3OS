/* ╔═════════════════════════════════════════════════════════════════════════╗
   ║ Module: lib                                                             ║
   ╟─────────────────────────────────────────────────────────────────────────╢
   ║ Descr.: Syscall interface in user mode.                                 ║
   ╟─────────────────────────────────────────────────────────────────────────╢
   ║ Author: Fabian Ruhland, Michael Schoettner, 26.12.2025, HHU             ║
   ╚═════════════════════════════════════════════════════════════════════════╝
*/
#![no_std]
#![feature(variant_count)]

use core::mem;
use crate::return_vals::SyscallResult;

pub mod return_vals;

/// Enum with all known system calls
#[repr(u16)] // Cannot use full size of rax, because ax is needed to set up fs/gs in syscall_handler()
#[allow(dead_code)]
pub enum SystemCall {
    TerminalReadInput = 0,
    TerminalWriteInput,
    TerminalCheckInputState,
    TerminalWriteOutput,
    TerminalReadOutput,
    MapMemory,
    MapFrameBuffer,
    ProcessExecuteBinary,
    ProcessId,
    ProcessExit,
    ProcessCount,
    ProcessStatus,
    ThreadCreate,
    ThreadId,
    ThreadSwitch,
    ThreadSleep,
    ThreadJoin,
    ThreadExit,
    ThreadKill,
    ThreadCount,
    CoreId,
    GetSystemTime,
    GetDate,
    SetDate,
    Open,
    Read,
    Write,
    Seek,
    Close,
    MkDir,
    Touch,
    Readdir,
    Cwd,
    Cd,
    SockOpen,
    SockBind,
    SockAccept,
    SockConnect,
    SockSend,
    SockCanSend,
    SockReceive,
    SockCanReceive,
    SockClose,
    GetIpAddresses,
    Mkfifo,
    WriteGraphic,
    GetGraphicResolution,
    MouseRead,
    KeyboardRead,
    MapSystemInfo,
    Log,
    ShmOpen,
    ShmAttach,
    ShmDetach,
    ShmUnlink,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    InitrdList, // Reserved for the original Pi shell. New shells use Readdir.
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    WorkerStatus,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    Unlink,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    Gpio,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    Desktop,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    Reply,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    ReceiveMessage,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    CoreStatus,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    RemoteDiagnostics,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    NetworkTest,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    Resolve,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    UsbStatus,
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    BoardStatus,
}

pub const NUM_SYSCALLS: usize = mem::variant_count::<SystemCall>() as usize;

///
/// Description:
///    Pass up to six arguments in the registers for the target architecture.
///
/// Return: Result \
///    success >= 0 \
///    error, codes defined in consts.rs
#[cfg(all(feature = "userspace", any(target_arch = "x86_64", all(target_arch = "aarch64", target_os = "none"))))]
pub fn syscall(call: SystemCall, args: &[usize]) -> SyscallResult {
    use core::arch::asm;
    use return_vals::convert_ret_code_to_syscall_result;

    let ret_code: isize;

    if args.len() > 6 {
        panic!("System calls with more than 6 params are not supported.");
    }

    let a0 = *args.first().unwrap_or(&0usize);
    let a1 = *args.get(1).unwrap_or(&0usize);
    let a2 = *args.get(2).unwrap_or(&0usize);
    let a3 = *args.get(3).unwrap_or(&0usize);
    let a4 = *args.get(4).unwrap_or(&0usize);
    let a5 = *args.get(5).unwrap_or(&0usize);

    #[cfg(target_arch = "x86_64")]
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") call as i64 => ret_code,
            in("rdi") a0,
            in("rsi") a1,
            in("rdx") a2,
            in("r10") a3,
            in("r8") a4,
            in("r9") a5,
            lateout("rcx") _,
            lateout("r11") _,
            clobber_abi("system"));
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        asm!(
            "svc #0",
            in("x8") call as usize,
            inlateout("x0") a0 => ret_code,
            in("x1") a1,
            in("x2") a2,
            in("x3") a3,
            in("x4") a4,
            in("x5") a5,
            options(nostack)
        );
    }

    convert_ret_code_to_syscall_result(ret_code)
}

/// Only needed to run tests on non-x86_64 architectures (e.g. Apple Silicon).
#[cfg(not(all(feature = "userspace", any(target_arch = "x86_64", all(target_arch = "aarch64", target_os = "none")))))]
pub fn syscall(_call: SystemCall, _args: &[usize]) -> SyscallResult {
    use crate::return_vals::Errno;

    Err(Errno::ENOTSUP)
}