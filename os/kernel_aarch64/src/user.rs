//! EL0 uses SVC #0 with the D3OS call number in x8 and the result in x0.

use crate::bcm2711::Uart;
use crate::exceptions::ExceptionFrame;
use crate::mmu::user_access;
use crate::{WORKERS, loader, scheduler, timer, vfs};
use alloc::string::String;
use core::fmt::Write;
use core::sync::atomic::Ordering::Relaxed;
use naming::shared_types::RawDirent;
use syscall::SystemCall;
use syscall::return_vals::Errno;
use syscall::return_vals::{SyscallResult, convert_syscall_result_to_ret_code};

fn path_call(call: u64, address: usize, flags: usize) -> SyscallResult {
    // Path calls take a NUL-terminated string. Stop at the terminator even if
    // the next page is unmapped.
    let mut path = [0u8; 256];
    for i in 0..path.len() {
        let ptr = address.checked_add(i).ok_or(Errno::EINVAL)?;
        if !user_access(ptr, 1, false) {
            return Err(Errno::EINVAL);
        }
        let byte = unsafe { (ptr as *const u8).read() };
        if byte == 0 {
            let name = core::str::from_utf8(&path[..i]).map_err(|_| Errno::EBADSTR)?;
            return match call {
                n if n == SystemCall::MkDir as u64 => vfs::create(name, true),
                n if n == SystemCall::Touch as u64 => vfs::create(name, false),
                n if n == SystemCall::Unlink as u64 => vfs::remove(name),
                _ => scheduler::with_files(|files| files.open(name, flags)),
            };
        }
        path[i] = byte;
    }
    Err(Errno::EBADSTR)
}

fn read(fd: usize, address: usize, len: usize) -> SyscallResult {
    if len == 0 || !user_access(address, len, true) {
        return Err(Errno::EINVAL);
    }
    let output = unsafe { core::slice::from_raw_parts_mut(address as *mut u8, len) };
    scheduler::with_files(|files| files.read(fd, output))
}

fn write_file(fd: usize, address: usize, len: usize) -> SyscallResult {
    if len == 0 || !user_access(address, len, false) {
        return Err(Errno::EINVAL);
    }
    let input = unsafe { core::slice::from_raw_parts(address as *const u8, len) };
    scheduler::with_files(|files| files.write(fd, input))
}

fn readdir(fd: usize, address: usize, len: usize) -> SyscallResult {
    if len < size_of::<RawDirent>() || !user_access(address, size_of::<RawDirent>(), true) {
        return Err(Errno::EINVAL);
    }
    let Some(entry) = scheduler::with_files(|files| files.readdir(fd))? else {
        return Ok(0);
    };
    unsafe { (address as *mut RawDirent).write_unaligned(entry) };
    Ok(1)
}

fn resolve(address: usize, length: usize) -> SyscallResult {
    if !(1..=128).contains(&length) || !user_access(address, length, false) {
        return Err(Errno::EINVAL);
    }
    let bytes = unsafe { core::slice::from_raw_parts(address as *const u8, length) };
    crate::network::resolve(core::str::from_utf8(bytes).map_err(|_| Errno::EBADSTR)?)
}

fn message(address: usize, len: usize) -> Result<alloc::vec::Vec<u8>, Errno> {
    if len == 0 {
        return Ok(alloc::vec::Vec::new());
    }
    if len > 128 || !user_access(address, len, false) {
        return Err(Errno::EINVAL);
    }
    Ok(unsafe { core::slice::from_raw_parts(address as *const u8, len) }.to_vec())
}

fn receive(address: usize, len: usize) -> SyscallResult {
    if len == 0 || len > 128 || !user_access(address, len, true) {
        return Err(Errno::EINVAL);
    }
    scheduler::receive(unsafe { core::slice::from_raw_parts_mut(address as *mut u8, len) })
}

fn execute(address: usize, length: usize, argument: usize, len: usize) -> SyscallResult {
    if !(1..=128).contains(&length) || !user_access(address, length, false) {
        return Err(Errno::EINVAL);
    }
    let bytes = unsafe { core::slice::from_raw_parts(address as *const u8, length) };
    let name = core::str::from_utf8(bytes).map_err(|_| Errno::EBADSTR)?;
    if name.contains(['/', '\0']) {
        return Err(Errno::EINVAL);
    }
    let bytes = vfs::binary(name)?;
    let program = loader::Program::parse(bytes).map_err(|_| Errno::EINVAL)?;
    scheduler::spawn(&program, name, &message(argument, len)?)
}

fn report(call: u64, address: usize, capacity: usize) -> SyscallResult {
    if capacity > 4096 || !user_access(address, capacity, true) {
        return Err(Errno::EINVAL);
    }
    let mut text = String::new();
    if call == SystemCall::WorkerStatus as u64 {
        let _ = writeln!(text, "Timer tick: {}", timer::ticks());
        for (index, progress) in WORKERS.iter().enumerate() {
            let _ = writeln!(
                text,
                "Thread {}: {} runs, last tick {}",
                index + 1,
                progress.runs.load(Relaxed),
                progress.tick.load(Relaxed)
            );
        }
    } else if call == SystemCall::CoreStatus as u64 {
        text = crate::smp::check();
    } else if call == SystemCall::GetIpAddresses as u64 {
        text = crate::network::status();
    } else if call == SystemCall::UsbStatus as u64 {
        text = crate::usb::status();
    } else if call == SystemCall::BoardStatus as u64 {
        use bcm2711_hal::mailbox;
        let rev = mailbox::board_revision().map_err(|_| Errno::ENOTSUP)?;
        let _ = writeln!(text, "{} revision {:#x}", rev.board_name(), rev.0);
        if let Some(size) = rev.memory_mib() {
            let _ = writeln!(text, "Installed RAM: {size} MiB");
        }
        if let Ok(firmware) = mailbox::firmware_revision() {
            let _ = writeln!(text, "Firmware: {firmware:#x}");
        }
    } else {
        text = scheduler::status();
    }
    if text.len() > capacity {
        return Err(Errno::EINVAL);
    }
    unsafe { core::ptr::copy_nonoverlapping(text.as_ptr(), address as *mut u8, text.len()) };
    Ok(text.len())
}

fn process_id(destination: usize) -> isize {
    // ProcessId writes a u128 into the caller's writable memory.
    if !user_access(destination, size_of::<u128>(), true) {
        return Errno::EINVAL as isize;
    }
    unsafe { (destination as *mut u128).write_unaligned(scheduler::process_id() as u128) };
    0
}

fn write(address: usize, length: usize) -> isize {
    if !user_access(address, length, false) {
        return Errno::EINVAL as isize;
    }
    // The caller is suspended and its page tables stay active until return.
    let bytes = unsafe { core::slice::from_raw_parts(address as *const u8, length) };
    let mut uart = Uart::get();
    if let Ok(text) = core::str::from_utf8(bytes) {
        crate::display::write(text);
    }
    for &byte in bytes {
        uart.write_byte(byte);
    }
    length as isize
}

#[unsafe(no_mangle)]
extern "C" fn handle_user_sync(frame: &mut ExceptionFrame, esr: u64) -> usize {
    if esr >> 26 != 0x15 || esr & 0xffff != 0 {
        let _ = writeln!(Uart::get(), "EL0 fault in process {}: ESR={esr:#x}", scheduler::process_id());
        return scheduler::exit();
    }
    let [a, b, c] = [frame.x[0] as usize, frame.x[1] as usize, frame.x[2] as usize];
    let result = match frame.x[8] {
        n if n == SystemCall::TerminalReadInput as u64 => {
            crate::network::poll();
            // Raw mode. Yield the current slice if the UART FIFO is empty.
            if c != 2 || b == 0 || !user_access(a, 1, true) {
                Errno::EINVAL as isize
            } else {
                let byte = Uart::get().read_byte().or_else(|| crate::usb::input().map(Ok));
                crate::display::update();
                match byte {
                    Some(Ok(byte)) => {
                        unsafe { (a as *mut u8).write(byte) };
                        1
                    }
                    Some(Err(())) => Errno::EBADSTR as isize,
                    None => {
                        frame.x[0] = Errno::EAGAIN as u64;
                        return scheduler::switch(frame as *mut ExceptionFrame as usize);
                    }
                }
            }
        }
        n if n == SystemCall::ProcessExecuteBinary as u64 => convert_syscall_result_to_ret_code(execute(a, b, c, frame.x[3] as usize)),
        n if n == SystemCall::ThreadJoin as u64 => return scheduler::join(frame, a),
        n if n == SystemCall::Open as u64 || n == SystemCall::MkDir as u64 || n == SystemCall::Touch as u64 || n == SystemCall::Unlink as u64 => {
            convert_syscall_result_to_ret_code(path_call(n, a, b))
        }
        n if n == SystemCall::Read as u64 => convert_syscall_result_to_ret_code(read(a, b, c)),
        n if n == SystemCall::Readdir as u64 => convert_syscall_result_to_ret_code(readdir(a, b, c)),
        n if n == SystemCall::Close as u64 => convert_syscall_result_to_ret_code(scheduler::with_files(|files| files.close(a))),
        n if n == SystemCall::Write as u64 => convert_syscall_result_to_ret_code(write_file(a, b, c)),
        n if n == SystemCall::Seek as u64 => convert_syscall_result_to_ret_code(scheduler::with_files(|files| files.seek(a, b as isize, c))),
        n if n == SystemCall::WorkerStatus as u64 || n == SystemCall::ProcessStatus as u64 => convert_syscall_result_to_ret_code(report(n, a, b)),
        n if n == SystemCall::BoardStatus as u64 => convert_syscall_result_to_ret_code(report(n, a, b)),
        n if n == SystemCall::UsbStatus as u64 => convert_syscall_result_to_ret_code(report(n, a, b)),
        n if n == SystemCall::GetIpAddresses as u64 => convert_syscall_result_to_ret_code(report(n, a, b)),
        n if n == SystemCall::Resolve as u64 => convert_syscall_result_to_ret_code(resolve(a, b)),
        n if n == SystemCall::NetworkTest as u64 => convert_syscall_result_to_ret_code(crate::network::loopback()),
        n if n == SystemCall::RemoteDiagnostics as u64 => convert_syscall_result_to_ret_code(crate::network::remote(a)),
        n if n == SystemCall::CoreStatus as u64 => convert_syscall_result_to_ret_code(report(n, a, b)),
        n if n == SystemCall::ReceiveMessage as u64 => convert_syscall_result_to_ret_code(receive(a, b)),
        n if n == SystemCall::Reply as u64 => convert_syscall_result_to_ret_code(message(a, b).and_then(|bytes| scheduler::reply(&bytes))),
        n if n == SystemCall::ProcessCount as u64 => scheduler::count() as isize,
        n if n == SystemCall::Desktop as u64 => convert_syscall_result_to_ret_code(crate::display::show(a)),
        n if n == SystemCall::Gpio as u64 => convert_syscall_result_to_ret_code(crate::bcm2711::header(a, b)),
        n if n == SystemCall::ProcessId as u64 => process_id(a),
        n if n == SystemCall::GetSystemTime as u64 => (timer::ticks() * 1000 / timer::HZ) as isize,
        n if n == SystemCall::TerminalWriteOutput as u64 => write(a, b),
        n if n == SystemCall::ProcessExit as u64 => {
            let _ = writeln!(Uart::get(), "EL0 process {} exited", scheduler::process_id());
            return scheduler::exit();
        }
        _ => Errno::ENOTSUP as isize,
    };
    frame.x[0] = result as u64;
    frame as *mut ExceptionFrame as usize
}
