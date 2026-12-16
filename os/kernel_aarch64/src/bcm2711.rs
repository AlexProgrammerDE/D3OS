//! Minimal drivers for the BCM2711 system on chip of the Raspberry Pi 4.

use core::fmt;
use core::ptr::{read_volatile, write_volatile};

/// Base address of the peripherals in the "low peripheral" address map, which the firmware uses by default.
const PERIPHERAL_BASE: usize = 0xFE00_0000;
pub const GPIO_BASE: usize = PERIPHERAL_BASE + 0x20_0000;
pub const UART0_BASE: usize = PERIPHERAL_BASE + 0x20_1000;

unsafe fn read(addr: usize) -> u32 {
    unsafe { read_volatile(addr as *const u32) }
}

unsafe fn write(addr: usize, value: u32) {
    unsafe { write_volatile(addr as *mut u32, value) }
}

mod gpio {
    pub const GPFSEL1: usize = super::GPIO_BASE + 0x04;
    pub const GPIO_PUP_PDN_CNTRL_REG0: usize = super::GPIO_BASE + 0xE4;
}

mod uart {
    pub const DR: usize = super::UART0_BASE;
    pub const FR: usize = super::UART0_BASE + 0x18;
    pub const IBRD: usize = super::UART0_BASE + 0x24;
    pub const FBRD: usize = super::UART0_BASE + 0x28;
    pub const LCRH: usize = super::UART0_BASE + 0x2C;
    pub const CR: usize = super::UART0_BASE + 0x30;
    pub const ICR: usize = super::UART0_BASE + 0x44;

    pub const FR_BUSY: u32 = 1 << 3;
    pub const FR_RXFE: u32 = 1 << 4;
    pub const FR_TXFF: u32 = 1 << 5;
    pub const LCRH_FEN: u32 = 1 << 4;
    pub const LCRH_WLEN_8: u32 = 0b11 << 5;
    pub const CR_UARTEN: u32 = 1 << 0;
    pub const CR_TXE: u32 = 1 << 8;
    pub const CR_RXE: u32 = 1 << 9;
}

/// The PL011 UART0, on GPIO14 (TXD, header pin 8) and GPIO15 (RXD, header pin 10).
///
/// Needs `enable_uart=1` and `dtoverlay=disable-bt` in config.txt on real hardware.
/// Otherwise, UART0 belongs to the Bluetooth chip.
pub struct Uart;

impl Uart {
    /// Sets up UART0 for 115200 baud, 8 data bits, no parity and 1 stop bit.
    ///
    /// Assumes the firmware's default UART clock of 48 MHz.
    pub fn init() -> Self {
        unsafe {
            // Disable the UART and wait for the current transmission to finish.
            write(uart::CR, 0);
            while read(uart::FR) & uart::FR_BUSY != 0 {}

            // Route GPIO14 and GPIO15 to UART0 (alternate function 0)...
            let mut fsel = read(gpio::GPFSEL1);
            fsel &= !((0b111 << 12) | (0b111 << 15));
            fsel |= (0b100 << 12) | (0b100 << 15);
            write(gpio::GPFSEL1, fsel);

            // ...without pull-up or pull-down resistors.
            let pull = read(gpio::GPIO_PUP_PDN_CNTRL_REG0) & !((0b11 << 28) | (0b11 << 30));
            write(gpio::GPIO_PUP_PDN_CNTRL_REG0, pull);

            // Baud rate divisor = 48 MHz / (16 * 115200) = 26.042, fraction = 0.042 * 64 ≈ 3.
            write(uart::ICR, 0x7FF);
            write(uart::IBRD, 26);
            write(uart::FBRD, 3);
            write(uart::LCRH, uart::LCRH_WLEN_8 | uart::LCRH_FEN);
            write(uart::CR, uart::CR_UARTEN | uart::CR_TXE | uart::CR_RXE);
        }

        Uart
    }

    /// Returns a handle to a UART that `init()` has already set up, e.g. for the panic handler.
    pub fn get() -> Self {
        Uart
    }

    /// Read the next byte without blocking. Report framing or FIFO errors
    /// so the shell can discard the entire affected command.
    pub fn read_byte(&mut self) -> Option<Result<u8, ()>> {
        unsafe {
            if read(uart::FR) & uart::FR_RXFE != 0 {
                return None;
            }
            let data = read(uart::DR);
            Some(if data & 0xf00 == 0 { Ok(data as u8) } else { Err(()) })
        }
    }

    pub fn write_byte(&mut self, byte: u8) {
        unsafe {
            while read(uart::FR) & uart::FR_TXFF != 0 {}
            write(uart::DR, byte as u32);
        }
    }
}

impl fmt::Write for Uart {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        crate::display::write(s);
        for byte in s.bytes() {
            if byte == b'\n' {
                self.write_byte(b'\r');
            }
            self.write_byte(byte);
        }
        Ok(())
    }
}

/// GIC-400 distributor and CPU interface for core 0.
pub mod gic {
    use super::{read, write};

    pub const DISTRIBUTOR: usize = 0xFF84_1000;
    pub const CPU: usize = 0xFF84_2000;
    pub const VIRTUAL_TIMER: u32 = 27;

    pub fn init() {
        unsafe {
            write(DISTRIBUTOR + 0x100, 1 << VIRTUAL_TIMER); // ISENABLER0
            write(CPU + 0x04, 0xff); // Accept all interrupt priorities.
            write(DISTRIBUTOR, 1);
            write(CPU, 1);
            core::arch::asm!("dsb sy", "isb", options(nostack));
        }
    }

    pub fn acknowledge() -> u32 {
        unsafe { read(CPU + 0x0c) }
    }

    pub fn end(ack: u32) {
        unsafe { write(CPU + 0x10, ack) }
    }
}

/// Read header levels without changing pin muxes. Only allow output on
/// selected general-purpose pins, leaving UART, JTAG and serial buses alone.
pub fn header(pin: usize, mode: usize) -> syscall::return_vals::SyscallResult {
    use syscall::return_vals::Errno;
    if !(2..=27).contains(&pin) || mode > 3 {
        return Err(Errno::EINVAL);
    }
    unsafe {
        if mode != 0 {
            if !matches!(pin, 5 | 6 | 12 | 13 | 16 | 26) {
                return Err(Errno::EACCES);
            }
            let reg = GPIO_BASE + 4 * (pin / 10);
            let shift = 3 * (pin % 10);
            let cfg = read(reg);
            if (cfg >> shift) & 7 > 1 {
                return Err(Errno::EBUSY);
            }
            // Set the output latch before enabling the output driver.
            if mode != 1 {
                write(GPIO_BASE + if mode == 3 { 0x1c } else { 0x28 }, 1 << pin);
            }
            write(reg, (cfg & !(7 << shift)) | (u32::from(mode != 1) << shift));
        }
        Ok(((read(GPIO_BASE + 0x34) >> pin) & 1) as usize)
    }
}
