//! Polled SDHCI single-block transfers on QEMU's raspi4b SD bus.
//! The caller serializes access during boot and in the single-core SVC handler.

use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};

pub const BASE: usize = 0xfe30_0000;
const BLOCK: usize = 0x04;
const ARG: usize = 0x08;
const CMD: usize = 0x0c;
const RESPONSE: usize = 0x10;
const DATA: usize = 0x20;
const STATE: usize = 0x24;
const POWER: usize = 0x28;
const CLOCK: usize = 0x2c;
const STATUS: usize = 0x30;
const ENABLE: usize = 0x34;
const INSERTED: u32 = 1 << 16;
const DONE: u32 = 1;
const TRANSFER: u32 = 2;
const CAN_WRITE: u32 = 1 << 4;
const CAN_READ: u32 = 1 << 5;
const ERRORS: u32 = 0xffff_8000;
const R1: u32 = 0x1a;
const R2: u32 = 0x09;
const R3: u32 = 0x02;

fn read(reg: usize) -> u32 {
    unsafe { read_volatile((BASE + reg) as *const u32) }
}

fn write(reg: usize, value: u32) {
    unsafe { write_volatile((BASE + reg) as *mut u32, value) }
}

fn counter() -> u64 {
    let ticks;
    unsafe { asm!("mrs {}, cntvct_el0", out(reg) ticks, options(nostack)) };
    ticks
}

fn wait(reg: usize, mask: u32, value: u32) -> Result<(), ()> {
    let frequency: u64;
    unsafe { asm!("mrs {}, cntfrq_el0", out(reg) frequency, options(nostack)) };
    let start = counter();
    while read(reg) & mask != value {
        if read(STATUS) & ERRORS != 0 || counter().wrapping_sub(start) > frequency / 2 {
            return Err(());
        }
    }
    Ok(())
}

fn event(flag: u32) -> Result<(), ()> {
    wait(STATUS, flag | ERRORS, flag)?;
    write(STATUS, flag);
    Ok(())
}

fn command(index: u32, arg: u32, flags: u32) -> Result<u32, ()> {
    wait(STATE, 3, 0)?;
    write(STATUS, u32::MAX);
    write(ARG, arg);
    write(CMD, index << 24 | flags << 16 | if index == 17 { 1 << 4 } else { 0 });
    event(DONE)?;
    Ok(read(RESPONSE))
}

#[derive(Clone, Copy)]
pub struct Card {
    block_addressed: bool,
}

impl Card {
    pub fn init() -> Result<Self, ()> {
        if read(STATE) & INSERTED == 0 {
            return Err(());
        }
        write(CLOCK, 1 << 24);
        wait(CLOCK, 1 << 24, 0)?;
        write(POWER, 0xf00);
        // Internal clock, slow identification rate, maximum data timeout.
        write(CLOCK, 0x000e_8001);
        wait(CLOCK, 2, 2)?;
        write(CLOCK, read(CLOCK) | 4);
        write(ENABLE, u32::MAX);
        command(0, 0, 0)?;
        if command(8, 0x1aa, R1)? & 0xfff != 0x1aa {
            return Err(());
        }
        let mut ocr = 0;
        for _ in 0..1000 {
            command(55, 0, R1)?;
            ocr = command(41, 0x40ff_8000, R3)?;
            if ocr & (1 << 31) != 0 {
                break;
            }
        }
        if ocr & (1 << 31) == 0 {
            return Err(());
        }
        command(2, 0, R2)?;
        let rca = command(3, 0, R1)? & 0xffff_0000;
        command(7, rca, R1 | 1)?;
        let block_addressed = ocr & (1 << 30) != 0;
        if !block_addressed {
            command(16, 512, R1)?;
        }
        Ok(Self { block_addressed })
    }

    pub fn transfer(self, sector: u32, buffer: &mut [u8; 512], store: bool) -> Result<(), ()> {
        let address = if self.block_addressed { sector } else { sector.checked_mul(512).ok_or(())? };
        write(BLOCK, 1 << 16 | 512);
        let response = command(if store { 24 } else { 17 }, address, R1 | 0x20)?;
        if response & 0xfdff_e008 != 0 {
            return Err(());
        }
        event(if store { CAN_WRITE } else { CAN_READ })?;
        for word in buffer.as_chunks_mut::<4>().0 {
            if store {
                write(DATA, u32::from_le_bytes(*word));
            } else {
                word.copy_from_slice(&read(DATA).to_le_bytes());
            }
        }
        event(TRANSFER)
    }
}

/// Adapt sector I/O to FAT's byte stream. Cache the last sector for small
/// metadata reads. Every write goes through to the card before returning.
pub struct Disk {
    card: Card,
    size: u64,
    position: u64,
    cached: Option<u32>,
    buffer: [u8; 512],
}

impl Disk {
    pub fn new(card: Card) -> Result<Self, ()> {
        let mut buffer = [0; 512];
        card.transfer(0, &mut buffer, false)?;
        // Only use a dedicated, unpartitioned FAT32 data image. Never
        // format a card or claim a firmware partition automatically.
        if &buffer[71..82] != b"D3OSDATA   " || buffer[510..] != [0x55, 0xaa] || buffer[11..13] != [0, 2] {
            return Err(());
        }
        let sectors = u32::from_le_bytes(buffer[32..36].try_into().unwrap());
        Ok(Self {
            card,
            size: u64::from(sectors) * 512,
            position: 0,
            cached: Some(0),
            buffer,
        })
    }

    fn sector(&mut self, len: usize) -> Result<core::ops::Range<usize>, ()> {
        if self.position >= self.size {
            return Err(());
        }
        let sector = (self.position / 512) as u32;
        if self.cached != Some(sector) {
            self.cached = None;
            self.card.transfer(sector, &mut self.buffer, false)?;
            self.cached = Some(sector);
        }
        let start = self.position as usize % 512;
        Ok(start..start + len.min(512 - start))
    }
}

impl fatfs::IoBase for Disk {
    type Error = ();
}

impl fatfs::Read for Disk {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, ()> {
        if self.position == self.size || buf.is_empty() {
            return Ok(0);
        }
        let range = self.sector(buf.len())?;
        let n = range.len();
        buf[..n].copy_from_slice(&self.buffer[range]);
        self.position += n as u64;
        Ok(n)
    }
}

impl fatfs::Write for Disk {
    fn write(&mut self, buf: &[u8]) -> Result<usize, ()> {
        if buf.is_empty() {
            return Ok(0);
        }
        let range = self.sector(buf.len())?;
        let n = range.len();
        self.buffer[range].copy_from_slice(&buf[..n]);
        let sector = self.cached.take().unwrap();
        self.card.transfer(sector, &mut self.buffer, true)?;
        self.cached = Some(sector);
        self.position += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> Result<(), ()> {
        Ok(())
    }
}

impl fatfs::Seek for Disk {
    fn seek(&mut self, pos: fatfs::SeekFrom) -> Result<u64, ()> {
        use fatfs::SeekFrom::*;
        self.position = match pos {
            Start(n) => Some(n),
            Current(n) => self.position.checked_add_signed(n),
            End(n) => self.size.checked_add_signed(n),
        }
        .filter(|&n| n <= self.size)
        .ok_or(())?;
        Ok(self.position)
    }
}
