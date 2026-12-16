//! Polled SDHCI transfers on the legacy controller and BCM2711 EMMC2.
//! The caller serializes access during boot and in the single-core SVC handler.

use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Host {
    Legacy = 0xfe30_0000,
    Emmc2 = 0xfe34_0000,
}

impl Host {
    pub fn from_tree(tree: &fdt::Fdt<'_>) -> Option<Self> {
        for node in tree.all_nodes() {
            if node.compatible().is_some_and(|c| c.all().any(|id| id == "brcm,bcm2711-emmc2")) {
                let status = node.property("status").and_then(|p| p.as_str());
                return matches!(status, None | Some("okay" | "ok")).then_some(Self::Emmc2);
            }
        }
        // Never reset the legacy controller on a Pi with a disabled
        // or missing EMMC2 node. It can be wired to the wireless chip.
        if tree.find_node("/")?.compatible().is_some_and(|c| c.all().any(|id| id == "brcm,bcm2711")) {
            None
        } else {
            Some(Self::Legacy)
        }
    }
}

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

fn counter() -> u64 {
    let ticks;
    unsafe { asm!("mrs {}, cntvct_el0", out(reg) ticks, options(nostack)) };
    ticks
}

fn frequency() -> u64 {
    let hz;
    unsafe { asm!("mrs {}, cntfrq_el0", out(reg) hz, options(nostack)) };
    hz
}

fn delay_ms(ms: u64) {
    let start = counter();
    let ticks = frequency() * ms / 1000;
    while counter().wrapping_sub(start) < ticks {
        core::hint::spin_loop();
    }
}

impl Host {
    fn read(self, reg: usize) -> u32 {
        unsafe { read_volatile((self as usize + reg) as *const u32) }
    }

    fn write(self, reg: usize, value: u32) {
        unsafe { write_volatile((self as usize + reg) as *mut u32, value) }
    }

    fn wait(self, reg: usize, mask: u32, value: u32) -> Result<(), ()> {
        let timeout = frequency() / 2;
        let start = counter();
        while self.read(reg) & mask != value {
            if self.read(STATUS) & ERRORS != 0 || counter().wrapping_sub(start) > timeout {
                return Err(());
            }
        }
        Ok(())
    }

    fn event(self, flag: u32) -> Result<(), ()> {
        self.wait(STATUS, flag | ERRORS, flag)?;
        self.write(STATUS, flag);
        Ok(())
    }

    fn command(self, index: u32, arg: u32, flags: u32) -> Result<u32, ()> {
        self.wait(STATE, 3, 0)?;
        self.write(STATUS, u32::MAX);
        self.write(ARG, arg);
        self.write(CMD, index << 24 | flags << 16 | if index == 17 { 1 << 4 } else { 0 });
        self.event(DONE)?;
        Ok(self.read(RESPONSE))
    }

    fn clock(self, divider: u32) -> Result<(), ()> {
        // SDHCI v3 splits the ten-bit half-divisor between bits 15:8 and 7:6.
        self.write(CLOCK, self.read(CLOCK) & !4);
        let half = divider / 2;
        self.write(CLOCK, 0x000e_0001 | (half & 255) << 8 | (half >> 8) << 6);
        self.wait(CLOCK, 2, 2)?;
        self.write(CLOCK, self.read(CLOCK) | 4);
        Ok(())
    }

    fn capacity(self, rca: u32) -> Result<u64, ()> {
        self.command(9, rca, R2)?;
        // SDHCI strips the trailing CRC byte from the 136-bit R2 response.
        let mut csd = 0u128;
        for i in 0..4 {
            csd |= u128::from(self.read(RESPONSE + 4 * i)) << (8 + 32 * i);
        }
        let bits = |shift: u32, mask: u128| ((csd >> shift) & mask) as u64;
        match bits(126, 3) {
            0 => {
                let block_len = bits(80, 15);
                if !(9..=11).contains(&block_len) {
                    return Err(());
                }
                Ok((bits(62, 0xfff) + 1) << (bits(47, 7) + 2 + block_len - 9))
            }
            1 => Ok((bits(48, 0x3f_ffff) + 1) * 1024),
            _ => Err(()),
        }
    }
}

#[derive(Clone, Copy)]
struct Card {
    host: Host,
    sectors: u64,
    block_addressed: bool,
}

impl Card {
    fn init(host: Host) -> Result<Self, ()> {
        // The Pi 4 SD slot has no reliable card-detect signal (broken-cd).
        // On EMMC2 use the bounded command handshake to detect a card.
        if host == Host::Legacy && host.read(STATE) & INSERTED == 0 {
            return Err(());
        }
        host.write(CLOCK, 1 << 24);
        host.wait(CLOCK, 1 << 24, 0)?;
        host.write(POWER, 0xf00);
        host.clock(1024)?;
        // Supply at least 74 clocks before CMD0 after power-up.
        delay_ms(3);
        host.write(ENABLE, u32::MAX);
        host.command(0, 0, 0)?;
        if host.command(8, 0x1aa, R1)? & 0xfff != 0x1aa {
            return Err(());
        }
        let mut ocr = 0;
        let start = counter();
        while counter().wrapping_sub(start) < frequency() * 2 {
            host.command(55, 0, R1)?;
            ocr = host.command(41, 0x40ff_8000, R3)?;
            if ocr & (1 << 31) != 0 {
                break;
            }
            delay_ms(2);
        }
        if ocr & (1 << 31) == 0 {
            return Err(());
        }
        host.command(2, 0, R2)?;
        let rca = host.command(3, 0, R1)? & 0xffff_0000;
        let sectors = host.capacity(rca)?;
        host.command(7, rca, R1 | 1)?;
        host.wait(STATE, 3, 0)?;
        host.clock(32)?;
        let block_addressed = ocr & (1 << 30) != 0;
        if !block_addressed {
            host.command(16, 512, R1)?;
        }
        Ok(Self {
            host,
            sectors,
            block_addressed,
        })
    }

    fn transfer(self, sector: u32, buffer: &mut [u8; 512], store: bool) -> Result<(), ()> {
        if u64::from(sector) >= self.sectors {
            return Err(());
        }
        let host = self.host;
        let address = if self.block_addressed { sector } else { sector.checked_mul(512).ok_or(())? };
        host.write(BLOCK, 1 << 16 | 512);
        let response = host.command(if store { 24 } else { 17 }, address, R1 | 0x20)?;
        if response & 0xfdff_e008 != 0 {
            return Err(());
        }
        host.event(if store { CAN_WRITE } else { CAN_READ })?;
        for word in buffer.as_chunks_mut::<4>().0 {
            if store {
                host.write(DATA, u32::from_le_bytes(*word));
            } else {
                word.copy_from_slice(&host.read(DATA).to_le_bytes());
            }
        }
        host.event(TRANSFER)
    }
}

#[derive(Clone, Copy)]
enum Medium {
    Sd(Card),
    Usb,
}
impl Medium {
    fn transfer(self, sector: u32, buffer: &mut [u8; 512], store: bool) -> Result<(), ()> {
        match self {
            Self::Sd(card) => card.transfer(sector, buffer, store),
            Self::Usb => crate::usb::transfer(sector, buffer, store),
        }
    }
}

/// A validated sector window. All FAT offsets are relative to its start.
#[derive(Clone, Copy)]
pub struct Partition {
    card: Medium,
    pub start: u32,
    sectors: u32,
}

fn le32(field: &[u8]) -> u32 {
    u32::from_le_bytes(field.try_into().unwrap())
}

fn data_sectors(boot: &[u8; 512]) -> Option<u32> {
    if boot[510..] != [0x55, 0xaa] || boot[11..13] != [0, 2] || &boot[71..82] != b"D3OSDATA   " {
        return None;
    }
    let sectors = le32(&boot[32..36]);
    (sectors != 0).then_some(sectors)
}

impl Partition {
    pub fn discover(host: Host) -> Result<Self, ()> {
        let card = Card::init(host)?;
        Self::scan(Medium::Sd(card), card.sectors)
    }

    pub fn usb() -> Result<Self, ()> {
        Self::scan(Medium::Usb, crate::usb::capacity().ok_or(())?)
    }

    fn scan(card: Medium, capacity: u64) -> Result<Self, ()> {
        let mut mbr = [0; 512];
        card.transfer(0, &mut mbr, false)?;
        if mbr[510..] != [0x55, 0xaa] {
            return Err(());
        }
        let entries = mbr[446..510].as_chunks::<16>().0;
        if entries.iter().all(|e| e[4] == 0) {
            // Preserve the original unpartitioned QEMU image format.
            let sectors = data_sectors(&mbr).ok_or(())?;
            if u64::from(sectors) > capacity {
                return Err(());
            }
            return Ok(Self { card, start: 0, sectors });
        }

        // Check the whole table before allowing any file system writes.
        // Do not guess between overlapping, protective or ambiguous entries.
        let mut ranges = [0..0, 0..0, 0..0, 0..0];
        let mut selected = None;
        for (i, entry) in entries.iter().enumerate() {
            if entry[4] == 0 {
                continue;
            }
            let start = le32(&entry[8..12]);
            let count = le32(&entry[12..16]);
            let end = u64::from(start) + u64::from(count);
            if start == 0 || count == 0 || end > capacity || !matches!(entry[0], 0 | 0x80) || entry[4] == 0xee {
                return Err(());
            }
            if ranges[..i].iter().any(|r| r.start < end && u64::from(start) < r.end) {
                return Err(());
            }
            ranges[i] = u64::from(start)..end;
            if entry[0] != 0 || !matches!(entry[4], 0x0b | 0x0c) {
                continue;
            }
            let mut boot = [0; 512];
            card.transfer(start, &mut boot, false)?;
            if let Some(sectors) = data_sectors(&boot) {
                if sectors > count || selected.is_some() {
                    return Err(());
                }
                selected = Some(Self { card, start, sectors });
            }
        }
        selected.ok_or(())
    }

    fn transfer(self, sector: u32, buffer: &mut [u8; 512], store: bool) -> Result<(), ()> {
        if sector >= self.sectors {
            return Err(());
        }
        self.card.transfer(self.start.checked_add(sector).ok_or(())?, buffer, store)
    }
}

/// Adapt sector I/O to FAT's byte stream. Cache the last sector for small
/// metadata reads. Every write goes through to the card before returning.
pub struct Disk {
    partition: Partition,
    size: u64,
    position: u64,
    cached: Option<u32>,
    buffer: [u8; 512],
}

impl Disk {
    pub fn new(partition: Partition) -> Self {
        Self {
            partition,
            size: u64::from(partition.sectors) * 512,
            position: 0,
            cached: None,
            buffer: [0; 512],
        }
    }

    fn sector(&mut self, len: usize) -> Result<core::ops::Range<usize>, ()> {
        if self.position >= self.size {
            return Err(());
        }
        let sector = (self.position / 512) as u32;
        if self.cached != Some(sector) {
            self.cached = None;
            self.partition.transfer(sector, &mut self.buffer, false)?;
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
        self.partition.transfer(sector, &mut self.buffer, true)?;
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
