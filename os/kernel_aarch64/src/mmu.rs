//! EL1 identity map for the boot kernel and the Raspberry Pi 4 peripherals.

use crate::bcm2711::{GPIO_BASE, UART0_BASE, gic};
use crate::memory::{BLOCK, MemoryMap, PAGE};
use core::arch::asm;

const TABLE_OR_PAGE: u64 = 0b11;
const BLOCK_ENTRY: u64 = 0b01;
const READ_ONLY: u64 = 1 << 7;
const INNER_SHAREABLE: u64 = 3 << 8;
const ACCESSED: u64 = 1 << 10;
const PXN: u64 = 1 << 53;
const UXN: u64 = 1 << 54;
const DEVICE: u64 = 1 << 2; // MAIR index 1

#[repr(align(4096))]
struct Table([u64; 512]);

// The boot code zeros these tables in .bss. Only the first and last GiB
// of the 32-bit address space need second-level tables.
static mut ROOT: Table = Table([0; 512]);
static mut LOW: Table = Table([0; 512]);
static mut HIGH: Table = Table([0; 512]);
static mut KERNEL: Table = Table([0; 512]);

unsafe extern "C" {
    static __text_start: u8;
    static __rodata_start: u8;
    static __data_start: u8;
    static __boot_stack_bottom: u8;
    static __boot_stack_top: u8;
}

/// # Safety
/// Call once on the boot core with the MMU, caches and interrupts off.
pub unsafe fn enable(map: &MemoryMap) {
    let text = &raw const __text_start as usize;
    let rodata = &raw const __rodata_start as usize;
    let data = &raw const __data_start as usize;
    let stack = &raw const __boot_stack_bottom as usize;
    let top = &raw const __boot_stack_top as usize;

    unsafe {
        ROOT.0[0] = &raw const LOW as u64 | TABLE_OR_PAGE;
        ROOT.0[3] = &raw const HIGH as u64 | TABLE_OR_PAGE;
        LOW.0[0] = &raw const KERNEL as u64 | TABLE_OR_PAGE;

        for addr in (text..top).step_by(PAGE) {
            if addr == stack - PAGE {
                continue;
            }
            let permissions = if addr < rodata {
                READ_ONLY
            } else if addr < data {
                READ_ONLY | PXN
            } else {
                PXN
            };
            KERNEL.0[addr / PAGE] = addr as u64 | TABLE_OR_PAGE | ACCESSED | INNER_SHAREABLE | UXN | permissions;
        }

        for block in map.blocks() {
            LOW.0[block] = (block * BLOCK) as u64 | BLOCK_ENTRY | ACCESSED | INNER_SHAREABLE | PXN | UXN;
        }

        if let Some(range) = &map.initrd {
            for block in range.start / BLOCK..range.end.div_ceil(BLOCK) {
                LOW.0[block] = (block * BLOCK) as u64 | BLOCK_ENTRY | ACCESSED | INNER_SHAREABLE | READ_ONLY | PXN | UXN;
            }
        }

        if map.pcie || map.genet {
            use crate::memory::DMA;
            LOW.0[DMA / BLOCK] = DMA as u64 | BLOCK_ENTRY | ACCESSED | INNER_SHAREABLE | PXN | UXN | (2 << 2);
        }
        if map.pcie {
            // Identity mapping for the PCIe outbound window at 24 GiB.
            ROOT.0[24] = bcm2711_hal::pcie::OUTBOUND_CPU | BLOCK_ENTRY | ACCESSED | DEVICE | PXN | UXN;
        }
        for addr in [
            0xfd50_0000, // PCIe root complex
            GPIO_BASE,
            0xfe00_b880, // VideoCore mailbox
            UART0_BASE,
            crate::sd::Host::Legacy as usize,
            crate::sd::Host::Emmc2 as usize,
            gic::DISTRIBUTOR,
            gic::CPU,
        ] {
            let base = addr & !(BLOCK - 1);
            HIGH.0[base / BLOCK % 512] = base as u64 | BLOCK_ENTRY | ACCESSED | DEVICE | PXN | UXN;
        }
    }

    unsafe { activate_kernel() };
    assert!(accessible(text, false) && !accessible(text, true));
    assert!(accessible(rodata, false) && !accessible(rodata, true));
    assert!(accessible(stack, true) && !accessible(stack - PAGE, false));
    assert!(!accessible(0, false));
}

/// # Safety
/// The boot CPU must have initialized the shared translation tables.
pub unsafe fn activate_kernel() {
    let root = &raw const ROOT as u64;
    // MAIR index 0 is normal write-back memory, index 1 is Device-nGnRnE.
    // Use 4 KiB pages, inner-shareable write-back walks and disable TTBR1.
    const MAIR: u64 = 0x44_00_ff; // Index 2 is normal non-cacheable DMA memory.
    const TCR: u64 = 28 | (1 << 32) | (1 << 8) | (1 << 10) | (3 << 12) | (32 << 16) | (1 << 23) | (2 << 30);
    const MMU_AND_CACHES: u64 = 1 | (1 << 2) | (1 << 12);
    let control: u64;
    unsafe {
        asm!(
            "dsb sy",
            "msr mair_el1, {mair}",
            "msr tcr_el1, {tcr}",
            "msr ttbr0_el1, {root}",
            "isb",
            "tlbi vmalle1",
            "ic iallu",
            "dsb sy",
            "isb",
            "mrs {control}, sctlr_el1",
            "orr {control}, {control}, {flags}",
            "msr sctlr_el1, {control}",
            "isb",
            "mrs {control}, sctlr_el1",
            mair = in(reg) MAIR, tcr = in(reg) TCR, root = in(reg) root,
            flags = in(reg) MMU_AND_CACHES, control = out(reg) control,
            options(nostack)
        );
    }

    assert_eq!(control & MMU_AND_CACHES, MMU_AND_CACHES);
}

// Ask the CPU to check the live translation without taking a data abort.
fn accessible(addr: usize, write: bool) -> bool {
    let result: u64;
    unsafe {
        if write {
            asm!("at s1e1w, {}", in(reg) addr, options(nostack));
        } else {
            asm!("at s1e1r, {}", in(reg) addr, options(nostack));
        }
        asm!("isb", "mrs {}, par_el1", out(reg) result, options(nostack));
    }
    result & 1 == 0
}

// One leaf table per process. Leave an unmapped page below the stack.
pub const USER_CODE: usize = 1 << 30;
pub const USER_TOP: usize = USER_CODE + BLOCK;
const STACK_PAGES: usize = 16;
pub const IMAGE_END: usize = USER_TOP - (STACK_PAGES + 1) * PAGE;
const EL0: u64 = 1 << 6;
const USER_PAGE: u64 = TABLE_OR_PAGE | ACCESSED | INNER_SHAREABLE | EL0 | PXN;

/// Query EL0 permissions in the active address space before accessing a
/// syscall buffer. Only the current core can change these mappings.
pub fn user_access(start: usize, len: usize, write: bool) -> bool {
    if !(USER_CODE..USER_TOP).contains(&start) || len > USER_TOP - start {
        return false;
    }
    (start / PAGE..(start + len).div_ceil(PAGE)).all(|page| {
        let result: u64;
        unsafe {
            if write {
                asm!("at s1e0w, {}", in(reg) page * PAGE, options(nostack));
            } else {
                asm!("at s1e0r, {}", in(reg) page * PAGE, options(nostack));
            }
            asm!("isb", "mrs {}, par_el1", out(reg) result, options(nostack));
        }
        result & 1 == 0
    })
}

pub struct AddressSpace {
    pages: crate::frames::Frames,
}

impl AddressSpace {
    pub fn new(program: &crate::loader::Program<'_>) -> Option<Self> {
        let count = 3 + STACK_PAGES + program.image_pages();
        let pages = crate::frames::allocate(count)?;
        let root = pages.address();
        let middle = root + PAGE;
        let leaf = middle + PAGE;
        let stack = leaf + PAGE;
        let image = stack + STACK_PAGES * PAGE;
        unsafe {
            // Zero the tables, stack, segment padding and BSS before copying file data.
            core::ptr::write_bytes(root as *mut u8, 0, count * PAGE);
            let table = &mut *(root as *mut Table);
            table.0[0] = ROOT.0[0];
            table.0[3] = ROOT.0[3];
            table.0[24] = ROOT.0[24];
            table.0[1] = middle as u64 | TABLE_OR_PAGE;
            (*(middle as *mut Table)).0[0] = leaf as u64 | TABLE_OR_PAGE;
            let entries = &mut *(leaf as *mut Table);
            for i in 0..STACK_PAGES {
                entries.0[512 - STACK_PAGES + i] = (stack + i * PAGE) as u64 | USER_PAGE | UXN;
            }
            for segment in program.segments() {
                let offset = segment.address - USER_CODE;
                core::ptr::copy_nonoverlapping(segment.data.as_ptr(), (image + offset) as *mut u8, segment.data.len());
                let mut flags = USER_PAGE;
                if !segment.writable {
                    flags |= READ_ONLY;
                }
                if !segment.executable {
                    flags |= UXN;
                }
                for i in offset / PAGE..(offset + segment.size).div_ceil(PAGE) {
                    entries.0[i] = (image + i * PAGE) as u64 | flags;
                }
            }
            // Publish the copied instructions before fetching via the EL0 alias.
            let ctr: usize;
            asm!("mrs {}, ctr_el0", out(reg) ctr, options(nostack));
            let line = 4 << ((ctr >> 16) & 15);
            for address in (image..root + count * PAGE).step_by(line) {
                asm!("dc cvau, {}", in(reg) address, options(nostack));
            }
            asm!("dsb ish", "ic iallu", "dsb ish", "isb", options(nostack));
        }
        Some(Self { pages })
    }
}

/// # Safety
/// Switch only on core 0 with IRQs masked. The new tables must stay alive
/// until the next switch. All contexts share the privileged kernel mappings.
pub unsafe fn activate(space: Option<&AddressSpace>) {
    let root = space.map_or(&raw const ROOT as usize, |space| space.pages.address());
    // All contexts use ASID zero. Discard old translations before returning.
    unsafe {
        asm!(
            "dsb ishst",
            "msr ttbr0_el1, {}",
            "isb",
            "tlbi vmalle1",
            "dsb ish",
            "isb",
            in(reg) root, options(nostack)
        );
    }
}

/// # Safety
/// Install the firmware allocation once on the boot CPU before scheduling.
/// Never replace mappings for kernel memory, the initrd or allocatable RAM.
pub unsafe fn map_display(base: usize, len: usize) -> Option<()> {
    let start = base / BLOCK;
    let end = base.checked_add(len)?.div_ceil(BLOCK);
    if start == 0 || end > 512 || start >= end {
        return None;
    }
    unsafe {
        if (start..end).any(|i| LOW.0[i] != 0) {
            return None;
        }
        for i in start..end {
            LOW.0[i] = (i * BLOCK) as u64 | BLOCK_ENTRY | ACCESSED | INNER_SHAREABLE | PXN | UXN;
        }
        asm!("dsb ishst", "tlbi vmalle1", "dsb ish", "isb", options(nostack));
    }
    Some(())
}

/// # Safety
/// Boot CPU only. Publish the BCM2711 spin-table entry before scheduling.
/// Keep page zero inaccessible after the three firmware stores.
pub unsafe fn release_cpus(entry: usize) {
    unsafe {
        KERNEL.0[0] = TABLE_OR_PAGE | ACCESSED | INNER_SHAREABLE | UXN | PXN;
        asm!("dsb sy", "isb", options(nostack));
        for address in [0xe0usize, 0xe8, 0xf0] {
            asm!("str {entry}, [{addr}]", "dc cvac, {addr}", entry = in(reg) entry, addr = in(reg) address, options(nostack));
        }
        asm!("dsb sy", options(nostack));
        KERNEL.0[0] = 0;
        asm!("dsb ishst", "tlbi vmalle1is", "dsb ish", "isb", "sev", options(nostack));
    }
}
