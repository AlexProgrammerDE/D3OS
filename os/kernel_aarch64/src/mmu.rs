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
    let root = &raw const ROOT as u64;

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

        for addr in [GPIO_BASE, UART0_BASE, gic::DISTRIBUTOR, gic::CPU] {
            let base = addr & !(BLOCK - 1);
            HIGH.0[base / BLOCK % 512] = base as u64 | BLOCK_ENTRY | ACCESSED | DEVICE | PXN | UXN;
        }
    }

    // MAIR index 0 is normal write-back memory, index 1 is Device-nGnRnE.
    // Use 4 KiB pages, inner-shareable write-back walks and disable TTBR1.
    const MAIR: u64 = 0xff;
    const TCR: u64 = 32 | (1 << 8) | (1 << 10) | (3 << 12) | (32 << 16) | (1 << 23) | (2 << 30);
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
    assert!(accessible(text, false) && !accessible(text, true));
    assert!(accessible(rodata, false) && !accessible(rodata, true));
    assert!(accessible(stack, true) && !accessible(stack - PAGE, false));
    assert!(!accessible(0, false));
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

// Root slot 1 is private to each process. Keep a guard page between the
// shared read-only program and the private, non-executable stack.
pub const USER_CODE: usize = 1 << 30;
pub const USER_TOP: usize = USER_CODE + 3 * PAGE;
const EL0: u64 = 1 << 6;

unsafe extern "C" {
    static __user_start: u8;
}

pub struct AddressSpace {
    pages: crate::frames::Frames,
}

impl AddressSpace {
    pub fn new() -> Self {
        // Three translation tables and a stack. Clear all four pages before
        // making them visible to the hardware or to a user process.
        let pages = crate::frames::allocate(4).expect("Cannot allocate EL0 address space");
        let root = pages.address();
        let middle = root + PAGE;
        let leaf = middle + PAGE;
        let stack = leaf + PAGE;
        let flags = TABLE_OR_PAGE | ACCESSED | INNER_SHAREABLE | EL0 | PXN;
        unsafe {
            core::ptr::write_bytes(root as *mut u8, 0, 4 * PAGE);
            let table = &mut *(root as *mut Table);
            table.0[0] = ROOT.0[0];
            table.0[3] = ROOT.0[3];
            table.0[1] = middle as u64 | TABLE_OR_PAGE;
            (*(middle as *mut Table)).0[0] = leaf as u64 | TABLE_OR_PAGE;
            let entries = &mut *(leaf as *mut Table);
            entries.0[0] = &raw const __user_start as u64 | flags | READ_ONLY;
            entries.0[2] = stack as u64 | flags | UXN;
        }
        Self { pages }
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
