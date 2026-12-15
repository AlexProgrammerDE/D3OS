//! Contiguous physical page allocation from identity-mapped RAM.

use crate::memory::{BLOCK, BLOCKS, MemoryMap, PAGE};
use linked_list_allocator::LockedHeap;
use spin::Mutex;

const WORDS_PER_BLOCK: usize = BLOCK / PAGE / 64;
static FREE: Mutex<[u64; BLOCKS * WORDS_PER_BLOCK]> = Mutex::new([0; BLOCKS * WORDS_PER_BLOCK]);

#[global_allocator]
static HEAP: LockedHeap = LockedHeap::empty();

pub struct Frames {
    first: usize,
    count: usize,
}

impl Frames {
    pub fn address(&self) -> usize {
        self.first * PAGE
    }
}

impl Drop for Frames {
    fn drop(&mut self) {
        let mut free = FREE.lock();
        for page in self.first..self.first + self.count {
            free[page / 64] |= 1 << (page % 64);
        }
    }
}

pub fn allocate(count: usize) -> Option<Frames> {
    if count == 0 {
        return None;
    }
    let mut free = FREE.lock();
    let mut run = 0;
    for (index, &word) in free.iter().enumerate() {
        if word == 0 {
            run = 0;
            continue;
        }
        for bit in 0..64 {
            if word & (1 << bit) == 0 {
                run = 0;
                continue;
            }
            run += 1;
            if run == count {
                let end = index * 64 + bit + 1;
                for page in end - count..end {
                    free[page / 64] &= !(1 << (page % 64));
                }
                return Some(Frames { first: end - count, count });
            }
        }
    }
    None
}

/// # Safety
/// Call once, after mapping all usable blocks as writable normal memory.
pub unsafe fn init(map: &MemoryMap) -> usize {
    {
        let mut free = FREE.lock();
        for block in map.blocks() {
            let start = block * WORDS_PER_BLOCK;
            free[start..start + WORDS_PER_BLOCK].fill(u64::MAX);
        }
    }

    const HEAP_SIZE: usize = 1024 * 1024;
    let frames = allocate(HEAP_SIZE / PAGE).expect("No space for kernel heap");
    let base = frames.address();
    // The global heap owns these pages for the lifetime of the kernel.
    core::mem::forget(frames);
    unsafe { HEAP.lock().init(base as *mut u8, HEAP_SIZE) };
    base
}

/// Check page reuse and a heap allocation that spans a page boundary
/// before starting interrupts or any other allocator clients.
pub fn verify() {
    let pair = allocate(2).expect("Cannot allocate two pages");
    let next = allocate(1).expect("Cannot allocate another page");
    let first = pair.address();
    assert!(!(first..first + 2 * PAGE).contains(&next.address()));
    drop(pair);
    assert_eq!(allocate(2).unwrap().address(), first);

    let free_bytes = HEAP.lock().free();
    let mut buffer = alloc::vec![0u8; PAGE + 1];
    buffer[PAGE] = 42;
    assert_eq!(core::hint::black_box(&buffer)[PAGE], 42);
    drop(buffer);
    assert_eq!(HEAP.lock().free(), free_bytes);
}
