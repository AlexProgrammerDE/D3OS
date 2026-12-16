//! Mirror the serial console on the firmware framebuffer when available.

use alloc::boxed::Box;
use bcm2711_hal::framebuffer::{Console, Depth, Framebuffer, FramebufferConfig};
use core::fmt::Write;
use spin::Mutex;

static SCREEN: Mutex<Option<Console<'static>>> = Mutex::new(None);

pub fn init() -> Option<(u32, u32)> {
    let fb = Framebuffer::new(FramebufferConfig::new(800, 600, Depth::Bpp32)).ok()?;
    let size = (fb.width(), fb.height());
    if size.0 < 320 || size.1 < 200 || fb.depth() != Depth::Bpp32 || size.0 > fb.pitch() / 4 || size.1 > fb.virtual_size().1 {
        return None;
    }
    // Only the boot CPU is running and no user address spaces exist yet.
    unsafe { crate::mmu::map_display(fb.address(), fb.size())? };
    let fg = fb.color(217, 240, 240);
    let bg = fb.color(11, 23, 38);
    let mut console = Console::new(Box::leak(Box::new(fb)), 1);
    console.set_colors(fg, bg);
    console.clear();
    *SCREEN.lock() = Some(console);
    Some(size)
}

pub fn write(text: &str) {
    // Panic output must reach UART even if drawing failed while holding the lock.
    if let Some(mut screen) = SCREEN.try_lock()
        && let Some(console) = screen.as_mut()
    {
        let _ = console.write_str(text);
    }
}
