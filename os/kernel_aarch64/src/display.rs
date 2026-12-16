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
    if ACTIVE.load(Relaxed) != 0 {
        return;
    }
    // Panic output must reach UART even if drawing failed while holding the lock.
    if let Some(mut screen) = SCREEN.try_lock()
        && let Some(console) = screen.as_mut()
    {
        let _ = console.write_str(text);
    }
}

use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use syscall::return_vals::{Errno, SyscallResult};

static ACTIVE: AtomicUsize = AtomicUsize::new(0);
struct Pointer {
    x: i32,
    y: i32,
    last: (i32, i32, u8),
    second: u64,
    under: [[u32; 8]; 15],
}
static POINTER: Mutex<Pointer> = Mutex::new(Pointer {
    x: 400,
    y: 300,
    last: (0, 0, 0),
    second: u64::MAX,
    under: [[0; 8]; 15],
});

pub fn show(page: usize) -> SyscallResult {
    let mut screen = SCREEN.lock();
    let console = screen.as_mut().ok_or(Errno::ENOTSUP)?;
    let fb = console.framebuffer();
    if page > 3 || fb.width() < 800 || fb.height() < 600 {
        return Err(Errno::EINVAL);
    }
    ACTIVE.store(page, Relaxed);
    if page == 0 {
        console.clear();
    } else {
        let mut p = POINTER.lock();
        p.last = crate::usb::pointer().unwrap_or_default();
        p.second = crate::timer::ticks() / crate::timer::HZ;
        draw(fb, page, true);
        p.paint(fb);
    }
    Ok(page)
}

// Poll from the shell's input syscall so neither drawing nor network queries
// run in an interrupt handler. A click selects a tab or closes the desktop.
pub fn update() {
    let mut page = ACTIVE.load(Relaxed);
    if page == 0 {
        return;
    }
    let mut screen = SCREEN.lock();
    let Some(console) = screen.as_mut() else { return };
    let mut p = POINTER.lock();
    let pos = crate::usb::pointer().unwrap_or_default();
    let now = crate::timer::ticks() / crate::timer::HZ;
    if pos == p.last && now == p.second {
        return;
    }
    p.erase(console.framebuffer());
    let refresh = now != p.second;
    p.second = now;
    p.x = (p.x + pos.0.saturating_sub(p.last.0).clamp(-800, 800)).clamp(0, 799);
    p.y = (p.y + pos.1.saturating_sub(p.last.1).clamp(-600, 600)).clamp(0, 599);
    let click = pos.2 & 1 != 0 && p.last.2 & 1 == 0;
    p.last = pos;
    if click && (84..132).contains(&p.y) && (28..772).contains(&p.x) {
        page = ((p.x - 28) / 186 + 1) as usize;
        if page == 4 {
            ACTIVE.store(0, Relaxed);
            console.clear();
            let _ = console.write_str("d3os> ");
            return;
        }
        ACTIVE.store(page, Relaxed);
    }
    if click || refresh {
        draw(console.framebuffer(), page, click);
    }
    p.paint(console.framebuffer());
}

fn label(fb: &mut Framebuffer, x: u32, y: u32, scale: u32, fg: u32, bg: u32, text: &str) {
    let mut text_layer = Console::new(fb, scale);
    text_layer.set_colors(fg, bg);
    text_layer.set_cursor(x / (6 * scale), y / (8 * scale));
    let _ = text_layer.write_str(text);
}

impl Pointer {
    fn erase(&self, fb: &mut Framebuffer) {
        if crate::usb::pointer().is_none() {
            return;
        }
        for (dy, row) in self.under.iter().enumerate() {
            for (dx, &color) in row.iter().take(1 + dy / 2).enumerate() {
                fb.set_pixel(self.x as u32 + dx as u32, self.y as u32 + dy as u32, color);
            }
        }
        fb.flush_rect(self.x as u32, self.y as u32, 8, 15);
    }
    fn paint(&mut self, fb: &mut Framebuffer) {
        if crate::usb::pointer().is_none() {
            return;
        }
        let ink = fb.color(255, 255, 255);
        for (dy, row) in self.under.iter_mut().enumerate() {
            for (dx, color) in row.iter_mut().take(1 + dy / 2).enumerate() {
                let (x, y) = (self.x as u32 + dx as u32, self.y as u32 + dy as u32);
                *color = fb.pixel(x, y).unwrap_or(0);
                fb.set_pixel(x, y, ink);
            }
        }
        fb.flush_rect(self.x as u32, self.y as u32, 8, 15);
    }
}

fn draw(fb: &mut Framebuffer, page: usize, full: bool) {
    let base = fb.color(10, 20, 33);
    let panel = fb.color(23, 39, 58);
    let ink = fb.color(231, 241, 247);
    let accent = fb.color(83, 224, 190);
    let muted = fb.color(158, 183, 207);
    let (heading, content) = match page {
        1 => (
            "System overview",
            alloc::format!(
                "CPUs online   {}\nTimer ticks   {}\nProcesses     {}\n\nHDMI          {} x {}\nUART          115200 baud",
                crate::smp::online(),
                crate::timer::ticks(),
                crate::scheduler::count(),
                fb.width(),
                fb.height()
            ),
        ),
        2 => ("User processes", crate::scheduler::status()),
        _ => ("Ethernet", crate::network::status()),
    };
    if full {
        fb.fill(base);
        for i in 0..3 {
            fb.fill_rect(30 + i * 10, 48 - i * 8, 6, 12 + i * 8, accent);
        }
        label(fb, 72, 32, 2, ink, base, "D3OS  /  Raspberry Pi 4B");
        for (index, title) in ["System", "Processes", "Network", "Console"].iter().enumerate() {
            let x = 28 + 186 * index as u32;
            let (bg, fg) = if index + 1 == page { (accent, base) } else { (panel, ink) };
            fb.fill_rect(x, 84, 182, 48, bg);
            label(fb, x + 26, 96, 2, fg, bg, title);
        }
        fb.fill_rect(28, 156, 740, 354, panel);
        label(fb, 60, 192, 3, ink, panel, heading);
        fb.fill_rect(60, 234, 674, 2, accent);
        label(fb, 36, 544, 2, muted, base, "Select a tab or type desktop off to return to the console.");
        fb.flush();
    }
    let seconds = crate::timer::ticks() / crate::timer::HZ;
    label(
        fb,
        624,
        32,
        2,
        accent,
        base,
        &alloc::format!("{:02}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60),
    );
    let mut lines = content.lines();
    for i in 0..9 {
        let line = lines.next().unwrap_or("");
        label(fb, 60, 256 + i * 27, 2, muted, panel, &alloc::format!("{:<54}", line.get(..54).unwrap_or(line)));
    }
}
