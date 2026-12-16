//! USB HID boot reports. Use the US keyboard layout.
#[derive(Default)]
pub struct Keyboard {
    previous: [u8; 6],
    caps: bool,
}

impl Keyboard {
    pub fn report(&mut self, data: &[u8], mut emit: impl FnMut(u8)) {
        if data.len() < 8 || data[2..8].iter().any(|k| (1..=3).contains(k)) {
            return;
        }
        let shift = data[0] & 0x22 != 0;
        for &key in &data[2..8] {
            if self.previous.contains(&key) {
                continue;
            }
            let byte = match key {
                6 if data[0] & 0x11 != 0 => 3,
                4..=29 => (if shift ^ self.caps { b'A' } else { b'a' }) + key - 4,
                30..=39 => (if shift { b"!@#$%^&*()" } else { b"1234567890" })[(key - 30) as usize],
                40 => b'\r',
                42 => 8,
                44..=56 => (if shift { b" _+{}|~:\"~<>?" } else { b" -=[]\\#;'`,./" })[(key - 44) as usize],
                57 => {
                    self.caps = !self.caps;
                    continue;
                }
                _ => continue,
            };
            emit(byte);
        }
        self.previous.copy_from_slice(&data[2..8]);
    }
}

#[derive(Default)]
pub struct Mouse {
    pub x: i32,
    pub y: i32,
    pub buttons: u8,
}

impl Mouse {
    pub fn report(&mut self, data: &[u8]) {
        if let [buttons, dx, dy, ..] = *data {
            self.x = self.x.saturating_add(dx as i8 as i32);
            self.y = self.y.saturating_add(dy as i8 as i32);
            self.buttons = buttons & 7;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn key_transitions() {
        let mut keys = Keyboard::default();
        let mut out = Vec::new();
        for (modifier, key) in [(0, 4), (0, 4), (0, 1), (2, 5), (2, 30), (0, 57), (0, 6), (1, 6), (0, 0), (1, 6), (0, 40)] {
            keys.report(&[modifier, 0, key, 0, 0, 0, 0, 0], |c| out.push(c));
        }
        assert_eq!(out, b"aB!C\x03\r");
    }
    #[test]
    fn signed_movement() {
        let mut mouse = Mouse::default();
        mouse.report(&[1, 255, 3]);
        mouse.report(&[2, 0]);
        assert_eq!((mouse.x, mouse.y, mouse.buttons), (-1, 3, 1));
    }
}
