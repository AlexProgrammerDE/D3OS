"""Failure cases for the serial boot test, without a physical board."""

import os
import select
import termios
import unittest

import uart


class SerialBootTest(unittest.TestCase):
    def setUp(self):
        self.master, self.slave = os.openpty()
        self.addCleanup(os.close, self.master)
        self.addCleanup(os.close, self.slave)
        self.path = os.ttyname(self.slave)

    def test_unrelated_prompt_sends_no_commands(self):
        original = termios.tcgetattr(self.slave)
        with self.assertRaisesRegex(RuntimeError, "Missing boot message"):
            with uart.serial_port(self.path) as port:
                os.write(self.master, b"other console\r\nd3os> ")
                uart.check_boot(port, timeout=1)
        self.assertEqual(termios.tcgetattr(self.slave), original)
        self.assertFalse(select.select([self.master], [], [], 0)[0])

    def test_timeout_reports_partial_boot(self):
        with uart.serial_port(self.path) as port:
            os.write(self.master, b"EL1")
            with self.assertRaisesRegex(TimeoutError, "boot.*EL1"):
                uart.check_boot(port, timeout=0.1)

    def test_panic_without_prompt(self):
        with uart.serial_port(self.path) as port:
            os.write(self.master, b"--- Panic ---\r\n")
            with self.assertRaisesRegex(RuntimeError, "Kernel failure during boot"):
                uart.check_boot(port, timeout=1)

    def test_disconnect(self):
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        os.close(writer)
        with self.assertRaisesRegex(ConnectionError, "disconnected during boot"):
            uart.check_boot(reader, timeout=1)


if __name__ == "__main__":
    unittest.main()
