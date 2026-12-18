"""Opt-in live test. The guest performs DHCP, DNS and HTTP over QEMU NAT."""

from ipaddress import IPv4Address, IPv4Interface
import re
import subprocess
import sys
import socket

import uart


def check(kernel, initrd, mode=None):
    # Connect both ends before boot. An asynchronous connection can lose
    # the first frame length and desynchronize the whole stream.
    aux, wire = socket.socketpair()
    with aux, wire:
        fds = (aux.fileno(), wire.fileno())
        window = mode == "--window"
        display = "gtk,show-tabs=on" if window else "none"
        command = [
            "qemu-system-aarch64", "-machine", "raspi4b", "-kernel", kernel,
            "-initrd", initrd, "-append", "d3os.checkip", "-display", display,
            "-chardev", f"socket,id=aux,fd={aux.fileno()}",
            "-serial", "vc" if window else "stdio", "-serial", "chardev:aux",
            "-netdev", "user,id=nat", "-netdev", "hubport,id=u,hubid=0,netdev=nat",
            "-netdev", f"socket,id=wire,fd={wire.fileno()}",
            "-netdev", "hubport,id=w,hubid=0,netdev=wire",
        ]
        if window:
            subprocess.run([*command, "-name", "D3OS CheckIP", "-monitor", "none"], pass_fds=fds, check=True)
            return
        with subprocess.Popen(command, pass_fds=fds, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as vm:
            try:
                boot = uart.read_prompt(vm.stdout.fileno(), 30, "CheckIP")
            finally:
                vm.terminate()

    result = re.search(
        r"^DHCP: (\S+) gateway (\S+) DNS (\S+)\n"
        r"DNS: checkip\.amazonaws\.com -> (\S+)\n"
        r"TCP: connected to port 80, GET /\n"
        r"HTTP 200, public IPv4: (\S+)$", boot, re.MULTILINE,
    )
    if not result:
        raise RuntimeError("Incomplete CheckIP exchange")
    lease, router, dns, server, public = result.groups()
    network = IPv4Interface(lease).network
    if IPv4Address(router) not in network or IPv4Address(dns) not in network:
        raise RuntimeError("Unexpected QEMU NAT configuration")
    if not IPv4Address(server).is_global or not IPv4Address(public).is_global:
        raise RuntimeError("Expected public IPv4 addresses")


if __name__ == "__main__":
    check(*sys.argv[1:])
