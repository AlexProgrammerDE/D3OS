fn main() {
    // Link the kernel with our own linker script, so that it starts at the address the Raspberry Pi firmware jumps to.
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    println!("cargo:rustc-link-arg-bins=-T{manifest_dir}/link.ld");
    println!("cargo:rerun-if-changed=link.ld");
}
