fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:gdkrt-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
}
