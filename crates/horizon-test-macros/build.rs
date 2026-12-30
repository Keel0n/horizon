//! `HORIZON_SKIP_DAILY_TESTS=1` leaves the daily tests out (see `src/lib.rs`). Read here, not in the macro, so that Cargo
//! rebuilds what uses the macro when the variable changes.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=HORIZON_SKIP_DAILY_TESTS");
    println!("cargo:rustc-check-cfg=cfg(skip_daily_tests)");
    if std::env::var("HORIZON_SKIP_DAILY_TESTS").is_ok_and(|value| value == "1") {
        println!("cargo:rustc-cfg=skip_daily_tests");
    }
}
