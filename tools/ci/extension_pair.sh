#!/usr/bin/env bash
# Build the real Wasm mod and shared std, then load them beside a native mod.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
fixture=$root/crates/horizon-mod-wasm/tests/extension-pair
pin=$(cat tools/ci/rust-version)
# Both Wasm builds use the pin. Install it while stable builds the packager.
rustup toolchain install "$pin" --profile minimal --target wasm32-unknown-unknown --component rust-src --component rustfmt &
install=$!
status=0
cargo +stable build --locked -p cargo-horizon-mod || status=$?
wait "$install" || status=$?
if [ "$status" -ne 0 ]; then exit "$status"; fi
tool=${CARGO_TARGET_DIR:-$root/target}/debug/cargo-horizon-mod
std=$(mktemp -d)/horizon-wasm-std.wasm

# The layout probe in cargo-horizon-mod/src/layouts.rs builds the host API after the
# guest build (~49 s on its own). Start those dependencies in its existing folder.
# The packager still builds and runs the actual probe against its own resolved lock.
# Seed a fresh fixture with the game versions the packager will select.
if [ ! -e "$fixture/Cargo.lock" ]; then
  cp Cargo.lock "$fixture/Cargo.lock"
fi
# Resolve once before the packager and the prebuild read the fixture lock.
(cd "$fixture" && cargo "+$pin" metadata --format-version 1 > /dev/null)
host=$(rustc "+$pin" --print host-tuple)
(cd "$fixture" && CARGO_INCREMENTAL=0 cargo "+$pin" build --locked -j 2 --target "$host" \
  --target-dir target/horizon-mod/probe-target -p horizon-mod-api) &
probe=$!

# The test, std and fixture each have their own target folder. Reap all the builds
# before running the test, including when one of the builds failed.
cargo +stable test --locked -p horizon-mod-wasm --test extension_pair --no-run &
compile=$!
RUSTUP_TOOLCHAIN=stable "$tool" horizon-mod wasm-std "$std" &
stdlib=$!
(cd "$fixture" && RUSTUP_TOOLCHAIN=stable "$tool" horizon-mod build --wasm) || status=$?
wait "$probe" || echo "::warning::Could not prebuild the layout probe dependencies"
wait "$stdlib" || status=$?
wait "$compile" || status=$?
if [ "$status" -ne 0 ]; then exit "$status"; fi
HORIZON_WASM_EXTENSION_PAIR=$fixture/target/horizon-mod/extension_wasm.hmod \
  HORIZON_WASM_STD=$std \
  cargo +stable test --locked -p horizon-mod-wasm --test extension_pair -- --nocapture 2>&1 | tee "$std.log"
# The test returns early, and so passes, when it is not given the two files.
! grep -q "^skipping:" "$std.log"
