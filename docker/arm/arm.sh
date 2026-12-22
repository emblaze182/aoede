#!/bin/sh
# Run by `./run arm` in the dev image. The feature `fixed` on 32-bit ARM
# without floating point: `check`, `test`, `count` or `all`.
set -eu
linux=armv7-unknown-linux-musleabi
bare=thumbv7m-none-eabi
export CARGO_TARGET_ARMV7_UNKNOWN_LINUX_MUSLEABI_RUNNER="qemu-arm -cpu cortex-a9"
linker="-Clinker=rust-lld -Clinker-flavor=ld.lld -Clink-self-contained=yes"
tool() { find "$(rustc --print sysroot)" -name "$1" | head -1; }

# The floating-point routines a build of the library calls. Without
# link-time optimisation, which would leave no machine code to look at.
floats() {
  CARGO_PROFILE_RELEASE_LTO=off cargo build -q --release -p aoede --target-dir /target/arm-check "$@"
  target=$(echo "$*" | sed 's/.*--target //')
  "$(tool llvm-nm)" "/target/arm-check/$target/release/libaoede.rlib" 2>/dev/null \
    | grep -E ' U (__aeabi_(f|d|i2f|i2d|ui2|l2|ul2|cf|cd)|__(add|sub|mul|div|fix|float|extend|trunc)[a-z]*[sd]f|(sin|cos|exp|log|sqrt|floor|round|rint|pow)[a-z0-9]*$)' | sort -u | wc -l
}
check() {
  # The build in floating point is the control: it must show some.
  control=$(floats --target $linux)
  [ "$control" -gt 0 ] || { echo "the check finds nothing in a build in floating point"; exit 1; }
  for target in $linux $bare; do
    found=$(floats --features fixed --target $target)
    echo "$target: $found floating-point routines called with fixed ($control without, on $linux)"
    [ "$found" -eq 0 ] || exit 1
  done
}
tests() {
  RUSTFLAGS="$linker" cargo test -q --release -p aoede --features fixed --target $linux "$@"
}
count() {
  gcc -O2 -shared -fPIC -o /target/arm-count.so docker/arm/count.c
  RUSTFLAGS="$linker" cargo build -q --release -p aoede --features fixed --target $linux \
    --example frames
  for call in "8000 16000" "16000 24000"; do
    # shellcheck disable=SC2086 # Two arguments.
    qemu-arm -cpu cortex-a9 -plugin "/target/arm-count.so,functions=$1" \
      "/target/$linux/release/examples/frames" $call 1000
  done
}
case "$1" in
  check) check ;;
  test) tests ;;
  count) count "$2" ;;
  all) check && tests && count "$2" ;;
  *) echo "check, test, count or all"; exit 2 ;;
esac
