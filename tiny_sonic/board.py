"""Generate an isolated, shadow-only robotd worktree from the pinned source."""
import argparse
from pathlib import Path
import shutil

from .upstream import ROOT, git, pinned


def splice(path, old, new):
    data = path.read_text(encoding="utf-8")
    if data.count(old) != 1:
        raise RuntimeError(f"shadow overlay expected one occurrence in {path}: {old!r}")
    path.write_text(data.replace(old, new), encoding="utf-8", newline="\n")


def prepare(upstream, target):
    if target.exists():
        raise FileExistsError(f"choose a new overlay directory: {target}")
    git(upstream, "worktree", "add", "--detach", str(target), "HEAD")
    shutil.copyfile(ROOT / "board/tracking_shadow.rs", target / "duck-control/src/tracking_shadow.rs")
    shutil.copyfile(ROOT / "board/tracking_parity.rs", target / "duck-control/examples/tracking-parity.rs")
    splice(target / "duck-control/src/lib.rs", "pub mod safety;", "pub mod safety;\npub mod tracking_shadow;")
    daemon = target / "robotd/src/main.rs"
    splice(daemon, "    let mut sensors_read_ns = 0u64;",
           """    // Local diagnostic only, intentionally not part of policy hot-swap/manifest.
    let mut tracking_shadow = match (std::env::var_os("MICRODUCK_TRACKING_SHADOW_MODEL"),
                                     std::env::var_os("MICRODUCK_TRACKING_SHADOW_CLIP")) {
        (Some(model), Some(clip)) if period == Duration::from_millis(20) => {
            match duck_control::tracking_shadow::TrackingShadow::open(
                std::path::Path::new(&model), std::path::Path::new(&clip)) {
                Ok(shadow) => Some(shadow),
                Err(e) => { tracing::warn!(error = %e, "tracking shadow disabled"); None }
            }
        }
        (None, None) => None,
        _ => { tracing::warn!("tracking shadow requires both files and a 50 Hz loop"); None }
    };
    let mut sensors_read_ns = 0u64;""")
    splice(daemon, "        state.fallen.store(safety.fallen(), Ordering::Relaxed);\n\n        let mut snapshot",
           """        state.fallen.store(safety.fallen(), Ordering::Relaxed);
        if let Some(shadow) = tracking_shadow.as_mut() {
            let result = match fresh.as_ref() {
                Some(sample) if safety.imu_ready() && !safety.fallen() => shadow.observe(sample, std::time::Instant::now()),
                _ => { shadow.skip(); Ok(()) }
            };
            if let Err(e) = result {
                tracing::warn!(error = %e, "tracking shadow disabled; stock controller unchanged");
                tracking_shadow = None;
            }
        }

        let mut snapshot""")
    splice(daemon, "        if tick_start.elapsed() > period {\n            state.missed.fetch_add(1, Ordering::Relaxed);\n        }",
           """        let loop_elapsed = tick_start.elapsed();
        if let Some(shadow) = tracking_shadow.as_mut() {
            shadow.complete_tick(loop_elapsed);
        }
        if loop_elapsed > period {
            state.missed.fetch_add(1, Ordering::Relaxed);
        }""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--upstream", type=Path)
    args = parser.parse_args()
    target = args.target.resolve()
    prepare(pinned("microduck", args.upstream), target)
    print(f"Shadow overlay (does not install or start a service): {target}")


if __name__ == "__main__":
    main()