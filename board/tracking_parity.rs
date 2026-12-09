//! Run in the pinned duck-control package after installing the shadow overlay.
use std::path::Path;
use duck_control::tracking_shadow::TrackingShadow;
use serde::Deserialize;

#[derive(Deserialize)]
struct Sample {
    gyro: [f64; 3],
    gravity: [f64; 3],
    q: [f64; 14],
    qd: [f64; 14],
    obs: Vec<f32>,
    actions: [f32; 14],
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 { return Err("usage: tracking-parity MODEL CLIP FIXTURE".into()); }
    let mut runner = TrackingShadow::open(Path::new(&args[0]), Path::new(&args[1]))?;
    let rows: Vec<Sample> = serde_json::from_slice(&std::fs::read(&args[2])?)?;
    if rows.is_empty() { return Err("empty fixture".into()); }
    let mut worst = 0_f32;
    for (k, row) in rows.iter().enumerate() {
        let obs = runner.assemble(row.gyro, row.gravity, row.q, row.qd);
        if row.obs.len() != obs.len() || obs.iter().zip(&row.obs).any(|(a, b)| (a-b).abs() > 2e-6) {
            return Err(format!("observation mismatch at tick {k}").into());
        }
        let action = runner.infer(&obs)?;
        for (a, b) in action.iter().zip(row.actions) { worst = worst.max((a-b).abs()); }
        if worst > 2e-6 { return Err(format!("action mismatch at tick {k}: {worst}").into()); }
        runner.accept(action);
    }
    println!("{} frames match; max action error {worst}", rows.len());
    Ok(())
}