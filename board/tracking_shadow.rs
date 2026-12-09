//! tracking-v1 shadow only; no route from candidate actions to actuator targets.
use std::path::Path;
use std::time::{Duration, Instant};

use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Value;
use serde::Deserialize;

use crate::model::{DEFAULT_POSITION, JOINT_NAMES, MOUTH_INDEX, NUM_JOINTS};
use crate::policy::{catching_ort_panics, ensure_runtime, tensor_shape};
use crate::Sensors;

const DOF: usize = NUM_JOINTS - 1;
const PROP: usize = 48;
const OBS: usize = 277;
const REF: usize = 17;
const LAGS: [usize; 5] = [1, 3, 6, 12, 20];
const LIMIT: f32 = 0.4;
const LAYOUT: &str = "tracking-v1";
const WINDOW: usize = 250;

type Result<T> = std::result::Result<T, String>;

#[derive(Deserialize)]
struct Clip {
    layout: String,
    hz: u32,
    joints: Vec<String>,
    frames: Vec<Vec<f32>>,
}

fn joints() -> Vec<&'static str> {
    JOINT_NAMES.iter().enumerate().filter_map(|(i, &j)| (i != MOUTH_INDEX).then_some(j)).collect()
}

pub struct TrackingShadow {
    session: Session,
    clip: Vec<[f32; REF]>,
    cursor: usize,
    history: [[f32; PROP]; 4],
    previous: [f32; DOF],
    last_candidate_peak: f32,
    inference_us: [u64; WINDOW],
    loop_us: [u64; WINDOW],
    samples: usize,
    pending_us: Option<u64>,
    previous_fresh: Option<Instant>,
}

impl TrackingShadow {
    pub fn open(model: &Path, clip: &Path) -> Result<Self> {
        let bytes = std::fs::read(clip).map_err(|e| e.to_string())?;
        if bytes.len() > 4_000_000 { return Err("reference file too large".into()); }
        let clip: Clip = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if clip.layout != LAYOUT || clip.hz != 50 || clip.joints != joints()
            || !(2..=3000).contains(&clip.frames.len()) {
            return Err("invalid tracking-v1 reference contract".into());
        }
        let mut frames = Vec::with_capacity(clip.frames.len());
        for row in clip.frames {
            let row: [f32; REF] = row.try_into().map_err(|_| "wrong reference width")?;
            if !row.iter().all(|v| v.is_finite()) || row[..DOF].iter().any(|v| v.abs() > LIMIT) {
                return Err("reference includes non-finite or out-of-range values".into());
            }
            frames.push(row);
        }
        frames.last_mut().unwrap()[DOF..].fill(0.0);
        let session = catching_ort_panics(|| {
            ensure_runtime()?;
            Session::builder().and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3))
                .and_then(|b| b.with_intra_threads(1)).and_then(|b| b.commit_from_file(model))
                .map_err(|e| crate::policy::PolicyError::Inference(e.to_string()))
        }).map_err(|e| e.to_string())?;
        for (nodes, name, width) in [(session.inputs(), "obs", OBS), (session.outputs(), "actions", DOF)] {
            if nodes.len() != 1 || nodes[0].name() != name
                || tensor_shape(model, &nodes[0]).map_err(|e| e.to_string())? != [1, width as i64] {
                return Err(format!("invalid tracking-v1 tensor {name}"));
            }
        }
        {
            let meta = session.metadata().map_err(|e| e.to_string())?;
            let expected_joints = joints().join(",");
            for (key, value) in [("layout", LAYOUT), ("joints", expected_joints.as_str()),
                                ("mouth", "robot"), ("control_hz", "50"),
                                ("action_scale", "1.0"), ("action_limit", "0.4")] {
                if meta.custom(key).as_deref() != Some(value) {
                    return Err(format!("invalid tracking-v1 metadata {key}"));
                }
            }
        }
        let mut out = Self {session, clip: frames, cursor: 0, history: [[0.; PROP]; 4], previous: [0.; DOF],
            last_candidate_peak: 0., inference_us: [0; WINDOW], loop_us: [0; WINDOW], samples: 0,
            pending_us: None, previous_fresh: None};
        out.infer(&[0.; OBS])?;
        Ok(out)
    }

    pub fn infer(&mut self, obs: &[f32; OBS]) -> Result<[f32; DOF]> {
        if !obs.iter().all(|v| v.is_finite()) { return Err("non-finite sensor values".into()); }
        let input = Value::from_array(([1usize, OBS], obs.to_vec())).map_err(|e| e.to_string())?;
        let outputs = self.session.run(ort::inputs!["obs" => &input]).map_err(|e| e.to_string())?;
        let (_, data) = outputs["actions"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        if data.len() != DOF || !data.iter().all(|v| v.is_finite() && v.abs() <= LIMIT + 1e-6) {
            return Err("invalid tracking-v1 action".into());
        }
        Ok(data.try_into().unwrap())
    }

    pub fn assemble(&mut self, gyro: [f64; 3], gravity: [f64; 3], q: [f64; DOF], qd: [f64; DOF]) -> [f32; OBS] {
        let mut frame = [0.; PROP];
        frame[..3].copy_from_slice(&gyro.map(|v| v as f32));
        frame[3..6].copy_from_slice(&gravity.map(|v| v as f32));
        for i in 0..DOF {
            frame[6 + i] = q[i] as f32 - DEFAULT_POSITION[if i < MOUTH_INDEX { i } else { i + 1 }] as f32;
            frame[20 + i] = qd[i] as f32;
        }
        frame[34..].copy_from_slice(&self.previous);
        if self.cursor == 0 { self.history.fill(frame); }
        else { self.history.rotate_left(1); self.history[3] = frame; }
        let mut obs = [0.; OBS];
        for (block, row) in obs[..4 * PROP].chunks_exact_mut(PROP).zip(&self.history) { block.copy_from_slice(row); }
        for (block, lag) in obs[4 * PROP..].chunks_exact_mut(REF).zip(LAGS) {
            block.copy_from_slice(&self.clip[(self.cursor.saturating_add(lag)).min(self.clip.len() - 1)]);
        }
        obs
    }

    pub fn accept(&mut self, output: [f32; DOF]) {
        self.previous = output;
        self.cursor = self.cursor.saturating_add(1);
    }

    pub fn skip(&mut self) {
        self.cursor = 0;
        self.previous.fill(0.);
        self.previous_fresh = None;
        self.pending_us = None;
    }

    pub fn observe(&mut self, sensors: &Sensors, tick: Instant) -> Result<()> {
        if self.previous_fresh.is_some_and(|p| tick.duration_since(p) > Duration::from_millis(35)) {
            self.skip();
        }
        self.previous_fresh = Some(tick);
        self.pending_us = None;
        let get = |values: &[f64; NUM_JOINTS]| std::array::from_fn(|i| values[if i < MOUTH_INDEX { i } else { i + 1 }]);
        let obs = self.assemble(sensors.imu.gyro, sensors.imu.gravity, get(&sensors.positions), get(&sensors.velocities));
        let start = Instant::now();
        let output = self.infer(&obs)?;
        self.pending_us = Some(start.elapsed().as_micros() as u64);
        self.last_candidate_peak = output.iter().fold(0_f32, |m, v| m.max(v.abs()));
        self.accept(output);
        Ok(())
    }

    pub fn complete_tick(&mut self, elapsed: Duration) {
        let Some(us) = self.pending_us.take() else { return; };
        self.inference_us[self.samples] = us;
        self.loop_us[self.samples] = elapsed.as_micros() as u64;
        self.samples += 1;
        if self.samples != WINDOW { return; }
        self.samples = 0;
        self.inference_us.sort_unstable();
        self.loop_us.sort_unstable();
        let p99 = (WINDOW * 99).div_ceil(100) - 1;
        tracing::info!(inference_p50_us = self.inference_us[(WINDOW - 1) / 2], inference_p99_us = self.inference_us[p99],
            inference_max_us = self.inference_us[WINDOW - 1], loop_p50_us = self.loop_us[(WINDOW - 1) / 2],
            loop_p99_us = self.loop_us[p99], loop_max_us = self.loop_us[WINDOW - 1],
            over_20ms = self.loop_us.iter().filter(|&&us| us > 20_000).count(),
            peak_action = self.last_candidate_peak, "tracking-v1 shadow (no motor writes)");
    }
}