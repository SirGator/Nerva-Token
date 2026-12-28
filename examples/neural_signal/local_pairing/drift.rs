//! Replay native GPU release times in a CPU lane of the same graph.
//! Only the diagnostic stores tick histories. The live model is unchanged.
use super::*;
use nerva::compute::cuda::{CudaActivityInput, CudaCompute};
use nerva::learning::{ActivityReleaseConfig, ActivityReleaseDetector};
use nerva::runtime::iterative::IterativeExecution;
use nerva_token::{ActivityTrace, SynapticWriteGate};

fn delta(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(&a, &b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0., f32::max)
}

struct Replay {
    lane: IterativeExecution,
    last: [f32; N],
    detectors: [ActivityReleaseDetector; N],
}

impl Replay {
    fn new(model: &NeuralTokenModel) -> TokenResult<Self> {
        let mut lane = model.execution().continuous_template()?.spawn(0)?;
        lane.set_synaptic_trace_read(true);
        Ok(Self {
            lane,
            last: [0.; N],
            detectors: [ActivityReleaseDetector::default(); N],
        })
    }
    fn tick(
        &mut self,
        drive: (NeuronId, f32),
        rule: ActivityTrace,
        release: ActivityReleaseConfig,
        forced: Option<&[bool; N]>,
    ) -> TokenResult<[bool; N]> {
        self.lane.tick_inference(&[drive])?;
        let mask = if let Some(selected) = forced {
            *selected
        } else {
            let prev = self.lane.state().previous_outputs();
            std::array::from_fn(|i| {
                self.detectors[i]
                    .sample((self.lane.outputs()[i] - prev[i]).abs(), release)
                    .released
            })
        };
        if mask.contains(&true) {
            self.lane.advance_gated_sources_observed(
                &self.last,
                &mask,
                rule.gate,
                rule.scale,
                |_, _, _, _| {},
            )?;
            for (i, &hit) in mask.iter().enumerate() {
                if hit {
                    self.last[i] = self.lane.outputs()[i];
                }
            }
        }
        Ok(mask)
    }
}

fn output(h: &[f32], temp: f32) -> String {
    values(
        &h[WIDTH..2 * WIDTH]
            .iter()
            .map(|x| x / temp)
            .collect::<Vec<_>>(),
    )
}

fn scan(
    device: &CudaCompute,
    net: &Development,
    label: &str,
    rule: ActivityTrace,
) -> TokenResult<()> {
    let mut model = net.model(None)?;
    let temp = model.temperature();
    let amp = model.input_amplitude();
    let release = ActivityReleaseConfig::new(
        rule.peak_retention,
        rule.threshold,
        rule.release_fraction,
        rule.delayed,
    )?;
    let words = cases(net.cfg.shift);
    let mut rng = SplitMix64::new(900000 + net.cfg.seed);
    let tokens: Vec<_> = (0..256)
        .flat_map(|_| words[(rng.next_u64() >> 62) as usize].iter().copied())
        .collect();
    let drives = tokens
        .iter()
        .map(|&id| Some(model.input_ids()[id]))
        .collect::<Vec<_>>();
    let tape = device.record_activity(
        model.execution(),
        CudaActivityInput {
            periods: tokens.len(),
            ticks_per_period: T as usize,
            drives: &drives,
            amplitude: amp,
            observe: model.output_ids(),
            release,
            gate: rule.gate,
            write_scale: rule.scale,
        },
    )?;
    let states = tape.states()?;
    let mask = tape.release_origins()?;
    let terminal = tape.terminal_traces()?;
    let mut gpu_clock = Replay::new(&model)?;
    let mut own = Replay::new(&model)?;
    let mut perturbed = Replay::new(&model)?;
    let mut live = model.activity_stream(&[1.], rule)?;
    let mut from = [0u32; N];
    for (n, &id) in tokens.iter().enumerate() {
        let input = drives[n].unwrap();
        for r in 0..T as usize {
            let t = n * T as usize + r + 1;
            let h = &states[t * N..(t + 1) * N];
            let selected = std::array::from_fn(|i| {
                let origin = mask[(t - 1) * N + i];
                if origin == u32::MAX {
                    false
                } else {
                    assert_eq!(origin, from[i]);
                    from[i] = t as u32;
                    true
                }
            });
            live.tick(Some(id))?;
            let reference = live.execution();
            let cpu = own.tick((input, amp), rule, release, None)?;
            assert_eq!(reference.outputs(), own.lane.outputs());
            assert_eq!(reference.synaptic_trace(), own.lane.synaptic_trace());
            gpu_clock.tick((input, amp), rule, release, Some(&selected))?;
            let ulp = perturbed.tick((input, amp.next_up()), rule, release, None)?;
            let mismatches = |a: &[bool; N]| cpu.iter().zip(a).filter(|(x, y)| x != y).count();
            let final_traces = if t == tokens.len() * T as usize {
                let trace = reference.synaptic_trace();
                format!(
                    "{},{},{},{}",
                    delta(trace, &terminal),
                    delta(gpu_clock.lane.synaptic_trace(), &terminal),
                    delta(trace, perturbed.lane.synaptic_trace()),
                    delta(trace, gpu_clock.lane.synaptic_trace())
                )
            } else {
                String::new()
            };
            let a = reference.outputs();
            let b = gpu_clock.lane.outputs();
            let c = perturbed.lane.outputs();
            println!(
                "{}\t{label}\t{t}\t{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{final_traces}",
                net.cfg.shift,
                cpu.iter().filter(|x| **x).count(),
                selected.iter().filter(|x| **x).count(),
                mismatches(&selected),
                mismatches(&ulp),
                delta(a, h),
                delta(b, h),
                delta(a, c),
                delta(a, b),
                output(a, temp),
                output(h, temp),
                output(b, temp),
                output(c, temp),
                tape.trace_slots()
            );
        }
    }
    Ok(())
}

pub(in super::super) fn run(args: &[String]) -> TokenResult<()> {
    let [gpu, shift] = args else {
        return Err("expected drift GPU SHIFT".into());
    };
    let device = CudaCompute::new(gpu.parse()?)?;
    let net = train(15934, shift.parse()?)?;
    let normal = crate::damped_trace()?;
    println!(
        "shift\tprofile\ttick\tinput\tcpu_events\tgpu_events\tclock_diff\tulp_clock_diff\tnative\treplay\tulp\treplay_cpu\tcpu_out\tgpu_out\treplay_out\tulp_out\ttrace_slots\tlast_traces"
    );
    scan(&device, &net, "damped", normal)?;
    scan(
        &device,
        &net,
        "off",
        ActivityTrace {
            scale: 0.,
            ..normal
        },
    )?;
    scan(
        &device,
        &net,
        "weak",
        ActivityTrace {
            scale: 0.026,
            ..normal
        },
    )?;
    scan(
        &device,
        &net,
        "blind",
        ActivityTrace {
            gate: SynapticWriteGate::new([-0.5, 12., 0., 0.])?,
            ..normal
        },
    )
}
