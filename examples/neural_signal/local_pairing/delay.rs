//! Change only existing neuronal persistence and quiet time during pairing.
//! Neither parameter can depend on the identity or role of a token.
use super::*;
#[path = "complementary.rs"]
pub(in super::super) mod complementary;
#[path = "context.rs"]
pub(in super::super) mod context;

const GAPS: [u32; 6] = [0, 1, 2, 4, 8, 16];
const SCHEDULE: [u32; 5] = [0, 4, 1, 3, 2];

struct Setting {
    receptor: u32,
    interior: u32,
    spacing: bool,
}

impl Setting {
    fn parse(name: &str) -> TokenResult<Self> {
        let vals = name
            .split('/')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        let [
            receptor @ (30 | 45 | 60 | 75 | 90),
            interior @ (30 | 50 | 70),
            schedule @ 0..=1,
        ] = vals[..]
        else {
            return Err("invalid cell persistence or timing".into());
        };
        Ok(Self {
            receptor,
            interior,
            spacing: schedule == 1,
        })
    }
    fn build(&self, seed: u64, shift: usize) -> TokenResult<Development> {
        let mut net = stability::Profile::parse(PROFILE)?.build(seed, shift)?;
        if (self.receptor, self.interior) != (30, 30) {
            net.memory = Some([self.receptor as f32 / 100., self.interior as f32 / 100.]);
        }
        Ok(net)
    }
    fn learn(&self, seed: u64, shift: usize) -> TokenResult<Development> {
        let mut net = self.build(seed, shift)?;
        for n in 0..1024 {
            if self.spacing {
                net.pause = SCHEDULE[n % SCHEDULE.len()];
            }
            net.scheduled_epoch(n, 32)?;
        }
        Ok(net)
    }
}

fn measure(
    net: &Development,
    mut model: NeuralTokenModel,
    arm: &str,
    gaps: &[u32],
    rounds: usize,
    clear: bool,
    reset: bool,
) -> TokenResult<()> {
    for &gap in gaps {
        let mut stream = model.activity_stream(&[1.], crate::signed_trace()?)?;
        stream.reset_sequence()?;
        Run {
            cfg: net.cfg,
            arm,
            gap,
            clear,
            reset_after_cue: reset,
            rounds,
        }
        .play(&mut stream, None)?;
    }
    Ok(())
}

pub(in super::super) fn run(args: &[String]) -> TokenResult<()> {
    let [s, d, name, options @ ..] = args else {
        return Err("expected delay SEED SHIFT INPUT/INTERIOR/SPACING [controls]".into());
    };
    let (seed, shift) = (s.parse::<u64>()?, d.parse::<usize>()?);
    let controls = matches!(options, [arg] if arg == "controls");
    let screen = (15980..=15985).contains(&seed);
    if (!screen && !(15986..=16005).contains(&seed))
        || (!options.is_empty() && (!controls || screen))
    {
        return Err("invalid delay split".into());
    }
    let trained = Setting::parse(name)?.learn(seed, shift)?;
    header();
    measure(
        &trained,
        trained.model(None)?,
        name,
        if screen { &GAPS[..4] } else { &GAPS },
        if screen { 4 } else { 16 },
        false,
        false,
    )?;
    if controls {
        measure(&trained, trained.model(None)?, name, &GAPS, 16, true, false)?;
        measure(
            &trained,
            trained.model(None)?,
            "cells",
            &GAPS,
            16,
            false,
            true,
        )?;
        for (arm, sign) in [
            ("block-e", Polarity::Excitatory),
            ("block-i", Polarity::Inhibitory),
        ] {
            measure(
                &trained,
                trained.model(Some(sign))?,
                arm,
                &[0, 4],
                16,
                false,
                false,
            )?;
        }
        for i in 0..4 {
            let (g, _) = transfer::permute(&trained, i)?;
            measure(
                &trained,
                trained.with_graph(g)?,
                &format!("permuted-{i}"),
                &[0, 4],
                16,
                false,
                false,
            )?;
        }
    }
    Ok(())
}

#[test]
fn shared_memory_preserves_the_output_identity_and_all_pairings() -> TokenResult<()> {
    let mut trained = Setting::parse("75/50/1")?.build(15980, 0)?;
    let model = trained.model(None)?;
    let row = model.execution().continuous_memory_offsets();
    for i in 0..N {
        let c = 0.3 + row.get(&NeuronId(i as u64)).copied().unwrap_or_default();
        assert_eq!(
            c,
            if i < WIDTH {
                0.75
            } else if i < 2 * WIDTH {
                0.3
            } else {
                0.5
            }
        );
    }
    let x = trained.collect(0)?;
    trained.pause = 4;
    let y = trained.collect(0)?;
    assert_eq!(model.input_ids(), trained.input);
    assert_eq!(model.output_ids(), trained.output);
    assert_ne!(x.contacts, y.contacts);
    assert!(
        y.contacts
            .iter()
            .flatten()
            .all(|e| e.evidence().samples() == 12)
    );
    assert!(Setting::parse("30/30/2").is_err());
    Ok(())
}
