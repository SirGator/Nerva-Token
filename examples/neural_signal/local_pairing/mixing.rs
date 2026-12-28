//! Measure all inner cells before training. Only group-level settings are
//! transferred to fresh graphs. No chosen source is ever passed to learning.
use super::*;
use nerva::runtime::iterative::RoutingConfig;

const GAINS: [u32; 4] = [3, 7, 12, 17];
const PERIODS: [u32; 4] = [2, 3, 4, 6];
const GATES: [(f32, f32); 5] = [(0., 0.5), (0., 4.), (-1., 8.), (-2., 16.), (-4., 32.)];

#[derive(Clone, Copy)]
pub(super) struct Setting {
    e: u32,
    i: u32,
    gate: usize,
    ticks: u32,
}

impl Setting {
    pub(super) fn parse(name: &str) -> TokenResult<Self> {
        let fields = name.split('/').collect::<Vec<_>>();
        let [e, i, gate, ticks] = fields.as_slice() else {
            return Err("expected E/I/GATE/TICKS".into());
        };
        let s = Self {
            e: e.parse()?,
            i: i.parse()?,
            gate: gate.parse()?,
            ticks: ticks.parse()?,
        };
        if !GAINS.contains(&s.e)
            || !GAINS.contains(&s.i)
            || s.gate >= GATES.len()
            || !PERIODS.contains(&s.ticks)
        {
            return Err("invalid transfer profile".into());
        }
        Ok(s)
    }

    fn name(self) -> String {
        format!("{}/{}/{}/{}", self.e, self.i, self.gate, self.ticks)
    }

    fn build(self, seed: u64, shift: usize) -> TokenResult<Development> {
        self.with_rate(seed, shift, 0.003)
    }

    pub(super) fn with_rate(self, seed: u64, shift: usize, rate: f32) -> TokenResult<Development> {
        self.regional(seed, shift, rate, self.e, self.e)
    }

    pub(super) fn core(e: u32, i: u32, ticks: u32) -> Self {
        Self {
            e,
            i,
            gate: 3,
            ticks,
        }
    }

    pub(super) fn regional(
        self,
        seed: u64,
        shift: usize,
        rate: f32,
        input: u32,
        feedback: u32,
    ) -> TokenResult<Development> {
        let mut net = learning(Config {
            seed,
            shift,
            gain: 1,
            rate,
        })?;
        let gains: Vec<_> = (0..N)
            .map(|id| {
                if id < WIDTH {
                    return input;
                }
                if id < 2 * WIDTH {
                    return feedback;
                }
                let sign = net.graph.neuron(NeuronId(id as u64)).unwrap().polarity();
                if sign == Polarity::Inhibitory {
                    self.i
                } else {
                    self.e
                }
            })
            .collect();
        for syn in net.graph.synapses_mut() {
            let k = gains[syn.pre().get() as usize] as f32;
            syn.set_weight(Weight::new(k * syn.weight().get())?)?;
        }
        net.ticks = self.ticks;
        let (bias, gain) = GATES[self.gate];
        net.routing = RoutingConfig::soft(bias, gain);
        Ok(net)
    }

    fn measure(self, seed: u64) -> TokenResult<()> {
        let net = self.build(seed, 0)?;
        let mut model = net.model(None)?;
        let mut stream = model.activity_stream(&[1.], trace()?)?;
        let label = self.name();
        for row in cases(0) {
            stream.reset_sequence()?;
            for &id in &row[..2] {
                for _ in 0..net.ticks {
                    stream.tick(Some(id))?;
                }
            }
            let x = &stream.execution().state().previous_outputs()[2 * WIDTH..];
            assert_eq!(x.len(), N - 2 * WIDTH);
            let raw = x.iter().map(f32::to_string).collect::<Vec<_>>().join(",");
            println!("{seed}\t{label}\t{}\t{}\t{raw}", row[0], row[1]);
        }
        Ok(())
    }

    fn train(self, seed: u64, shift: usize, matched: bool) -> TokenResult<()> {
        if shift > 1 {
            return Err("invalid dictionary".into());
        }
        let mut local = self.build(seed, shift)?;
        let mut random = matched.then(|| self.build(seed, shift)).transpose()?;
        for epoch in 0..256 {
            let birth = local.scheduled_epoch(epoch, 4)?;
            if let Some(net) = &mut random {
                assert_eq!(net.epoch(0, Some(&birth))?, birth);
            }
        }
        header();
        if let Some(net) = random {
            controls(local, net)
        } else {
            evaluate(local.cfg, &self.name(), local.model(None)?, &[])
        }
    }
}

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [cmd, seed, tail @ ..] = args else {
        return Err("expected mixing METHOD SEED ...".into());
    };
    let seed = seed.parse::<u64>()?;
    let measurement = "seed\tprofile\tcolor\toperation\tsources";
    match (cmd.as_str(), tail) {
        ("screen", []) if (15766..=15775).contains(&seed) => {
            println!("{measurement}");
            for e in GAINS {
                for i in GAINS {
                    for gate in 0..GATES.len() {
                        for ticks in PERIODS {
                            Setting { e, i, gate, ticks }.measure(seed)?;
                        }
                    }
                }
            }
            Ok(())
        }
        ("measure", [name]) if (15776..=15795).contains(&seed) => {
            println!("{measurement}");
            Setting::parse(name)?.measure(seed)
        }
        ("train", [shift, name, mode])
            if (15776..=15795).contains(&seed)
                && matches!(mode.as_str(), "controls" | "single") =>
        {
            Setting::parse(name)?.train(seed, shift.parse()?, mode == "controls")
        }
        _ => Err("expected development screen or confirmation measure/train".into()),
    }
}

#[test]
fn transfer_settings_preserve_ports_and_connection_slots() -> TokenResult<()> {
    for s in ["2/3/0/3", "3/3/5/3", "3/3/0/5", "3/3/0", "3/3/0/3/"] {
        assert!(Setting::parse(s).is_err());
    }
    let seed = 15766;
    let reference = Setting::parse("3/3/0/3")?.build(seed, 0)?;
    let changed = Setting::parse("12/17/4/6")?.build(seed, 0)?;
    assert_eq!(reference.output, changed.output);
    assert_eq!(reference.input, changed.input);
    assert_eq!(changed.ticks, 6);
    assert_eq!(changed.routing, RoutingConfig::soft(-4., 32.));
    assert_eq!(
        reference.graph.synapse_count(),
        changed.graph.synapse_count()
    );
    for x in changed.graph.synapses() {
        let y = reference.graph.synapse(x.id()).unwrap();
        assert_eq!((x.pre(), x.post()), (y.pre(), y.post()));
        let sign = changed.graph.neuron(x.pre()).unwrap().polarity();
        assert_eq!(
            sign == Polarity::Inhibitory,
            x.pre().get() >= 10 && (x.pre().get() - 10) % 5 == 4
        );
        let k = if sign == Polarity::Inhibitory {
            17.
        } else {
            12.
        };
        assert!((x.weight().get() - y.weight().get() * k / 3.).abs() < 1e-6);
    }
    assert!(changed.pools.iter().flatten().all(|p| p.edge.is_none()));
    Ok(())
}
