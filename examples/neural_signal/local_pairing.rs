//! Can direct output cells grow their afferents using delayed input responses?
use super::{NeuralTokenConfig, NeuralTokenModel, SplitMix64, TokenResult, Weight, trace};
use nerva::core::{Network, NeuronId, Polarity, Synapse, SynapseId};
use nerva::development::{CenteredPairing, LocalResponse, PairingRule};
use nerva_token::{NeuralTokenInference, NeuralTokenSession};

const N: usize = 256;
const V: usize = 18;
const WORDS: [&str; V] = [
    "Hunde", "Katzen", "Pferde", "Schafe", "Kühe", "Wölfe", "Frösche", "Mäuse", "bellen", "miauen",
    "wiehern", "blöken", "muhen", "heulen", "quaken", "piepsen", "können", ".",
];
const POOL: usize = 64;
const CAPACITY: usize = 16;
const FIRST: u64 = (N * 16 + 1) as u64;
const TICKS: u32 = 3;

fn corpus(shift: usize) -> [[usize; 4]; 8] {
    std::array::from_fn(|i| [i, 16, 8 + (i + shift) % 8, 17])
}

#[derive(Clone, Copy)]
struct Proposal {
    source: NeuronId,
    sign: Polarity,
    edge: Option<SynapseId>,
}

#[derive(Clone, Copy)]
struct Config {
    seed: u64,
    gain: u32,
    rate: f32,
    shift: usize,
}

struct Development {
    cfg: Config,
    graph: Network,
    input: Vec<NeuronId>,
    output: Vec<NeuronId>,
    pools: Vec<Vec<Proposal>>,
    rule: PairingRule,
    rng: SplitMix64,
    scale: Option<f32>,
    offsets: [f32; V],
}

struct Window {
    contacts: Vec<Vec<CenteredPairing>>,
    deviations: [LocalResponse<0>; V],
}

impl Development {
    fn new(cfg: Config) -> TokenResult<Self> {
        let (mut graph, input, output) = NeuralTokenModel::seed_graph(N, V, 16, cfg.seed)?;
        let remove: Vec<_> = graph
            .synapses()
            .filter(|s| output.contains(&s.post()))
            .map(Synapse::id)
            .collect();
        for id in remove {
            graph.remove_synapse(id)?;
        }
        for syn in graph.synapses_mut() {
            syn.set_weight(Weight::new(syn.weight().get() * cfg.gain as f32)?)?;
        }
        let mut rng = SplitMix64::new(cfg.seed ^ 0x243f6a8885a308d3);
        let pools = (0..V)
            .map(|_| {
                let mut ids: Vec<_> = (2 * V..N).map(|i| NeuronId(i as u64)).collect();
                for i in 0..POOL {
                    let j = i + (rng.next_u64() % (ids.len() - i) as u64) as usize;
                    ids.swap(i, j);
                }
                ids[..POOL]
                    .iter()
                    .map(|&source| Proposal {
                        source,
                        sign: graph.neuron(source).unwrap().polarity(),
                        edge: None,
                    })
                    .collect()
            })
            .collect();
        let rule = PairingRule::new(24, 0.0001, 0.000001, cfg.rate, Weight::new(0.5)?)?;
        Ok(Self {
            cfg,
            graph,
            input,
            output,
            pools,
            rule,
            rng,
            scale: None,
            offsets: [0.; V],
        })
    }

    fn model(&self, blocked: Option<Polarity>) -> TokenResult<NeuralTokenModel> {
        let mut graph = self.graph.clone();
        if let Some(sign) = blocked {
            for proposal in self.pools.iter().flatten().filter(|p| p.sign == sign) {
                if let Some(id) = proposal.edge {
                    graph.synapse_mut(id).unwrap().set_enabled(false);
                }
            }
        }
        let mut net = NeuralTokenModel::from_network_with_period(
            graph,
            self.input.clone(),
            self.output.clone(),
            NeuralTokenConfig {
                seed: self.cfg.seed,
                ..Default::default()
            },
            TICKS,
        )?;
        if self.scale.is_some() {
            net.initialize_cell_biases(self.output.iter().copied().zip(self.offsets).collect())?;
        }
        Ok(net)
    }

    fn collect(&self, offset: usize) -> TokenResult<Window> {
        let mut net = self.model(None)?;
        // This graph's port and interior IDs are contiguous. Check before
        // using them to index the step state.
        assert!(
            net.execution()
                .neuron_ids()
                .iter()
                .enumerate()
                .all(|(i, id)| id.get() == i as u64)
        );
        let mut stream = net.activity_stream(&[1.], trace()?)?;
        let mut cases = Vec::with_capacity(24);
        for sentence in corpus(self.cfg.shift) {
            stream.reset_sequence()?;
            let mut previous = None;
            for token in sentence {
                for _ in 0..TICKS {
                    stream.tick(Some(token))?;
                }
                let lane = stream.execution();
                if let Some((x, f)) = previous.take() {
                    cases.push((x, f, lane.outputs()[..V].to_vec()));
                }
                previous = Some((
                    lane.state().previous_outputs().to_vec(),
                    lane.outputs()[V..2 * V].to_vec(),
                ));
            }
        }
        // The negative control rotates later receptor samples between
        // sentences. All contemporaneous pairs (x,f) remain intact.
        let mut evidence = vec![vec![CenteredPairing::default(); POOL]; V];
        let mut deviations = [LocalResponse::default(); V];
        for (i, (x, f, _)) in cases.iter().enumerate() {
            let z = &cases[(i + 3 * offset) % cases.len()].2;
            for (j, pool) in self.pools.iter().enumerate() {
                if let Some(scale) = self.scale {
                    deviations[j].observe(&[], scale * z[j] - f[j])?;
                }
                for (p, e) in pool.iter().zip(&mut evidence[j]) {
                    e.observe(x[p.source.get() as usize], f[j], z[j])?;
                }
            }
        }
        Ok(Window {
            contacts: evidence,
            deviations,
        })
    }

    /// Replay *only* the recipient, epoch and polarity in the random arm.
    /// Source IDs, strengths and observations belong to the current graph.
    fn epoch(
        &mut self,
        offset: usize,
        replay: Option<&[Option<Polarity>; V]>,
    ) -> TokenResult<[Option<Polarity>; V]> {
        let Window {
            contacts: evidence,
            deviations,
        } = self.collect(offset)?;
        if self.scale.is_some() {
            for (b, w) in self.offsets.iter_mut().zip(deviations) {
                assert_eq!(w.samples(), 24);
                *b = w.adjusted_baseline(*b, 0.1, 0.5)?;
            }
        }
        let mut growth = [None; V];
        for (j, pool) in self.pools.iter_mut().enumerate() {
            let count = pool.iter().filter(|p| p.edge.is_some()).count();
            let selected = if let Some(signs) = replay {
                signs[j].map(|sign| {
                    let available: Vec<_> = pool
                        .iter()
                        .filter(|p| p.edge.is_none() && p.sign == sign)
                        .collect();
                    available[(self.rng.next_u64() % available.len() as u64) as usize].source
                })
            } else if count < CAPACITY {
                self.rule.select(
                    pool.iter()
                        .zip(&evidence[j])
                        .filter(|(p, _)| p.edge.is_none())
                        .map(|(p, e)| (p.source, p.sign, e.evidence())),
                )
            } else {
                None
            };
            for (p, e) in pool.iter_mut().zip(&evidence[j]) {
                if Some(p.source) == selected {
                    assert!(count < CAPACITY && p.edge.is_none());
                    let id = SynapseId(FIRST + (j * CAPACITY + count) as u64);
                    self.graph.add_synapse(Synapse::new(
                        id,
                        p.source,
                        self.output[j],
                        Weight::ZERO,
                        1,
                        true,
                    )?)?;
                    p.edge = Some(id);
                    growth[j] = Some(p.sign);
                }
                if let Some(id) = p.edge {
                    let syn = self.graph.synapse_mut(id).unwrap();
                    syn.set_weight(self.rule.updated(p.sign, e.evidence(), syn.weight()))?;
                }
            }
        }
        Ok(growth)
    }

    fn score(&self, epoch: usize, arm: &str) -> TokenResult<()> {
        self.score_columns(epoch, arm, false)
    }

    fn score_columns(&self, epoch: usize, arm: &str, currents: bool) -> TokenResult<()> {
        let extra = if currents {
            let offsets = self
                .offsets
                .iter()
                .map(f32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "\t{}\t{offsets}",
                self.scale.map_or_else(|| "off".into(), |a| a.to_string())
            )
        } else {
            String::new()
        };
        let block = match arm {
            "block-e" => Some(Polarity::Excitatory),
            "block-i" => Some(Polarity::Inhibitory),
            _ => None,
        };
        let model = self.model(block)?;
        let mut net = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
        let mut session = net.session(trace()?)?;
        let mut contacts = [0; 2];
        let mut live = [0; 2];
        for p in self.pools.iter().flatten() {
            if let Some(id) = p.edge {
                let b = usize::from(p.sign == Polarity::Inhibitory);
                contacts[b] += 1;
                live[b] += usize::from(self.graph.synapse(id).unwrap().weight() != Weight::ZERO);
            }
        }
        let push = |session: &mut NeuralTokenSession<'_>, token| -> TokenResult<Vec<f32>> {
            if arm == "no-write" {
                session.advance_without_trace_writes(token)?;
            } else {
                session.advance_token(token)?;
            }
            Ok(session.observe()?.logits)
        };
        for sentence in corpus(self.cfg.shift) {
            session.reset_sequence()?;
            let mut winners = Vec::new();
            let mut logits = Vec::new();
            for &given in &sentence[..3] {
                let row = push(&mut session, given)?;
                winners.push(winner(&row));
                logits.extend(row);
            }
            // A free run is exactly correct iff every greedy winner on its
            // reference prefix is unique and correct. Verify by actual feedback.
            let mut generated = Vec::new();
            session.reset_sequence()?;
            let mut current = sentence[0];
            for _ in 0..3 {
                let predicted = winner(&push(&mut session, current)?);
                generated.push(predicted);
                if predicted == V {
                    break;
                }
                current = predicted;
            }
            generated.resize(3, V);
            assert_eq!(generated == sentence[1..], winners == sentence[1..]);
            session.reset_sequence()?;
            push(&mut session, sentence[0])?;
            let verb = winner(&push(&mut session, sentence[1])?);
            let stop = if verb < V {
                winner(&push(&mut session, verb)?)
            } else {
                V
            };
            assert_eq!([verb, stop] == sentence[2..], winners[1..] == sentence[2..]);
            let cfg = self.cfg;
            let [row, _, target, _] = sentence;
            let fields = winners
                .iter()
                .chain(&generated)
                .chain(&[verb, stop])
                .chain(&contacts)
                .chain(&live)
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("\t");
            let raw = logits
                .iter()
                .map(f32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{}\t{}\t{}\t{}\t{epoch}\t{arm}\t{row}\t{}\t{target}\t{}\t{fields}\t{raw}{extra}",
                cfg.seed, cfg.gain, cfg.rate, cfg.shift, WORDS[row], WORDS[target]
            );
        }
        Ok(())
    }
}

fn winner(row: &[f32]) -> usize {
    assert_eq!(row.len(), V);
    assert!(row.iter().all(|x| x.is_finite()));
    let best = row.iter().copied().reduce(f32::max).unwrap();
    let mut ids = row.iter().enumerate().filter(|(_, x)| **x == best);
    let first = ids.next().unwrap().0;
    if ids.next().is_some() { V } else { first }
}

const HEADER: &str = "seed\tgain\trate\tshift\tepoch\tarm\trow\tnoun\ttarget\tword\tmodal\tverb\tstop\tfree_m\tfree_v\tfree_p\tafter_v\tafter_p\te\ti\tlive_e\tlive_i\tlogits";

/// Compare the existing intrinsic current with pure contact learning.
fn offset_trial(seed: u64, shift: usize, mode: &str, scale: &str) -> TokenResult<()> {
    let epochs = 256;
    let cfg = Config {
        seed,
        gain: 3,
        rate: 0.003,
        shift,
    };
    let mut local = Development::new(cfg)?;
    if scale != "off" {
        let a: f32 = scale.parse()?;
        if !(0.0..=1.0).contains(&a) {
            return Err("invalid offset scale".into());
        }
        local.scale = Some(a);
    }
    if !matches!(mode, "development" | "confirmation")
        || shift >= 8
        || (mode == "confirmation" && local.scale.is_none())
    {
        return Err("invalid local offset trial".into());
    }
    println!("{HEADER}\tscale\toffsets");
    let mut schedule = Vec::new();
    for _ in 0..epochs {
        schedule.push(local.epoch(0, None)?);
    }
    local.score_columns(
        epochs,
        if local.scale.is_some() {
            "local"
        } else {
            "fixed"
        },
        true,
    )?;
    if mode == "confirmation" {
        for arm in ["block-e", "block-i", "no-write"] {
            local.score_columns(epochs, arm, true)?;
        }
        local.offsets.fill(0.);
        local.score_columns(epochs, "zeroed", true)?;
        let mut random = Development::new(cfg)?;
        let mut independent = Development::new(cfg)?;
        let mut fixed = Development::new(cfg)?;
        random.scale = local.scale;
        independent.scale = local.scale;
        for (t, signs) in schedule.iter().enumerate() {
            assert_eq!(random.epoch(0, Some(signs))?, *signs);
            independent.epoch((t + 1) % 8, None)?;
            fixed.epoch(0, None)?;
        }
        random.score_columns(epochs, "random", true)?;
        independent.score_columns(epochs, "independent", true)?;
        fixed.score_columns(epochs, "fixed", true)?;
    }
    Ok(())
}

pub fn run(args: &[String]) -> TokenResult<()> {
    if let [option, seed, shift, mode, scale] = args
        && option == "offset"
    {
        return offset_trial(seed.parse()?, shift.parse()?, mode, scale);
    }
    let [seed, gain, rate, shift, arm] = args else {
        return Err("expected --local-pairing SEED GAIN RATE SHIFT (grid|EPOCHS)".into());
    };
    let cfg = Config {
        seed: seed.parse()?,
        gain: gain.parse()?,
        rate: rate.parse()?,
        shift: shift.parse()?,
    };
    let grid = arm == "grid";
    let epochs = if grid { 256 } else { arm.parse::<usize>()? };
    if cfg.shift >= 8 || !matches!(cfg.gain, 1..=3) || epochs == 0 {
        return Err("invalid experiment".into());
    }
    println!("{HEADER}");
    let mut local = Development::new(cfg)?;
    let mut schedule = Vec::new();
    for epoch in 1..=epochs {
        schedule.push(local.epoch(0, None)?);
        if grid && [16, 64, 256].contains(&epoch) {
            local.score(epoch, "local")?;
        }
    }
    if !grid {
        for arm in ["local", "block-e", "block-i", "no-write"] {
            local.score(epochs, arm)?;
        }
        let mut random = Development::new(cfg)?;
        let mut independent = Development::new(cfg)?;
        for (t, signs) in schedule.iter().enumerate() {
            assert_eq!(random.epoch(0, Some(signs))?, *signs);
            independent.epoch((t + 1) % 8, None)?;
        }
        random.score(epochs, "random")?;
        independent.score(epochs, "independent")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn config() -> Config {
        Config {
            seed: 15601,
            gain: 3,
            rate: 0.003,
            shift: 0,
        }
    }

    #[test]
    fn empty_outputs_grow_only_from_the_shared_pool() -> TokenResult<()> {
        let mut dev = Development::new(config())?;
        let mut random = Development::new(config())?;
        let base = dev.graph.synapse_count();
        for (pool, output) in dev.pools.iter().zip(&dev.output) {
            assert!(dev.graph.incoming_synapse_ids(*output).is_empty());
            assert_eq!(dev.graph.outgoing_synapse_ids(*output).len(), 16);
            assert!(pool.iter().all(|p| p.source.get() >= (2 * V) as u64));
            assert_eq!(
                pool.iter().map(|p| p.source).collect::<BTreeSet<_>>().len(),
                POOL
            );
        }
        let mut blank = dev.model(None)?;
        let mut session = blank.session(trace()?)?;
        for token in corpus(0)[0] {
            assert_eq!(session.push_token(token)?.logits, vec![0.; V]);
        }
        let mut total = 0;
        for _ in 0..18 {
            let added = dev.epoch(0, None)?;
            total += added.iter().flatten().count();
            assert_eq!(random.epoch(0, Some(&added))?, added);
        }
        assert!(total > 0 && total <= V * CAPACITY);
        for d in [&dev, &random] {
            assert_eq!(d.graph.synapse_count(), base + total);
            for (j, id) in d.output.iter().enumerate() {
                let contacts = d.graph.incoming_synapse_ids(*id);
                assert!(contacts.len() <= CAPACITY);
                for edge in contacts {
                    let s = d.graph.synapse(*edge).unwrap();
                    assert!(
                        d.pools[j]
                            .iter()
                            .any(|p| p.edge == Some(*edge) && p.source == s.pre())
                    );
                    assert!(s.weight().get() <= 0.5);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn stable_identity_ties_and_cue_control() -> TokenResult<()> {
        assert_eq!(winner(&[0.; V]), V);
        let dev = Development::new(config())?;
        let windows = dev.collect(0)?.contacts;
        let rotated = dev.collect(1)?.contacts;
        assert!(
            windows
                .iter()
                .flatten()
                .all(|w| w.evidence().samples() == 24)
        );
        assert_ne!(windows[8], rotated[8]);
        // Modal receptor at a fixed time is independent of which noun
        // preceded it. The verb receptor does change between sentences.
        assert_eq!(windows[16], rotated[16]);
        Ok(())
    }
}
