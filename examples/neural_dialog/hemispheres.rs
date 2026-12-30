//! Structural controls for the architecture study. Export untrained direct graphs.
//! Only the recurrent sources change. No partition survives inside the runtime.
use super::*;
use nerva::core::{Network, NeuronId, Synapse};
use std::collections::{BTreeMap, BTreeSet};

const ABC: &str = "ABCDEF12?|.XYMNGH!=UVST";
const CORE: usize = 240;
const DEGREE: usize = 12;
const OFFSET: usize = 2 * ABC.len();
const GROUPS: [usize; 7] = [1, 2, 3, 4, 6, 8, 16];

type Contact = (NeuronId, NeuronId);

fn index(id: NeuronId) -> usize {
    id.get() as usize - OFFSET
}

/// Randomize positions independently within each group. Keep the permutation
/// for all bridge budgets so that unchanged slots keep both endpoints.
fn ring(seed: u64, h: usize, b: usize) -> TokenResult<Vec<Contact>> {
    if !GROUPS.contains(&h) || !matches!(b, 0 | 1 | 3 | 6) || (h == 1 && b != 0) {
        return Err("unsupported hemisphere count or bridge budget".into());
    }
    let size = CORE / h;
    let mut order: Vec<_> = (OFFSET..OFFSET + CORE)
        .map(|i| NeuronId(i as u64))
        .collect();
    let mut draws = SplitMix64::new(seed ^ 0xb29c_17ee_ab04_9035);
    for group in order.chunks_exact_mut(size) {
        shuffle(&mut SplitMix64::new(draws.next_u64()), group);
    }
    let mut pairs = Vec::with_capacity(CORE * DEGREE);
    for (i, &to) in order.iter().enumerate() {
        let (g, t) = (i / size, i % size);
        for slot in 0..DEGREE {
            let (origin, shift) = if slot < DEGREE - b {
                (g, slot + 1)
            } else {
                ((g + h - 1) % h, DEGREE - 1 - slot)
            };
            let from = order[origin * size + (t + shift) % size];
            pairs.push((from, to));
        }
    }
    pairs.sort_by_key(|p| p.1);
    Ok(pairs)
}

/// Switch two sources within one directed group pair and polarity class.
/// Every proposal preserves both degree sequences and each target's sign counts.
fn switch_sources(
    graph: &Network,
    pairs: &mut [Contact],
    h: usize,
    seed: u64,
) -> TokenResult<(usize, usize)> {
    let size = CORE / h;
    let mut bins = BTreeMap::<_, Vec<usize>>::new();
    for (i, &(s, t)) in pairs.iter().enumerate() {
        let sign = graph.neuron(s).ok_or("missing source")?.polarity().sign();
        bins.entry((index(s) / size, index(t) / size, sign < 0.))
            .or_default()
            .push(i);
    }
    let mut used: BTreeSet<_> = pairs.iter().copied().collect();
    if used.len() != pairs.len() {
        return Err("duplicate initial contacts".into());
    }
    let mut rng = SplitMix64::new(seed);
    let mut accepted = 0;
    for ids in bins.values() {
        for _ in 0..10 * ids.len() {
            let i = ids[(rng.next_u64() % ids.len() as u64) as usize];
            let j = ids[(rng.next_u64() % ids.len() as u64) as usize];
            let ((a, x), (b, y)) = (pairs[i], pairs[j]);
            if a == y || b == x || used.contains(&(a, y)) || used.contains(&(b, x)) {
                continue;
            }
            used.remove(&(a, x));
            used.remove(&(b, y));
            used.insert((a, y));
            used.insert((b, x));
            pairs[i] = (b, x);
            pairs[j] = (a, y);
            accepted += 1;
        }
    }
    Ok((accepted, 10 * pairs.len() - accepted))
}

fn install(graph: &mut Network, contacts: &[Contact]) -> TokenResult<()> {
    let mut slots: Vec<_> = graph
        .synapses()
        .filter(|e| e.pre().get() >= OFFSET as u64 && e.post().get() >= OFFSET as u64)
        .map(|e| (e.post(), e.id()))
        .collect();
    slots.sort_unstable();
    let mut seen = BTreeSet::new();
    if graph.neuron_count() != CORE + OFFSET
        || slots.len() != CORE * DEGREE
        || slots.len() != contacts.len()
        || slots.iter().zip(contacts).any(|(&(dst, _), &(s, t))| {
            t != dst
                || s == t
                || s.get() < OFFSET as u64
                || graph.neuron(s).is_none()
                || !seen.insert((s, t))
        })
    {
        return Err("invalid recurrent slots".into());
    }
    // Remove all originals first, so that no transient duplicate is created.
    let saved = slots
        .iter()
        .map(|&(_, id)| graph.remove_synapse(id))
        .collect::<Result<Vec<_>, _>>()?;
    for (old, &(from, to)) in saved.into_iter().zip(contacts) {
        graph.add_synapse(Synapse::new(
            old.id(),
            from,
            to,
            old.weight(),
            old.delay_us(),
            old.is_plastic(),
        )?)?;
    }
    graph.validate_indices()?;
    Ok(())
}

fn export(seed: u64, h: usize, b: usize, mode: &str) -> TokenResult<(Vec<u8>, (usize, usize))> {
    let setup = Recipe {
        seed,
        core: CORE,
        degree: 2 * DEGREE,
        epochs: 16,
        batch: 24,
        merges: 0,
        ticks: 1,
        initial_memory: 0.3,
        rate: 0.005,
        bias_adam: Some(1.0),
        cell_gate: Some(UpdateGate {
            recurrent: -4.,
            input: 8.,
            bias: -0.5,
        }),
        writes: Writes::parse(&["0.65", "-0.5", "12", "-6", "-12"].map(String::from))?,
        plastic: false,
        separate_spaces: false,
        cuda_padding: 0,
        slow: None,
        slow_drift: None,
    };
    if !GROUPS.contains(&h) || (mode == "labels" && b != 0) {
        return Err("invalid partition label".into());
    }
    let mut contacts = ring(seed, if mode == "labels" { 1 } else { h }, b)?;
    let mut switches = (0, 0);
    let model = setup.build_with_projection(ABC.len(), |graph, _| {
        let draw = match mode {
            "ring" | "labels" => None,
            "swap1" => Some(0x9358_a7dc_7f0e_99cf),
            "swap2" => Some(0x2a03_49d4_7718_f987),
            _ => return Err("expected ring, labels, swap1 or swap2".into()),
        };
        if let Some(stream) = draw {
            switches = switch_sources(graph, &mut contacts, h, seed ^ stream)?;
        }
        install(graph, &contacts)
    })?;
    let mut bytes = vec![];
    setup.writes.export(
        &model.inference_checkpoint()?,
        &Tokenizer::from_text(ABC),
        &mut bytes,
    )?;
    Ok((bytes, switches))
}

pub(crate) fn run(args: &[String]) -> TokenResult<()> {
    let [seed, h, b, mode, file] = args else {
        return Err("expected hemispheres SEED H B ring|labels|swap1|swap2 FILE.nvt".into());
    };
    let (bytes, (accepted, rejected)) = export(seed.parse()?, h.parse()?, b.parse()?, mode)?;
    File::create_new(file)?.write_all(&bytes)?;
    println!("{accepted}\t{rejected}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn degrees(edges: &[Contact], h: usize, b: usize) {
        assert_eq!(edges.len(), CORE * DEGREE);
        assert_eq!(edges.iter().collect::<BTreeSet<_>>().len(), edges.len());
        let size = CORE / h;
        let mut counts = [[0; 4]; CORE];
        for &(s, t) in edges {
            assert_ne!(s, t);
            let (i, j) = (index(s), index(t));
            let external = (i / size != j / size) as usize;
            if external == 1 {
                assert_eq!((i / size + 1) % h, j / size);
            }
            counts[i][external] += 1;
            counts[j][external + 2] += 1;
        }
        assert!(counts.iter().all(|v| *v == [DEGREE - b, b, DEGREE - b, b]));
    }

    #[test]
    fn all_twenty_five_budgets_survive_serialization_and_source_switches() -> TokenResult<()> {
        let mut n = 0;
        for h in GROUPS {
            for b in [0, 1, 3, 6] {
                if h == 1 && b != 0 {
                    continue;
                }
                n += 1;
                let mut reference = None;
                for mode in ["ring", "swap1", "swap2"] {
                    let (raw, (accepted, rejected)) = export(19080, h, b, mode)?;
                    assert_eq!(
                        accepted + rejected,
                        if mode == "ring" {
                            0
                        } else {
                            10 * CORE * DEGREE
                        }
                    );
                    let (_, cp, alphabet) = Writes::read(raw.as_slice())?;
                    assert_eq!(alphabet.vocab_size(), ABC.len());
                    let model = NeuralTokenInference::from_checkpoint(&cp)?;
                    let g = model.execution().network();
                    g.validate_indices()?;
                    assert_eq!(g.neuron_count(), 286);
                    assert_eq!(g.synapse_count(), 4053);
                    let mut edges = vec![];
                    let mut slots = BTreeMap::new();
                    for e in g.synapses() {
                        assert!(e.is_enabled() && e.is_plastic() && e.delay_us() == 1);
                        if e.pre().get() >= OFFSET as u64 && e.post().get() >= OFFSET as u64 {
                            edges.push((e.pre(), e.post()));
                            let polarity = g.neuron(e.pre()).unwrap().polarity();
                            slots.insert(e.id(), (e.post(), polarity, e.weight()));
                        }
                    }
                    degrees(&edges, h, b);
                    assert_eq!(reference.get_or_insert_with(|| slots.clone()), &slots);
                }
            }
        }
        assert_eq!(n, 25);
        Ok(())
    }

    #[test]
    fn labeling_leaves_every_byte_intact_and_repeats_are_exact() -> TokenResult<()> {
        let base = export(19080, 1, 0, "ring")?;
        for h in GROUPS {
            assert_eq!(base, export(19080, h, 0, "labels")?);
        }
        let run = export(19080, 16, 3, "swap1")?;
        assert_eq!(run, export(19080, 16, 3, "swap1")?);
        assert_ne!(run.0, export(19080, 16, 3, "swap2")?.0);
        Ok(())
    }

    #[test]
    fn reject_invalid_counts_self_edges_missing_ports_and_repeats() -> TokenResult<()> {
        for (h, b) in [(0, 0), (1, 1), (3, 2), (4, 12), (12, 0), (32, 6)] {
            assert!(ring(1, h, b).is_err());
        }
        assert!(export(1, 2, 1, "labels").is_err());
        assert!(export(1, 2, 1, "unknown").is_err());
        let setup = RegionalContacts {
            input_to_core: 552,
            output_to_core: 69,
            core_to_core: 2880,
            core_to_output: 552,
        };
        let (mut g, _, _) = NeuralTokenModel::regional_graph(CORE + OFFSET, ABC.len(), setup, 1)?;
        let mut edges = ring(1, 16, 3)?;
        for bad in [edges[0].1, edges[1].0, NeuronId(0), NeuronId(500)] {
            edges[0].0 = bad;
            assert!(install(&mut g, &edges).is_err());
            assert_eq!(g.synapse_count(), 4053);
        }
        assert!(install(&mut g, &edges[1..]).is_err());
        Ok(())
    }
}
