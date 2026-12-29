//! Factorial intervention on a single, completed formation history.
//! Only anatomical choices survive. Neither weights nor training observations
//! are passed into the joint phase.
use super::*;
use std::collections::BTreeSet;

pub(crate) const TEST: [u32; 4] = [1497, 3207, 1232, 5827];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    Both,
    PruneI,
    RefillE,
    PruneE,
    Excitatory,
    Inhibitory,
    Neither,
    Late,
    Zero,
    Fixed,
}

impl Plan {
    pub(crate) fn parse(s: &str) -> TokenResult<Self> {
        [
            Self::Both,
            Self::PruneI,
            Self::RefillE,
            Self::PruneE,
            Self::Excitatory,
            Self::Inhibitory,
            Self::Neither,
            Self::Late,
            Self::Zero,
            Self::Fixed,
        ]
        .into_iter()
        .find(|p| p.name() == s)
        .ok_or_else(|| "unknown polarity condition".into())
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::PruneI => "prune-i",
            Self::RefillE => "refill-e",
            Self::PruneE => "prune-e",
            Self::Excitatory => "excitatory",
            Self::Inhibitory => "inhibitory",
            Self::Neither => "neither",
            Self::Late => "late",
            Self::Zero => "zero",
            Self::Fixed => "fixed",
        }
    }

    pub(crate) fn local_steps(self) -> usize {
        match self {
            Self::Fixed | Self::Late | Self::Zero => 0,
            _ => WINDOWS,
        }
    }

    pub(crate) fn skipped(self) -> usize {
        if self == Self::Late { WINDOWS } else { 0 }
    }

    fn keep(self, sign: Polarity) -> bool {
        matches!(
            (self, sign),
            (Self::Both | Self::PruneI | Self::RefillE | Self::PruneE, _)
                | (Self::Excitatory, Polarity::Excitatory)
                | (Self::Inhibitory, Polarity::Inhibitory)
        )
    }

    /// Rewire only this receiver's projection before joint training.
    /// Use a separate stream so changing one row cannot affect the others.
    fn retrain(self, g: &Network, seed: u64, row: &mut Vec<Synapse>) -> TokenResult<()> {
        if row.is_empty() || !matches!(self, Self::PruneI | Self::PruneE | Self::RefillE) {
            return Ok(());
        }
        let mut rng = SplitMix64::new(seed ^ 0x6a37_82e4_b736_15ad ^ (row[0].post().get() << 32));
        let excited = |id| g.neuron(id).unwrap().polarity() == Polarity::Excitatory;
        let mut retained: BTreeSet<_> = row
            .iter()
            .map(Synapse::pre)
            .filter(|&x| excited(x))
            .collect();
        let inhibitory = row.len() - retained.len();
        if self == Self::RefillE {
            let mut free = (2 * V..2 * V + CORE)
                .map(|x| NeuronId(x as u64))
                .filter(|&x| excited(x) && !retained.contains(&x))
                .collect::<Vec<_>>();
            if free.len() < inhibitory {
                return Err("not enough unused E sources".into());
            }
            for syn in row.iter_mut().filter(|s| !excited(s.pre())) {
                let x = free.swap_remove((rng.next_u64() % free.len() as u64) as usize);
                *syn = Synapse::new(syn.id(), x, syn.post(), Weight::ZERO, 1, true)?;
            }
        } else if self == Self::PruneI {
            row.retain(|s| excited(s.pre()));
        } else {
            if retained.len() < inhibitory {
                return Err("cannot remove as many E contacts as I contacts".into());
            }
            for _ in 0..inhibitory {
                let index = (rng.next_u64() % retained.len() as u64) as usize;
                let x = *retained.iter().nth(index).unwrap();
                retained.remove(&x);
            }
            row.retain(|s| !excited(s.pre()) || retained.contains(&s.pre()));
        }
        Ok(())
    }

    /// Draw both candidate lists even when an experimental arm uses only one
    /// of them. The random sources must not depend on the condition examined.
    fn apply(self, seed: u64, g: &mut Network, rows: &str) -> TokenResult<()> {
        if self.local_steps() == 0 {
            return Err("no source transfer in this condition".into());
        }
        let mut lines = rows.lines();
        if lines.next() != Some("receiver\toffset\tcontacts") {
            return Err("invalid formation header".into());
        }
        let mut rng = SplitMix64::new(seed ^ 0xe2e1_645b_eadc_1457);
        let mut contacts = Vec::new();
        for j in 0..V {
            let line = lines.next().ok_or("missing receiver")?;
            let mut fields = line.split('\t');
            let receiver = fields.next().ok_or("missing id")?.parse::<usize>()?;
            let _offset = fields.next().ok_or("missing offset")?;
            let history = fields.next().ok_or("missing contacts")?;
            if receiver != j + V || fields.next().is_some() {
                return Err("unmatched port row".into());
            }
            let mut seen = BTreeSet::new();
            let mut prior = 0;
            let mut free = [Vec::new(), Vec::new()];
            for id in (2 * V)..(2 * V + CORE) {
                let src = NeuronId(id as u64);
                let sign = g.neuron(src).ok_or("missing core unit")?.polarity();
                free[usize::from(sign == Polarity::Inhibitory)].push(src);
            }
            if history.is_empty() {
                continue;
            }
            let mut row = Vec::new();
            for (slot, field) in history.split(',').enumerate() {
                let pieces = field.split(':').collect::<Vec<_>>();
                let [time, src, tag, _strength] = pieces.as_slice() else {
                    return Err("invalid entry".into());
                };
                let born = time.parse::<usize>()?;
                let source = src.parse::<usize>()?;
                if !(2 * V..2 * V + CORE).contains(&source)
                    || !seen.insert(source)
                    || !(prior + 1..=WINDOWS).contains(&born)
                {
                    return Err("invalid or duplicate local source".into());
                }
                prior = born;
                let local = NeuronId(source as u64);
                let sign = g.neuron(local).unwrap().polarity();
                let i = usize::from(sign == Polarity::Inhibitory);
                if *tag != ["E", "I"][i] {
                    return Err("wrong local polarity".into());
                }
                let index = (rng.next_u64() % free[i].len() as u64) as usize;
                let random = free[i].swap_remove(index);
                row.push(Synapse::new(
                    SynapseId(FIRST_NEW + (j * WINDOWS + slot) as u64),
                    if self.keep(sign) { local } else { random },
                    NeuronId(receiver as u64),
                    Weight::ZERO,
                    1,
                    true,
                )?);
            }
            self.retrain(g, seed, &mut row)?;
            contacts.extend(row);
        }
        if lines.next().is_some() {
            return Err("extra receivers".into());
        }
        let replace = g
            .synapses()
            .filter(|s| is_output(s.post()))
            .map(Synapse::id)
            .collect::<Vec<_>>();
        if replace.len() != 10800 {
            return Err("unexpected graph".into());
        }
        for id in replace {
            g.remove_synapse(id)?;
        }
        for syn in contacts {
            g.add_synapse(syn)?;
        }
        g.validate_indices()?;
        Ok(())
    }

    pub(crate) fn make(
        self,
        seed: u64,
        (mut graph, inputs, outputs): Base,
        archive: &Path,
        routing: nerva::runtime::iterative::RoutingConfig,
    ) -> TokenResult<NeuralTokenModel> {
        if self.local_steps() > 0 {
            self.apply(
                seed,
                &mut graph,
                &std::fs::read_to_string(archive.with_file_name(format!("{seed}.growth")))?,
            )?;
        } else if self != Self::Fixed {
            for syn in graph.synapses_mut().filter(|s| is_output(s.post())) {
                syn.set_weight(Weight::ZERO)?;
            }
        }
        let mut file = BufWriter::new(std::fs::File::create_new(
            archive.with_extension("channels"),
        )?);
        writeln!(file, "receiver\tcontacts")?;
        for &id in &outputs {
            write!(file, "{}\t", id.get())?;
            for (i, syn) in graph.incoming_synapses(id)?.enumerate() {
                if i > 0 {
                    write!(file, ",")?;
                }
                write!(
                    file,
                    "{}:{}:{}",
                    syn.id().get(),
                    syn.pre().get(),
                    syn.weight().get()
                )?;
            }
            writeln!(file)?;
        }
        file.flush()?;
        NeuralTokenModel::from_network_with_routing(
            graph,
            inputs,
            outputs,
            NeuralTokenConfig {
                temperature: 0.02,
                learning_rate: 0.008,
                seed,
                ..Default::default()
            },
            4,
            routing,
        )
    }
}

fn is_output(id: NeuronId) -> bool {
    (V as u64..(2 * V) as u64).contains(&id.get())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::density::Density;

    #[test]
    fn surgery_preserves_slots_and_zero_weight_on_an_unseen_receiver() -> TokenResult<()> {
        let mut history = "receiver\toffset\tcontacts\n".to_string();
        for j in V..V * 2 {
            history += &format!("{j}\t0\t1:270:E:0.1,2:274:I:0.01,4:278:E:0.4\n");
        }
        let base = Density::new(526, 2)?.build(17)?.0;
        for arm in [Plan::PruneI, Plan::RefillE, Plan::PruneE] {
            let mut g = base.clone();
            arm.apply(17, &mut g, &history)?;
            for j in V..V * 2 {
                let mut row = g
                    .incoming_synapses(NeuronId(j as u64))?
                    .map(|s| {
                        assert_eq!(s.weight(), Weight::ZERO);
                        let start = FIRST_NEW + ((j - V) * WINDOWS) as u64;
                        (s.id().get() - start, s.pre().get())
                    })
                    .collect::<Vec<_>>();
                row.sort_unstable();
                match arm {
                    Plan::PruneI => assert_eq!(row, [(0, 270), (2, 278)]),
                    Plan::RefillE => {
                        assert_eq!(row.len(), 3);
                        assert_eq!((row[0], row[2]), ((0, 270), (2, 278)));
                        assert_eq!(row[1].0, 1);
                        let x = row[1].1;
                        assert!(![270, 278].contains(&x));
                        assert_eq!(
                            g.neuron(NeuronId(x)).unwrap().polarity(),
                            Polarity::Excitatory
                        );
                    }
                    Plan::PruneE => {
                        assert_eq!(row.len(), 2);
                        assert!(row.contains(&(1, 274)));
                        assert!(row.contains(&(0, 270)) || row.contains(&(2, 278)));
                    }
                    _ => unreachable!(),
                }
            }
        }
        Ok(())
    }

    #[test]
    fn choice_is_by_sender_polarity_at_fixed_slots() -> TokenResult<()> {
        let mut history = "receiver\toffset\tcontacts\n".to_string();
        for id in V..V * 2 {
            history += &format!("{id}\t0.2\t1:270:E:0.1,3:274:I:0.5\n");
        }
        let seed = 501;
        let base = Density::new(526, 2)?.build(seed)?.0;
        let mut graphs = vec![];
        for arm in [
            Plan::Both,
            Plan::Neither,
            Plan::Excitatory,
            Plan::Inhibitory,
        ] {
            let mut g = base.clone();
            arm.apply(seed, &mut g, &history)?;
            assert_eq!(g.synapse_count(), 21200 + 2 * V);
            graphs.push(g);
        }
        let mut differ = 0;
        for syn in graphs[0].synapses() {
            if !is_output(syn.post()) {
                for g in &graphs {
                    assert_eq!(g.synapse(syn.id()), Some(syn));
                }
                continue;
            }
            let other = graphs[1].synapse(syn.id()).unwrap();
            let pos = syn.pre() == NeuronId(270);
            assert_eq!(syn.weight(), Weight::ZERO);
            assert_eq!(other.weight(), Weight::ZERO);
            assert_eq!(syn.post(), other.post());
            assert_eq!(
                graphs[2].synapse(syn.id()).unwrap(),
                if pos { syn } else { other }
            );
            assert_eq!(
                graphs[3].synapse(syn.id()).unwrap(),
                if pos { other } else { syn }
            );
            differ += usize::from(other.pre() != syn.pre());
        }
        assert!(differ > 0);
        for bad in ["1:270:I:0", "1:274:I:0", "4:270:E:0", "1:269:E:0"] {
            let mut g = base.clone();
            assert!(
                Plan::Both
                    .apply(seed, &mut g, &history.replacen("1:270:E:0.1", bad, 1))
                    .is_err()
            );
            assert!(g.synapses().eq(base.synapses()));
        }
        Ok(())
    }
}
