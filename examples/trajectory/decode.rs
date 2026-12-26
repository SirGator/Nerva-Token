//! H83 diagnostic only. No target, classifier or decoded value feeds the stream.
use super::*;

struct Sample {
    fold: usize,
    old: usize,
    new: usize,
    views: [Vec<f32>; 3],
}

fn context(index: usize) -> [usize; 3] {
    [index % 3, (index / 3) % 3, index / 9]
}

fn present(stream: &mut EventStream<'_>, token: usize) -> TokenResult<()> {
    stream.tick(Some(token))?;
    for _ in 1..4 {
        stream.tick(None)?;
    }
    Ok(())
}

// The three alternative endings of each prefix must be in the same fold.
// Each binding is in presentation order, with the first key rotated.
fn samples(model: &mut TokenModel, cfg: Config, kind: &str) -> TokenResult<Vec<Sample>> {
    let mut data = Vec::new();
    for i in 0..27 {
        let [a, b, c] = context(i);
        let fold = (a + b + c) % 3;
        let filler = noise(11800 + i as u64, kind == "Periodic");
        for first in 0..4 {
            for old in 0..3 {
                let mut values = [old, a, b, c];
                values.rotate_right(first);
                let mut prefix = bindings(&values, first).to_vec();
                assert_eq!(prefix[1], old);
                if kind != "Immediate" {
                    prefix.extend(&filler);
                }
                prefix.push(prefix[0]);
                for new in 0..3 {
                    let mut lane = Lane::new(model, cfg)?;
                    let Runner::Stream(stream) = &mut lane.runner else {
                        return Err("decoding requires an event stream".into());
                    };
                    for &id in &prefix {
                        present(stream, id)?;
                    }
                    let before = stream.execution().outputs().to_vec();
                    present(stream, new)?;
                    let after = stream.execution().outputs().to_vec();
                    let gains = stream
                        .peak_write_gains()
                        .ok_or("missing forecast")?
                        .to_vec();
                    data.push(Sample {
                        fold,
                        old,
                        new,
                        views: [before, after, gains],
                    });
                }
                let last = &data[data.len() - 3..];
                assert!(last.iter().all(|s| s.views[0] == last[0].views[0]));
            }
        }
    }
    Ok(data)
}

struct Decoders {
    old: Head,
    new: Head,
    direct: Head,
}

impl Decoders {
    fn fit(samples: &[Sample], view: usize, held_out: usize) -> TokenResult<Self> {
        let mut rows = Vec::new();
        let mut old = Vec::new();
        let mut new = Vec::new();
        let mut change = Vec::new();
        for s in samples.iter().filter(|s| s.fold != held_out) {
            rows.push(s.views[view].clone());
            old.push(s.old);
            new.push(s.new);
            change.push(usize::from(s.old != s.new));
        }
        assert_eq!(rows.len(), 648);
        let old = Head::fit(&rows, &old)?;
        let new = Head::fit(&rows, &new)?;
        // Double the weight of repeats only for the binary classifier.
        for i in 0..rows.len() {
            if change[i] == 0 {
                rows.push(rows[i].clone());
                change.push(0);
            }
        }
        assert_eq!(rows.len(), 864);
        let direct = Head::fit(&rows, &change)?;
        Ok(Self { old, new, direct })
    }
}

pub(crate) fn run(seed: u64) -> TokenResult<()> {
    let (mut model, _, gate) = setup(seed)?;
    let cfg = Config {
        arm: Arm::Timing(timing::Condition {
            mode: timing::Mode::Observe,
            overlap: false,
            inhibition: false,
        }),
        gate,
        scale: 0.65,
        threshold: 0.,
    };
    println!(
        "seed\tkind\tfeature\ttrials\told\tnew\tdirect_same\tdirect_change\tcompare_same\tcompare_change"
    );
    for kind in ["Immediate", "Mixed", "Periodic"] {
        let data = samples(&mut model, cfg, kind)?;
        for (view, name) in ["Before", "After", "Gains"].iter().enumerate() {
            let (mut old, mut new) = (0, 0);
            let mut direct = [0; 2];
            let mut compare = [0; 2];
            let mut counts = [0; 2];
            for fold in 0..3 {
                let heads = Decoders::fit(&data, view, fold)?;
                for s in data.iter().filter(|s| s.fold == fold) {
                    let x = &s.views[view];
                    let a = heads.old.predict(x);
                    let b = heads.new.predict(x);
                    let scores = heads.direct.scores(x);
                    let change = s.old != s.new;
                    let k = usize::from(change);
                    counts[k] += 1;
                    old += usize::from(a == s.old);
                    new += usize::from(b == s.new);
                    direct[k] += usize::from((scores[1] > scores[0]) == change);
                    compare[k] += usize::from((a != b) == change);
                }
            }
            assert_eq!(counts, [324, 648]);
            if view == 0 {
                assert_eq!(new, 324);
                for [same, different] in [direct, compare] {
                    assert_eq!(2 * same + different, 648);
                }
            }
            println!(
                "{seed}\t{kind}\t{name}\t{}\t{old}\t{new}\t{}\t{}\t{}\t{}",
                data.len(),
                direct[0],
                direct[1],
                compare[0],
                compare[1]
            );
        }
    }
    Ok(())
}

#[test]
fn each_context_fold_covers_every_pair_of_other_values_once() {
    let mut seen = std::collections::BTreeSet::new();
    for i in 0..27 {
        let [a, b, c] = context(i);
        let fold = (a + b + c) % 3;
        for (idx, pair) in [(a, b), (b, c), (a, c)].into_iter().enumerate() {
            assert!(seen.insert((fold, idx, pair)));
        }
    }
    assert_eq!(seen.len(), 81);
}
