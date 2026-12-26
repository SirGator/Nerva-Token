//! H89. Select complete training stories before fitting a shared Fast readout.
use super::*;
use std::cmp::Reverse;

const POOL: usize = 48;
const INITIAL: usize = 4;
const BUDGET: usize = 12;
const CASES: usize = SEASONS.len() * ANIMALS.len();
type Counts = [usize; 16];
type Group = [[usize; LENGTH]; CASES];

fn splits() -> [Vec<Vec<usize>>; 3] {
    let mut pool = draw(89013);
    pool.extend(draw(89014));
    let mut validation = draw(89015);
    validation.truncate(12);
    let groups = [pool, validation, draw(89016)];
    let mut prefixes = BTreeSet::new();
    for story in groups.iter().flatten() {
        assert_eq!(story.len(), 64);
        assert!(prefixes.insert(&story[..16]));
    }
    groups
}

fn counts(story: &[usize]) -> Counts {
    let sentences = phrases();
    let mut out = [0; 16];
    for (i, sentence) in story.chunks_exact(4).enumerate() {
        let j = sentences.iter().position(|p| p == sentence).unwrap();
        out[j] += 1;
        if i < 4 {
            out[8 + j] += 4;
        }
    }
    out
}

fn distance(a: &Counts, b: &Counts) -> usize {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).sum()
}

fn shuffle(seed: u64) -> Vec<usize> {
    let mut order: Vec<_> = (0..POOL).collect();
    let mut rng = SplitMix64::new(890000 + seed);
    for k in (1..POOL).rev() {
        order.swap(k, (rng.next_u64() % (k as u64 + 1)) as usize);
    }
    order
}

struct Selector {
    order: Vec<usize>,
    pool: Vec<Counts>,
    validation: Vec<Counts>,
}

impl Selector {
    fn new(seed: u64, pool: &[Vec<usize>], validation: &[Vec<usize>]) -> Self {
        Self {
            order: shuffle(seed),
            pool: pool.iter().map(|s| counts(s)).collect(),
            validation: validation.iter().map(|s| counts(s)).collect(),
        }
    }

    fn diverse(&self) -> Vec<usize> {
        let mut chosen = self.order[..INITIAL].to_vec();
        while chosen.len() < BUDGET {
            let &next = self
                .order
                .iter()
                .filter(|i| !chosen.contains(i))
                .min_by_key(|&&i| {
                    Reverse(
                        chosen
                            .iter()
                            .map(|&j| distance(&self.pool[i], &self.pool[j]))
                            .min()
                            .unwrap(),
                    )
                })
                .unwrap();
            chosen.push(next);
        }
        chosen
    }

    fn nearest(&self, chosen: &mut Vec<usize>, goals: impl Iterator<Item = usize>) {
        for j in goals {
            let &next = self
                .order
                .iter()
                .filter(|i| !chosen.contains(i))
                .min_by_key(|&&i| distance(&self.pool[i], &self.validation[j]))
                .unwrap();
            chosen.push(next);
        }
    }
}

// H85 stores the shared zero-gap block once, then all stories by length.
// Restore corpus order before fitting, even when acquisition order differs.
fn fit(data: &[Example], chosen: &[usize]) -> TokenResult<Head> {
    const BLOCK: usize = LENGTH * CASES;
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for (i, chunk) in data.chunks_exact(BLOCK).enumerate() {
        if i == 0 || chosen.contains(&((i - 1) % POOL)) {
            for sample in chunk {
                rows.push(sample.outputs.clone());
                labels.push(sample.next);
            }
        }
    }
    assert_eq!(rows.len(), BLOCK * (1 + 2 * chosen.len()));
    Head::fit(&rows, &labels)
}

fn errors(group: &Group) -> (usize, usize) {
    let mut errors = (0, 0);
    for (i, words) in group.iter().enumerate() {
        let reference = target(i / ANIMALS.len(), i % ANIMALS.len());
        errors.0 += usize::from(*words != reference);
        errors.1 += words
            .iter()
            .zip(reference)
            .filter(|(a, b)| **a != *b)
            .count();
    }
    errors
}

fn report(
    model: &mut TokenModel,
    data: &[Example],
    chosen: &[usize],
    stories: &[Vec<usize>],
    prefix: &str,
) -> TokenResult<Vec<Group>> {
    let head = fit(data, chosen)?;
    let ids = chosen
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let mut groups = Vec::new();
    for (i, story) in stories.iter().enumerate() {
        let mut group = [[0; LENGTH]; CASES];
        for (index, row) in group.iter_mut().enumerate() {
            let cue = beginning(index / ANIMALS.len(), index % ANIMALS.len());
            let mut stream = prompt(model, Arm::Fast, &cue, story)?;
            *row = generate(&mut stream, &head)?;
        }
        let words = group.map(|row| row.map(|w| WORDS[w]).join(" ")).join("\t");
        println!("{prefix}\t{i}\t{ids}\t{words}");
        groups.push(group);
    }
    Ok(groups)
}

pub(super) fn run(seed: u64) -> TokenResult<()> {
    sized(seed, 128)
}

fn header() {
    println!(
        "seed\tneurons\tmode\tstage\tstory\tchosen\tWinter_Hund\tWinter_Hahn\tWinter_Frosch\tSommer_Hund\tSommer_Hahn\tSommer_Frosch"
    );
}

// Exploratory follow-up. Every larger subset extends the same random prefix.
pub(super) fn dose(seed: u64) -> TokenResult<()> {
    let [pool, _, test] = splits();
    let mut model = sized_graph(1000, seed)?;
    let data = examples(&mut model, Arm::Fast, &pool)?;
    let order = shuffle(seed);
    header();
    for n in [1, 2, 4, 8, 12] {
        report(
            &mut model,
            &data,
            &order[..n],
            &test,
            &format!("{seed}\t1000\tRandom\tDose{n}"),
        )?;
    }
    Ok(())
}

pub(super) fn sized(seed: u64, width: u64) -> TokenResult<()> {
    if !matches!(width, 128 | 256 | 1000) {
        return Err("expected 128, 256 or 1000 neurons".into());
    }
    let [pool, validation, test] = splits();
    let mut model = sized_graph(width, seed)?;
    let data = examples(&mut model, Arm::Fast, &pool)?;
    let selector = Selector::new(seed, &pool, &validation);
    let mut nearest = selector.order[..INITIAL].to_vec();
    let mut adaptive = nearest.clone();
    selector.nearest(&mut nearest, 0..BUDGET - INITIAL);
    header();
    for n in [4, 8] {
        assert_eq!(adaptive.len(), n);
        let groups = report(
            &mut model,
            &data,
            &adaptive,
            &validation,
            &format!("{seed}\t{width}\tAdaptive\tVal{n}"),
        )?;
        let mut rank: Vec<_> = (0..groups.len()).collect();
        rank.sort_by_key(|&j| Reverse(errors(&groups[j])));
        selector.nearest(&mut adaptive, rank.into_iter().take(4));
    }
    // No test outcome is available when the subsets above are determined.
    for (name, chosen) in [
        ("Random", selector.order[..BUDGET].to_vec()),
        ("Diverse", selector.diverse()),
        ("Nearest", nearest),
        ("Adaptive", adaptive),
        ("Full", (0..POOL).collect()),
    ] {
        report(
            &mut model,
            &data,
            &chosen,
            &test,
            &format!("{seed}\t{width}\t{name}\tTest"),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subsets_are_distinct_with_a_common_start_and_matched_training_counts() {
        let [pool, validation, test] = splits();
        assert_eq!((pool.len(), validation.len(), test.len()), (48, 12, 24));
        let s = Selector::new(12901, &pool, &validation);
        let mut near = s.order[..INITIAL].to_vec();
        s.nearest(&mut near, (0..4).chain(0..4));
        for subset in [s.order[..BUDGET].to_vec(), s.diverse(), near] {
            assert_eq!(subset[..INITIAL], s.order[..INITIAL]);
            assert_eq!(subset.len(), BUDGET);
            assert_eq!(subset.iter().collect::<BTreeSet<_>>().len(), BUDGET);
        }
        let sentences = phrases();
        let a = counts(&sentences[0].repeat(16));
        let b = counts(&sentences[1].repeat(16));
        assert_eq!(distance(&a, &b), 64);
    }

    #[test]
    fn cached_subset_matches_an_independent_fit_at_both_lengths() -> TokenResult<()> {
        let [pool, _, test] = splits();
        let mut m = sized_graph(32, 12901)?;
        let data = examples(&mut m, Arm::Fast, &pool)?;
        let reused = fit(&data, &[47, 7, 0])?;
        let selected = [0, 7, 47].map(|i| pool[i].clone());
        let direct = train(&examples(&mut m, Arm::Fast, &selected)?, Fit::Full)?;
        for story in &test[..2] {
            let stream = prompt(&mut m, Arm::Fast, &beginning(0, 0), story)?;
            let h = stream.execution().outputs();
            assert_eq!(reused.scores(h), direct.scores(h));
        }
        Ok(())
    }
}
