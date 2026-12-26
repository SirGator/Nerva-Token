use super::*;

// H94. Each of four fields has one fixed padding value and two varying
// alternatives. All four responses must be generated even for load one.
const CUES: [[&str; 3]; 4] = [
    ["Frosch", "Hund", "Hahn"],
    ["Draußen", "Winter", "Sommer"],
    ["Kind", "Licht", "Tor"],
    ["Bach", "Ast", "Rad"],
];
const ANSWERS: [[&str; 3]; 4] = [
    ["quakt", "bellt", "kräht"],
    ["ist", "schneit", "donnert"],
    ["lacht", "flackert", "knarrt"],
    ["rauscht", "knackt", "rollt"],
];
const GAPS: [usize; 3] = [16, 64, 128];
const COUNT: usize = 6;

#[derive(Clone, Copy)]
struct Case([usize; 4]);

fn cases() -> impl Iterator<Item = Case> {
    (1..81).map(|code: usize| Case(std::array::from_fn(|i| code / 3usize.pow(i as u32) % 3)))
}

impl Case {
    fn load(self) -> usize {
        self.0.iter().filter(|&&v| v != 0).count()
    }

    fn withheld(self) -> bool {
        let [a, b, c, d] = self.0;
        a != 0 && c != 0 && a == b && c == d
    }

    fn weight(self, transfer: bool) -> usize {
        match (self.load(), transfer) {
            (1, _) => 12,
            (2, _) => 4,
            (3, _) => 3,
            (4, false) => 6,
            (4, true) if self.withheld() => 0,
            (4, true) => 8,
            _ => unreachable!(),
        }
    }

    fn answers(self, rotate: bool) -> [usize; LENGTH] {
        let mut words = self.words(ANSWERS);
        if rotate {
            words.rotate_left(4);
        }
        std::array::from_fn(|i| words[i])
    }

    fn words(self, table: [[&str; 3]; 4]) -> [usize; 8] {
        let mut words = [id("."); 8];
        for (i, value) in self.0.into_iter().enumerate() {
            words[2 * i] = id(table[i][value]);
        }
        words
    }
}

// Balanced distractors never supply a cue or an answer. The first 16
// tokens distinguish all texts, so the shorter splits stay disjoint.
fn texts() -> Vec<Vec<usize>> {
    let mut random = SplitMix64::new(94100);
    let mut starts = BTreeSet::new();
    let mut texts = Vec::new();
    let phrases = [["Zweig", "wippt"], ["Schild", "wackelt"]].map(|p| p.map(id));
    while texts.len() < COUNT * 2 {
        let mut text = Vec::new();
        for _ in 0..8 {
            let mut ids = [0, 0, 0, 0, 1, 1, 1, 1];
            for k in (1..8).rev() {
                ids.swap(k, (random.next_u64() % (k as u64 + 1)) as usize);
            }
            text.extend(ids.into_iter().flat_map(|i| phrases[i]));
        }
        if starts.insert(text[..16].to_vec()) {
            texts.push(text);
        }
    }
    texts
}

pub(super) fn run(seed: u64, rotate: bool) -> TokenResult<()> {
    let mut model = sized_graph(256, seed)?;
    let texts = texts();
    let (training, test) = texts.split_at(COUNT);
    let mut examples = Vec::new();
    for case in cases() {
        for gap in GAPS {
            for text in training {
                let mut stream = prompt(&mut model, Arm::Fast, &case.words(CUES), &text[..gap])?;
                for (i, target) in case.answers(rotate).into_iter().enumerate() {
                    examples.push((case, stream.execution().outputs().to_vec(), target));
                    if i + 1 < LENGTH {
                        present(&mut stream, target)?;
                    }
                }
            }
        }
    }
    println!("seed\tfit\tload\tgap\tstory\tfields\tgenerated");
    for (fit, transfer) in [("Full", false), ("Transfer", true)] {
        let fit = if rotate {
            format!("{fit}Rotated")
        } else {
            fit.to_owned()
        };
        let mut rows = Vec::new();
        let mut labels = Vec::new();
        for (case, row, label) in &examples {
            for _ in 0..case.weight(transfer) {
                rows.push(row.clone());
                labels.push(*label);
            }
        }
        let head = Head::fit(&rows, &labels)?;
        for case in cases().filter(|c| !transfer || c.withheld()) {
            let fields: String = case
                .0
                .map(|v| char::from(b'0' + v as u8))
                .into_iter()
                .collect();
            let load = case.load();
            for gap in GAPS {
                for (story, text) in test.iter().enumerate() {
                    let mut stream =
                        prompt(&mut model, Arm::Fast, &case.words(CUES), &text[..gap])?;
                    let generated = generate(&mut stream, &head)?.map(|w| WORDS[w]).join(" ");
                    println!("{seed}\t{fit}\t{load}\t{gap}\t{story}\t{fields}\t{generated}");
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_fits_balance_load_and_exclude_exactly_the_intended_cases() {
        for transfer in [false, true] {
            let mut weights = [0; 4];
            for case in cases() {
                weights[case.load() - 1] += case.weight(transfer);
                assert_eq!(case.weight(transfer) == 0, transfer && case.withheld());
            }
            assert_eq!(weights, [96; 4]);
        }
        assert_eq!(cases().filter(|c| c.withheld()).count(), 4);
    }

    #[test]
    fn rotation_moves_answers_and_preserves_punctuation() {
        for case in cases() {
            let [a, _, b, _, c, _, d] = case.answers(false);
            let dot = id(".");
            assert_eq!(case.answers(true), [c, dot, d, dot, a, dot, b]);
        }
    }

    #[test]
    fn filler_splits_are_disjoint_at_all_delays_and_never_mention_the_answers() {
        let texts = texts();
        let reserved: BTreeSet<_> = CUES.into_iter().chain(ANSWERS).flatten().map(id).collect();
        for gap in GAPS {
            assert_eq!(
                texts
                    .iter()
                    .map(|t| &t[..gap])
                    .collect::<BTreeSet<_>>()
                    .len(),
                COUNT * 2
            );
        }
        assert!(texts.iter().flatten().all(|w| !reserved.contains(w)));
    }
}
