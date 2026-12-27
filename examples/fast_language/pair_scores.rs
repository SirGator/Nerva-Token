use nerva_token::{ActivityTrace, SequenceReport, TokenModel, TokenResult, TokenStep};

pub const VERB: usize = 19;

struct Verb {
    correct: bool,
    choice: usize,
    restricted: bool,
    margin: f64,
}

fn next_token(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

pub struct PairScores {
    pub report: SequenceReport,
    pub verb_nll: f64,
    pub verbs: usize,
    pub restricted: usize,
    pub paired: usize,
    pub preferred: usize,
    pub assigned: usize,
    pub switched: usize,
}

pub fn measure(
    model: &mut TokenModel,
    stories: &[Vec<usize>],
    rule: ActivityTrace,
    verbs: &[usize],
) -> TokenResult<PairScores> {
    measure_observed(model, stories, rule, verbs, |_| {})
}

pub fn measure_observed(
    model: &mut TokenModel,
    stories: &[Vec<usize>],
    rule: ActivityTrace,
    verbs: &[usize],
    mut observe: impl FnMut(&TokenStep),
) -> TokenResult<PairScores> {
    let mut predictions = Vec::new();
    let mut verb_nll = 0.0;
    let report =
        model.evaluate_activity_language_observed(rule, stories, |position, target, step| {
            observe(step);
            if position != VERB {
                return;
            }
            let other = stories[predictions.len() ^ 1][VERB];
            let choice = next_token(&step.logits);
            let best_verb = verbs
                .iter()
                .copied()
                .max_by(|&a, &b| step.logits[a].total_cmp(&step.logits[b]));
            let target_logit = f64::from(step.logits[target]);
            let maximum = f64::from(step.logits[choice]);
            verb_nll += maximum - target_logit
                + step
                    .logits
                    .iter()
                    .map(|&x| (f64::from(x) - maximum).exp())
                    .sum::<f64>()
                    .ln();
            predictions.push(Verb {
                correct: choice == target,
                choice,
                restricted: best_verb == Some(target),
                margin: target_logit - f64::from(step.logits[other]),
            });
        })?;
    let hits = predictions.iter().filter(|v| v.correct).count();
    let restricted = predictions.iter().filter(|v| v.restricted).count();
    let mut paired = 0;
    let mut preferred = 0;
    let mut assigned = 0;
    let mut switched = 0;
    for pair in predictions.chunks_exact(2) {
        paired += usize::from(pair.iter().all(|v| v.correct));
        preferred += usize::from(pair.iter().all(|v| v.margin > 0.));
        assigned += usize::from(pair[0].margin + pair[1].margin > 0.);
        switched += usize::from(pair[0].choice != pair[1].choice);
    }
    Ok(PairScores {
        report,
        verb_nll: verb_nll / predictions.len() as f64,
        verbs: hits,
        restricted,
        paired,
        preferred,
        assigned,
        switched,
    })
}
