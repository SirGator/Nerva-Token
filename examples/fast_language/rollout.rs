use crate::{corpus, pair_scores::VERB};
use nerva_token::{ActivityTrace, TokenModel, TokenResult};

const K: usize = 4;
const ANIMAL: usize = 10;

pub fn rollout(
    model: &mut TokenModel,
    rule: ActivityTrace,
    stories: &[Vec<usize>],
) -> TokenResult<[usize; 3]> {
    let mut correct = Vec::with_capacity(stories.len());
    let mut endings = 0;
    for story in stories {
        model.reset_state()?;
        model.clear_synaptic_trace();
        let mut stream = model.activity_stream(&[1.; K], rule)?;
        for &token in &story[..ANIMAL] {
            for tick in 0..K {
                stream.tick((tick == 0).then_some(token))?;
            }
        }
        let mut input = story[ANIMAL];
        let mut verb_hit = false;
        // Feed the chosen token back as the *next* input. The output cells'
        // own sub-token feedback is part of every tick independently.
        for at in ANIMAL + 1..story.len() {
            for tick in 0..K {
                stream.tick((tick == 0).then_some(input))?;
            }
            input = stream
                .observe()?
                .logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("nonempty vocabulary")
                .0;
            if at == VERB {
                verb_hit = input == story[VERB];
            }
            if input == corpus::EOS {
                endings += usize::from(at == story.len() - 1);
                break;
            }
        }
        correct.push(verb_hit);
    }
    Ok([
        correct.iter().filter(|&&b| b).count(),
        correct.chunks_exact(2).filter(|p| p[0] && p[1]).count(),
        endings,
    ])
}
