//! Test the exact saved graph and tokenizer from a book trial on validation data.
use super::{Instant, Library, Path, TokenResult, top, trace};
use nerva::compute::CudaCompute;
use nerva_token::{NeuralTokenCheckpoint, NeuralTokenInference};
use std::io::BufReader;

pub(super) fn compare(index: usize, dir: &Path, file: &Path) -> TokenResult<()> {
    let (checkpoint, tokenizer) =
        NeuralTokenCheckpoint::read_with_tokenizer(BufReader::new(std::fs::File::open(file)?))?;
    let data = Library::load(dir, false)?;
    if tokenizer != data.tokenizer {
        return Err("unmatched validation encoding".into());
    }
    let mut model = NeuralTokenInference::from_checkpoint(&checkpoint)?;
    let rule = trace()?;
    let gpu = CudaCompute::new(index)?
        .with_activity_block_threads(128)?
        .with_activity_row_lanes(16)?;
    println!("book\tbackend\tbatch\ttargets\tnll\thits\tchanged\tmax_logit_error\tseconds");
    for (book, rows) in data.valid {
        let mut reference = Vec::new();
        let mut hits = 0usize;
        let start = Instant::now();
        let cpu = model.evaluate_activity_language_observed(rule, &rows, |i, t, s| {
            hits += usize::from(top(&s.logits) == t);
            reference.push((i, t, s.logits.clone()));
        })?;
        println!(
            "{book}\tcpu\t1\t{}\t{:.9}\t{hits}\t0\t0\t{:.6}",
            cpu.tokens,
            cpu.loss,
            start.elapsed().as_secs_f64()
        );
        let mut first = Vec::new();
        for batch in [4, 16, 64, 256] {
            let (mut seen, mut hits, mut changed, mut error) = (0, 0usize, 0usize, 0f32);
            let start = Instant::now();
            let score = model.evaluate_activity_language_cuda_observed(
                &gpu,
                rule,
                &rows,
                batch,
                |i, t, s| {
                    let (j, label, expected) = &reference[seen];
                    assert_eq!((*j, *label), (i, t));
                    if batch == 4 {
                        first.push(s.logits.clone());
                    } else {
                        assert_eq!(first[seen], s.logits);
                    }
                    let winner = top(&s.logits);
                    hits += usize::from(winner == t);
                    changed += usize::from(winner != top(expected));
                    for (a, b) in s.logits.iter().zip(expected) {
                        error = error.max((a - b).abs());
                    }
                    seen += 1;
                },
            )?;
            assert_eq!(seen, reference.len());
            assert_eq!(score.tokens, cpu.tokens);
            println!(
                "{book}\tcuda\t{batch}\t{}\t{:.9}\t{hits}\t{changed}\t{error:.9e}\t{:.6}",
                score.tokens,
                score.loss,
                start.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
