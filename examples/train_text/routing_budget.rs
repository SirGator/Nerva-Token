use super::{EvaluationReadout, windows_with_context};
use nerva_token::TokenResult;
use std::{fs, num::NonZeroUsize};

pub(super) fn run(args: &[String]) -> TokenResult<()> {
    let [path, context, count, budgets, documents @ ..] = args else {
        return Err("usage: train_text --score-routing-budget MODEL CONTEXT TARGETS archive,4,8 DOCUMENT...".into());
    };
    if documents.is_empty() {
        return Err("routing budget scoring requires evaluation documents".into());
    }
    let budgets = budgets.split(',').map(|value| {
        if value == "archive" {
            Ok(None)
        } else {
            Ok(Some(value.parse::<NonZeroUsize>()?))
        }
    }).collect::<TokenResult<Vec<_>>>()?;
    let context = context.parse::<NonZeroUsize>()?;
    let targets = count.parse::<NonZeroUsize>()?.get();
    let (mut model, tokenizer, _) = EvaluationReadout::Plain.load_on_device(path, None)?;
    println!("document\tbudget\ttargets\tloss\tseconds\tsteps\taggregated_edges");
    for path in documents {
        let tokens = tokenizer.encode(&fs::read_to_string(path)?)?;
        let tokens = tokens.get(..=targets).ok_or("document has insufficient targets")?;
        let windows = windows_with_context(tokens, context).map(<[_]>::to_vec).collect::<Vec<_>>();
        for &budget in &budgets {
            let report = model.probe_routing_budget(&windows, budget)?;
            let label = budget.map_or_else(|| "archive".to_owned(), |value| value.to_string());
            println!("{path:?}\t{label}\t{}\t{:.9}\t{:.6}\t{}\t{}",
                     report.targets, report.loss, report.elapsed.as_secs_f64(), report.steps, report.aggregated_edges);
        }
    }
    Ok(())
}
