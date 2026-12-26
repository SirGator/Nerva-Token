use super::*;

const ARM: Arm = Arm::Forecast(ForecastMode::Observe);

// Output rows follow neuron IDs in layer order, not the interleaved ring.
const WIDE: [usize; 4] = [65, 64, 63, 64];
const NARROW: [usize; 4] = [33, 32, 31, 32];

fn selected_rows(model: &TokenModel) -> TokenResult<Vec<usize>> {
    let lane = model.execution();
    let ids = lane.neuron_ids();
    if ids.len() != 256 || model.input_ids() != &ids[..65] || model.readout_ids() != &ids[192..] {
        return Err("unexpected width-control input or readout layout".into());
    }
    let mut selected = Vec::with_capacity(128);
    let mut start = 0;
    for (layer, (width, count)) in WIDE.into_iter().zip(NARROW).enumerate() {
        for (row, &id) in ids[start..start + width].iter().enumerate() {
            let neuron = lane.network().neuron(id).ok_or("missing output neuron")?;
            let position = neuron.position();
            if position.x != layer as f32 || position.y != row as f32 {
                return Err("width control requires the standard layer order".into());
            }
        }
        // Select the midpoint of each equal-sized interval within this layer.
        selected.extend((0..count).map(|i| start + (2 * i + 1) * width / (2 * count)));
        start += width;
    }
    Ok(selected)
}

pub(super) fn run(seed: u64, training: &[Vec<usize>], test: &[Vec<usize>]) -> TokenResult<()> {
    let mut model = sized_graph(256, seed)?;
    let all: Vec<_> = (0..256).collect();
    let selected = selected_rows(&model)?;
    let original = model.embedding_scale();
    // Match expected squared input norm under the initialization distribution.
    let matched = original * (NARROW[0] as f32 / WIDE[0] as f32).sqrt();

    let drawn = with_replacement();
    println!("seed\tenergy\tfeatures\tfiller\tstory\tseason\tanimal\tgenerated");
    for (energy, scale) in [("Original", original), ("Matched", matched)] {
        model.use_embedding_scale(scale)?;
        let data = examples(&mut model, ARM, training)?;
        for columns in [&all, &selected] {
            let features = columns.len();
            evaluate_columns(
                &mut model,
                &data,
                columns,
                test,
                &drawn,
                &format!("{seed}\t{energy}\t{features}"),
            )?;
        }
    }
    Ok(())
}

pub(super) fn replicate(seed: u64, training: &[Vec<usize>]) -> TokenResult<()> {
    let corpus = distinct_stories(192);
    let drawn = draw(8610);
    println!("seed\tneurons\tfiller\tstory\tseason\tanimal\tgenerated");
    for width in [128, 256] {
        let mut model = sized_graph(width, seed)?;
        let data = examples(&mut model, ARM, training)?;
        let columns: Vec<_> = (0..width as usize).collect();
        evaluate_columns(
            &mut model,
            &data,
            &columns,
            &corpus[168..],
            &drawn,
            &format!("{seed}\t{width}"),
        )?;
    }
    Ok(())
}

fn evaluate_columns(
    model: &mut TokenModel,
    data: &[Example],
    columns: &[usize],
    test: &[Vec<usize>],
    drawn: &[Vec<usize>],
    key: &str,
) -> TokenResult<()> {
    let project = |row: &[f32]| columns.iter().map(|&i| row[i]).collect::<Vec<_>>();
    let projected: Vec<_> = data
        .iter()
        .map(|row| Example {
            context: row.context,
            outputs: project(&row.outputs),
            next: row.next,
        })
        .collect();
    for (s, season) in SEASONS.iter().enumerate() {
        for (a, animal) in ANIMALS.iter().enumerate() {
            let head = train(&projected, Fit::Reweighted(s, a))?;
            for (filler, texts) in [("Balanced", test), ("Drawn", drawn)] {
                for (i, story) in texts.iter().enumerate() {
                    let mut stream = prompt(model, ARM, &beginning(s, a), story)?;
                    let generated = generate_with(&mut stream, |row| head.predict(&project(row)))?
                        .map(|w| WORDS[w])
                        .join(" ");
                    println!("{key}\t{filler}\t{i}\t{season}\t{animal}\t{generated}");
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
    fn new_replication_passages_are_disjoint_from_both_prior_test_sets() {
        let corpus = distinct_stories(192);
        assert_eq!(&corpus[..72], stories());
        let mut old: BTreeSet<_> = corpus[..168]
            .iter()
            .cloned()
            .chain(with_replacement())
            .collect();
        for story in corpus[168..].iter().cloned().chain(draw(8610)) {
            assert_eq!(story.len(), 64);
            assert!(old.insert(story));
        }
    }

    #[test]
    fn selection_is_uniform_within_layers_and_independent_of_initialization() -> TokenResult<()> {
        let selected = selected_rows(&sized_graph(256, 12201)?)?;
        assert_eq!(selected, selected_rows(&sized_graph(256, 12202)?)?);
        assert_eq!(selected.len(), 128);
        assert!(selected.windows(2).all(|pair| pair[0] < pair[1]));
        let mut start = 0;
        for (width, count) in WIDE.into_iter().zip(NARROW) {
            let rows: Vec<_> = selected
                .iter()
                .copied()
                .filter(|i| (start..start + width).contains(i))
                .collect();
            assert_eq!(rows.len(), count);
            for (i, row) in rows.into_iter().enumerate() {
                // Every chosen row contains its interval's midpoint.
                let center = (i as f64 + 0.5) * width as f64 / count as f64;
                assert_eq!(row - start, center.floor() as usize);
            }
            start += width;
        }
        Ok(())
    }
}
