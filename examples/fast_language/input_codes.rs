use nerva_token::{SplitMix64, TokenModel, TokenResult};
use std::collections::BTreeSet;

pub fn drive(model: &mut TokenModel) -> TokenResult<Vec<f32>> {
    let mut values = Vec::new();
    for token in 0..model.vocab_size() {
        values.extend(model.token_drive(token)?.into_iter().map(|(_, x)| x));
    }
    Ok(values)
}

fn shuffle(rng: &mut SplitMix64, values: &mut [usize]) {
    for i in (1..values.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        values.swap(i, j);
    }
}

pub fn install(model: &mut TokenModel, arm: &str) -> TokenResult<()> {
    let width = model.config().embedding_dim;
    let vocab = model.vocab_size();
    match arm {
        "a" | "b" => return Ok(()),
        "b-unit" => {
            let mut rows = drive(model)?;
            for row in rows.chunks_exact_mut(width) {
                let norm = row
                    .iter()
                    .map(|&x| f64::from(x).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if norm == 0. {
                    return Err("cannot normalize a zero input row".into());
                }
                for x in row {
                    *x = (f64::from(*x) / norm) as f32;
                }
            }
            return model.initialize_token_inputs(&rows);
        }
        "c" | "d" | "e" | "f" | "d-high" | "f-high" => {}
        _ => return Err("unknown input arm".into()),
    }
    let mut table = vec![0.; vocab * width];
    if arm == "c" {
        if vocab > width {
            return Err("direct inputs require at least one allocated cell per token".into());
        }
        for id in 0..vocab {
            table[id * width + id * width / vocab] = 1.;
        }
        return model.initialize_token_inputs(&table);
    }

    let l2 = if arm.ends_with("-high") {
        (width as f64 / 3.).sqrt()
    } else {
        1.
    };
    let mode = arm.chars().next().unwrap();
    let (active, seed) = match mode {
        'd' => (width / 2 * 2, 100300),
        'e' => (16, 100400),
        'f' => (width / 2, 100500),
        _ => unreachable!(),
    };
    if !(1..=width).contains(&active) {
        return Err("input code does not fit the allocated cells".into());
    }
    let amplitude = (l2 / (active as f64).sqrt()) as f32;
    if amplitude > 1. {
        return Err("input code exceeds the common peak bound".into());
    }
    let mut rng = SplitMix64::new(seed);
    let cells = if mode == 'd' { active } else { width };
    let mut indices: Vec<_> = (0..cells).collect();
    let mut unique = BTreeSet::new();
    for row in table.chunks_exact_mut(width) {
        match mode {
            'd' | 'e' => {
                shuffle(&mut rng, &mut indices);
                for (i, &cell) in indices[..active].iter().enumerate() {
                    row[cell] = if i < active / 2 {
                        amplitude
                    } else {
                        -amplitude
                    };
                }
            }
            'f' => {
                for receptor in 0..active {
                    let channel = if rng.next_u64() & 1 == 1 {
                        receptor
                    } else {
                        receptor + active
                    };
                    row[channel] = amplitude;
                }
            }
            _ => unreachable!(),
        }
        if !unique.insert(row.iter().map(|&x| x.to_bits()).collect::<Vec<_>>()) {
            return Err("two tokens share the same fixed input code".into());
        }
    }
    model.initialize_token_inputs(&table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva_token::ModelSize;

    #[test]
    fn fixed_codes_keep_the_expected_support_polarity_and_energy() -> TokenResult<()> {
        let model = TokenModel::from_size_with_seed(
            ModelSize {
                neurons: 1000,
                layers: 4,
                degree: 16,
                steps: 4,
                context_length: 23,
                vocabulary_size: 135,
            },
            13501,
        )?
        .into_model();
        let start = model.training_checkpoint()?;
        for (arm, positive, negative) in [("c", 1, 0), ("d", 125, 125), ("e", 8, 8), ("f", 125, 0)]
        {
            let mut model = TokenModel::from_checkpoint(&start)?;
            install(&mut model, arm)?;
            let values = drive(&mut model)?;
            for (token, row) in values.chunks_exact(251).enumerate() {
                assert_eq!(row.iter().filter(|&&x| x > 0.).count(), positive);
                assert_eq!(row.iter().filter(|&&x| x < 0.).count(), negative);
                let expected = f64::from(model.embedding_scale()).powi(2);
                let energy = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
                assert!((energy - expected).abs() < 1e-6);
                if arm == "c" {
                    assert_eq!(row[token * 251 / 135], model.embedding_scale());
                }
                if arm == "f" {
                    assert!((0..125).all(|j| (row[j] > 0.) ^ (row[j + 125] > 0.)));
                    assert_eq!(row[250], 0.);
                }
            }
        }
        Ok(())
    }
}
