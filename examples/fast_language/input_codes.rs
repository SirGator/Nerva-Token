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
