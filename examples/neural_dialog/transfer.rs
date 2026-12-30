//! Diagnostic counterfactuals on two aligned branches of one CPU stream.
//! Mask bits: inputs, internal cells, outputs, and all residual state.
//! Zero picks the first branch throughout, 15 the second. These branches
//! exist only during the probe and never participate in text generation.

use super::*;
use nerva_token::EventStream;

pub(super) fn run(
    format: &Format,
    model: &mut NeuralTokenInference,
    trace: ActivityTrace,
) -> TokenResult<()> {
    measure(
        format,
        model,
        trace,
        io::stdin().lock(),
        io::BufWriter::new(io::stdout().lock()),
    )
}

fn encode(format: &Format, a: &str, b: &str, tail: &str) -> TokenResult<[Vec<usize>; 3]> {
    let ids = |text: &str| match format {
        Format::Plain(t) => t.encode(text),
        Format::Dialog(t) => t.encode(text),
    };
    let [x, y, mut rest] = [ids(a)?, ids(b)?, ids(tail)?];
    if x.is_empty() || x.len() != y.len() {
        return Err("branches need equal positive numbers of tokens".into());
    }
    for (prefix, part) in [(a, &x), (b, &y)] {
        let full = ids(&format!("{prefix}{tail}"))?;
        if !full.iter().eq(part.iter().chain(&rest)) {
            return Err("transfer would change tokenization at the intervention".into());
        }
    }
    if matches!(format, Format::Dialog(_)) {
        rest.push(DialogTokenizer::ANSWER);
    }
    Ok([x, y, rest])
}

fn play(lane: &mut EventStream<'_>, ids: &[usize], period: u32) -> TokenResult<()> {
    for &id in ids {
        for _ in 0..period {
            lane.tick(Some(id))?;
        }
    }
    Ok(())
}

// Experimental gaps can also precede the first stimulus. Unlike in
// training, position 0 means onset, not the absence of a pause.
fn parse_gap(field: &str) -> TokenResult<(usize, u32)> {
    let (at, ticks) = field.split_once(':').unwrap_or((field, "1"));
    let ticks = ticks.parse()?;
    if ticks == 0 || ticks == u32::MAX {
        return Err("invalid duration of diagnostic pause".into());
    }
    Ok((at.parse()?, ticks))
}

// Token offsets refer to the unpadded prefix. An earlier delay must
// never shift the meaning of a later one in a replayed conversation.
pub(super) fn parse_gaps(field: &str) -> TokenResult<Vec<(usize, u32)>> {
    let gaps = field
        .split(',')
        .map(parse_gap)
        .collect::<TokenResult<Vec<_>>>()?;
    if gaps.windows(2).any(|w| w[0].0 >= w[1].0) {
        return Err("gap positions must be strictly increasing".into());
    }
    Ok(gaps)
}

fn extra(gaps: &[(usize, u32)]) -> u64 {
    gaps.iter().map(|&(_, n)| u64::from(n)).sum()
}

pub(super) fn play_prefix(
    lane: &mut EventStream<'_>,
    ids: &[usize],
    period: u32,
    gaps: &[(usize, u32)],
) -> TokenResult<()> {
    let mut previous = 0;
    for &(at, ticks) in gaps {
        play(
            lane,
            ids.get(previous..at)
                .ok_or("gap falls outside the prefix")?,
            period,
        )?;
        for _ in 0..ticks {
            lane.tick(None)?;
        }
        previous = at;
    }
    play(lane, &ids[previous..], period)
}

/// Parse slash-separated groups of stable core cell IDs. A group can
/// overlap others, but repeating an ID inside one group is ambiguous.
fn subsets(
    field: &str,
    slots: &std::collections::BTreeMap<u64, usize>,
) -> TokenResult<Vec<Vec<usize>>> {
    field
        .split('/')
        .map(|group| {
            let mut row = group
                .split(',')
                .map(|value| {
                    let id = value.parse::<u64>()?;
                    slots
                        .get(&id)
                        .copied()
                        .ok_or_else(|| "expected an internal cell ID".into())
                })
                .collect::<TokenResult<Vec<usize>>>()?;
            row.sort_unstable();
            if row.windows(2).any(|p| p[0] == p[1]) {
                return Err("duplicate internal cell".into());
            }
            Ok(row)
        })
        .collect()
}

fn measure(
    format: &Format,
    model: &mut NeuralTokenInference,
    trace: ActivityTrace,
    src: impl BufRead,
    mut out: impl Write,
) -> TokenResult<()> {
    let groups = separation::port_groups(model)?;
    // A single-cell sweep and its positive controls (all core cells).
    // Only the format of an explicitly requested sweep differs from the
    // original four-bit group comparison.
    let core: Vec<_> = model
        .execution()
        .neuron_ids()
        .iter()
        .enumerate()
        .filter_map(|(slot, id)| (groups[slot] == 1).then_some((slot, id.get())))
        .collect();
    let period = model.ticks_per_token();
    let mut lane = model.tick_stream(trace)?;
    let mut selected = vec![false; groups.len()];
    let mut slots = None;
    for line in src.lines() {
        let line = line?;
        let mut fields: Vec<_> = line.split('\t').collect();
        let sets = fields
            .last()
            .and_then(|v| v.strip_prefix("sets="))
            .map(|raw| {
                subsets(
                    raw,
                    slots
                        .get_or_insert_with(|| core.iter().map(|&(slot, id)| (id, slot)).collect()),
                )
            })
            .transpose()?;
        let sweep = fields.last() == Some(&"single") || sets.is_some();
        if sweep {
            fields.pop();
            if core.is_empty() {
                return Err("cell transfer needs at least one internal cell".into());
            }
        }
        let (a,b,tail,wait,gap_a,gap_b) = match fields.as_slice() {
            [a,b,tail,wait] => (a,b,tail,wait,vec![],vec![]),
            [a,b,tail,wait,x,y] => {
                let left = parse_gaps(x)?;
                let right = parse_gaps(y)?;
                if extra(&left) != extra(&right) {
                    return Err("branches need equal total pause durations".into());
                }
                (a,b,tail,wait,left,right)
            },
            _=>return Err("expected two hex prefixes, hex continuation, final wait and optionally two gap positions".into()),
        };
        let pause = wait.parse::<u32>()?;
        let [left, right, suffix] = encode(format, &from_hex(a)?, &from_hex(b)?, &from_hex(tail)?)?;
        lane.reset_sequence()?;
        let start = lane.point()?;
        play_prefix(&mut lane, &left, period, &gap_a)?;
        let x = lane.point()?;
        lane.restore_point(&start)?;
        play_prefix(&mut lane, &right, period, &gap_b)?;
        let y = lane.point()?;
        let end = if sweep {
            4 + 2 * sets.as_ref().map_or(core.len(), Vec::len)
        } else {
            16
        };
        for index in 0..end {
            // The whole-core controls use masks 2 and 13. Further
            // complementary pairs swap one cell or one requested set.
            let (mask, only) = if !sweep {
                (index as u8, None)
            } else if index < 4 {
                ([0, 15, 2, 13][index], None)
            } else {
                ([2, 13][index % 2], Some((index - 4) / 2))
            };
            // The residual branch determines the edge state, release history
            // and any pending pulses. Start from it anew for every subset.
            let (base, donor) = if mask & 8 == 0 { (&x, &y) } else { (&y, &x) };
            lane.restore_point(base)?;
            if mask != 0 && mask != 15 {
                if let Some(i) = only {
                    selected.fill(false);
                    if let Some(subsets) = &sets {
                        for &slot in &subsets[i] {
                            selected[slot] = true;
                        }
                    } else {
                        selected[core[i].0] = true;
                    }
                } else {
                    for (take, &k) in selected.iter_mut().zip(&groups) {
                        *take = (mask & (1 << k) != 0) != (mask & 8 != 0);
                    }
                }
                let mut hybrid = lane.point()?;
                hybrid.copy_cells_from(donor, &selected)?;
                lane.restore_point(&hybrid)?;
            }
            play(&mut lane, &suffix, period)?;
            for _ in 0..pause {
                lane.tick(None)?;
            }
            let z = lane.observe()?.logits;
            if z.iter().any(|v| !v.is_finite()) {
                return Err("non-finite intervention result".into());
            }
            if let Some(i) = only {
                let base = if mask == 2 { "a" } else { "b" };
                if sets.is_some() {
                    write!(out, "{}\t{base}/set/{i}", lane.ticks())?;
                } else {
                    write!(out, "{}\t{base}/{}", lane.ticks(), core[i].1)?;
                }
            } else {
                write!(out, "{}\t{mask}", lane.ticks())?;
            }
            for x in z {
                write!(out, "\t{x}")?;
            }
            writeln!(out)?;
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva_token::NeuralTokenModel;
    #[test]
    fn endpoints_match_generation_and_complements_match_reverse() -> TokenResult<()> {
        let model = NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut f = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
        let vocab = Format::Plain(Tokenizer::from_text("ABCDEF12"));
        let mut out = vec![];
        measure(
            &vocab,
            &mut f,
            rule()?,
            &b"4142\t4241\t31\t2\n4241\t4142\t31\t2\n4142\t4142\t31\t2\n4142\t4241\t\t0\n"[..],
            &mut out,
        )?;
        let rows = std::str::from_utf8(&out)?
            .lines()
            .map(|s| {
                s.split('\t')
                    .map(str::parse)
                    .collect::<Result<Vec<f32>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 64);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row[0], if i < 48 { 14. } else { 8. });
            assert_eq!(row[1], (i % 16) as f32);
        }
        for i in 0..16 {
            assert_eq!(rows[i][2..], rows[31 - i][2..]);
            assert_eq!(rows[i + 32][2..], rows[0][2..]);
            // Reading immediately depends only on the chosen output cells.
            let j = if i & 4 != 0 { 63 } else { 48 };
            assert_eq!(rows[i + 48][2..], rows[j][2..]);
        }
        let mut session = f.session(rule()?)?;
        for (mask, ids) in [(0, [0, 1, 6]), (15, [1, 0, 6])] {
            session.reset_sequence()?;
            for id in ids {
                session.advance_token(id)?;
            }
            session.tick_without_input()?;
            session.tick_without_input()?;
            assert_eq!(session.observe()?.logits, rows[mask][2..]);
        }
        assert_ne!(rows[0][2..], rows[15][2..]);
        Ok(())
    }

    #[test]
    fn single_cells_use_stable_ids_and_swap_only_one_cell() -> TokenResult<()> {
        let model = NeuralTokenModel::from_size(24, 8, 7, Default::default())?;
        let mut f = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
        let vocab = Format::Plain(Tokenizer::from_text("ABCDEF12"));
        let kinds = separation::port_groups(&f)?;
        let ids = f.execution().neuron_ids().to_vec();
        let core: Vec<_> = (0..ids.len()).filter(|&j| kinds[j] == 1).collect();
        assert_eq!(core.len(), 8);
        let mut out = vec![];
        measure(&vocab, &mut f, rule()?, &b"4142\t4241\t31\t2\t1\t0\n4142\t4241\t31\t2\t1\t0\tsingle\n4241\t4142\t31\t2\t0\t1\tsingle\n"[..],&mut out)?;
        let rows: Vec<_> = std::str::from_utf8(&out)?
            .lines()
            .map(|s| s.split('\t').collect::<Vec<_>>())
            .collect();
        assert_eq!(rows.len(), 16 + 2 * (4 + 2 * core.len()));
        let forward = &rows[16..36];
        let reverse = &rows[36..];
        for (i, k) in [0, 15, 2, 13].into_iter().enumerate() {
            assert_eq!(forward[i], rows[k]);
        }
        for i in 0..forward.len() {
            assert_eq!(forward[i][2..], reverse[i ^ 1][2..]);
        }
        let mut lane = f.tick_stream(rule()?)?;
        lane.reset_sequence()?;
        let start = lane.point()?;
        play_prefix(&mut lane, &[0, 1], 4, &[(1, 1)])?;
        let x = lane.point()?;
        lane.restore_point(&start)?;
        play_prefix(&mut lane, &[1, 0], 4, &[(0, 1)])?;
        let y = lane.point()?;
        let mut effect = false;
        for (index, &j) in core.iter().enumerate() {
            let row = &forward[4 + 2 * index];
            assert_eq!(row[1], format!("a/{}", ids[j].get()));
            assert_eq!(forward[5 + 2 * index][1], format!("b/{}", ids[j].get()));
            lane.restore_point(&x)?;
            let mut mixed = lane.point()?;
            let mut pick = vec![false; ids.len()];
            pick[j] = true;
            mixed.copy_cells_from(&y, &pick)?;
            lane.restore_point(&mixed)?;
            play(&mut lane, &[6], 4)?;
            lane.tick(None)?;
            lane.tick(None)?;
            let actual = row[2..]
                .iter()
                .map(|s| s.parse())
                .collect::<Result<Vec<f32>, _>>()?;
            assert_eq!(lane.observe()?.logits, actual);
            effect |= row[2..] != forward[0][2..];
        }
        assert!(effect);
        Ok(())
    }

    #[test]
    fn subset_controls_match_single_and_complete_swaps() -> TokenResult<()> {
        let model = NeuralTokenModel::from_size(24, 8, 7, Default::default())?;
        let mut f = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
        let vocab = Format::Plain(Tokenizer::from_text("ABCDEF12"));
        let prefix = "4142\t4241\t31\t2\t1\t0\t";
        for bad in [
            "", "22,", ",23", "16//17", "16,16", "15", "24", "0/18", "1a",
        ] {
            let line = format!("{prefix}sets={bad}\n");
            assert!(measure(&vocab, &mut f, rule()?, line.as_bytes(), Vec::new()).is_err());
        }
        let line =
            format!("{prefix}single\n{prefix}sets=19/18,20/20,18/23,22,21,20,19,18,17,16/16\n");
        let mut out = vec![];
        measure(&vocab, &mut f, rule()?, line.as_bytes(), &mut out)?;
        let rows: Vec<_> = std::str::from_utf8(&out)?
            .lines()
            .map(|s| s.split('\t').collect::<Vec<_>>())
            .collect();
        let (single, sets) = rows.split_at(20);
        assert_eq!(sets.len(), 14);
        assert_eq!(&sets[..4], &single[..4]);
        for i in 0..2 {
            assert_eq!(sets[4 + i][1], ["a/set/0", "b/set/0"][i]);
            assert_eq!(sets[4 + i][2..], single[10 + i][2..]);
            assert_eq!(sets[6 + i][2..], sets[8 + i][2..]);
            assert_eq!(sets[10 + i][2..], single[2 + i][2..]);
            assert_eq!(sets[12 + i][2..], single[4 + i][2..]);
        }
        Ok(())
    }

    #[test]
    fn multi_turn_prefix_delays_match_the_live_session() -> TokenResult<()> {
        let model = NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut f = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
        let vocab = Format::Plain(Tokenizer::from_text("ABCDEF12"));
        let mut out = vec![];
        measure(
            &vocab,
            &mut f,
            rule()?,
            &b"414243\t414243\t31\t1\t0,2:2,3\t1:4\n"[..],
            &mut out,
        )?;
        let rows = std::str::from_utf8(&out)?
            .lines()
            .map(|s| {
                s.split('\t')
                    .map(str::parse)
                    .collect::<Result<Vec<f32>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 16);
        let mut session = f.session(rule()?)?;
        for (i, silence) in [(0, [1, 0, 2, 1]), (15, [0, 4, 0, 0])] {
            session.reset_sequence()?;
            for (id, n) in [0, 1, 2, 6].into_iter().zip(silence) {
                for _ in 0..n {
                    session.tick_without_input()?;
                }
                session.advance_token(id)?;
            }
            session.tick_without_input()?;
            assert_eq!(rows[i][0], 21.);
            assert_eq!(rows[i][2..], session.observe()?.logits);
        }
        assert_ne!(rows[0][2..], rows[15][2..]);
        Ok(())
    }

    #[test]
    fn shifted_prefix_transfer_matches_actual_timing() -> TokenResult<()> {
        let model = NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut f = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
        let vocab = Format::Plain(Tokenizer::from_text("ABCDEF12"));
        for bad in [
            "4142\t4241\t31\t2\t0\n",
            "4142\t4241\t31\t2\t1\t3\n",
            "4142\t4241\t31\t2\t-1\t0\n",
            "4142\t4241\t31\t2\t1:2\t0\n",
            "4142\t4241\t31\t2\t1:0\t2:0\n",
            "4142\t4241\t31\t2\t1:2\t2:2:1\n",
            "4142\t4241\t31\t2\t1,2\t2\n",
            "4142\t4241\t31\t2\t1,0\t1:2\n",
            "4142\t4241\t31\t2\t0,1,\t1:2\n",
            "4142\t4241\t31\t2\t0,0\t1:2\n",
            "4142\t4241\t31\t2\t1,3\t1:2\n",
        ] {
            assert!(measure(&vocab, &mut f, rule()?, bad.as_bytes(), Vec::new()).is_err());
        }
        let mut out = vec![];
        measure(
            &vocab,
            &mut f,
            rule()?,
            &b"4142\t4142\t31\t2\t2\t0\n4142\t4142\t31\t2\t0\t2\n4142\t4142\t31\t2\t1\t1\n"[..],
            &mut out,
        )?;
        let rows = std::str::from_utf8(&out)?
            .lines()
            .map(|line| {
                line.split('\t')
                    .map(str::parse)
                    .collect::<Result<Vec<f32>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 48);
        for i in 0..16 {
            assert_eq!(rows[i][2..], rows[31 - i][2..]);
            assert_eq!(rows[32 + i][2..], rows[32][2..]);
        }
        let mut session = f.session(rule()?)?;
        for (row, gap) in [(0, 2), (15, 0), (32, 1)] {
            session.reset_sequence()?;
            for (k, id) in [0, 1, 6].into_iter().enumerate() {
                if k == gap {
                    session.tick_without_input()?;
                }
                session.advance_token(id)?;
            }
            session.tick_without_input()?;
            session.tick_without_input()?;
            assert_eq!(rows[row][0], 15.);
            assert_eq!(rows[row][2..], session.observe()?.logits);
        }
        assert_ne!(rows[0][2..], rows[15][2..]);
        Ok(())
    }

    #[test]
    fn transfer_uses_physical_ticks_even_at_onset() -> TokenResult<()> {
        let model = NeuralTokenModel::from_size(64, 8, 7, Default::default())?;
        let mut f = NeuralTokenInference::from_checkpoint(&model.inference_checkpoint()?)?;
        let vocab = Format::Plain(Tokenizer::from_text("ABCDEF12"));
        let mut out = vec![];
        measure(
            &vocab,
            &mut f,
            rule()?,
            &b"4142\t4142\t31\t2\t0:3\t2:3\n4142\t4142\t31\t2\t2:3\t0:3\n"[..],
            &mut out,
        )?;
        let rows = std::str::from_utf8(&out)?
            .lines()
            .map(|line| {
                line.split('\t')
                    .map(str::parse)
                    .collect::<Result<Vec<f32>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 32);
        for i in 0..16 {
            assert_eq!(rows[i][0], 17.);
            assert_eq!(rows[i][2..], rows[31 - i][2..]);
        }
        let mut lane = f.session(rule()?)?;
        for (row, gap) in [(0, 0), (15, 2)] {
            lane.reset_sequence()?;
            for (k, id) in [0, 1, 6].into_iter().enumerate() {
                if k == gap {
                    for _ in 0..3 {
                        lane.tick_without_input()?;
                    }
                }
                lane.advance_token(id)?;
            }
            lane.tick_without_input()?;
            lane.tick_without_input()?;
            assert_eq!(rows[row][2..], lane.observe()?.logits);
        }
        Ok(())
    }

    #[test]
    fn reject_changed_subwords_and_check_dialog_marker() -> TokenResult<()> {
        let plain = Format::Plain(Tokenizer::train_bpe("AB", &["AB", "AB"], 1)?);
        assert!(encode(&plain, "A", "B", "B").is_err());
        assert!(encode(&plain, "", "", "AB").is_err());
        assert!(encode(&plain, "AA", "B", "").is_err());
        let dialog = Format::Dialog(DialogTokenizer::train_separate_spaces(["A", "B"], 0)?);
        let [x, y, t] = encode(&dialog, "A", "B", "!")?;
        assert_eq!(x, [67]);
        assert_eq!(y, [68]);
        assert_eq!(t, [35, DialogTokenizer::ANSWER]);
        Ok(())
    }
}
