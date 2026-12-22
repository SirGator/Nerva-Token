//! Versioned Token archives written at sequence or batch boundaries.

mod context;

use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use nerva::compute::tensor::quantization::QuantizedSynapses;

use crate::{
    DeclarativeReadout, ReadoutNormalization, TokenModel, TokenResult, TokenTrainingCheckpoint, Tokenizer, model::QuantizedTokenWeights,
};

const MAGIC: &[u8; 8] = b"NERVATOK";
const FIXED_VERSION: u16 = 1;
const HALTING_VERSION: u16 = 2;
const READOUT_VERSION: u16 = 3;
const GATE_VERSION: u16 = 4;
const BIAS_VERSION: u16 = 5;
const MEMORY_VERSION: u16 = 6;
const ATTENTION_VERSION: u16 = 7;
const DISTANCE_BIAS_VERSION: u16 = 8;
const SYNAPSE_INT8_VERSION: u16 = 9;
const DECLARATIVE_VERSION: u16 = 10;
const DECLARATIVE_SYNAPSE_INT8_VERSION: u16 = 11;
// The high bit announces a merge table after the existing versioned payload.
const SUBWORD_FLAG: u16 = 1 << 15;
// Optional extension following the merge table or the ordinary payload.
const SLOW_GROUPS_FLAG: u16 = 1 << 14;
const TRAINING: u8 = 1;
const INFERENCE: u8 = 2;
const INT8_INFERENCE: u8 = 3;

fn has_declarative_readout(version: u16) -> bool {
    matches!(version, DECLARATIVE_VERSION | DECLARATIVE_SYNAPSE_INT8_VERSION)
}

fn has_compressed_synapses(version: u16) -> bool {
    matches!(version, SYNAPSE_INT8_VERSION | DECLARATIVE_SYNAPSE_INT8_VERSION)
}

fn has_relative_bias(version: u16) -> bool {
    version == DISTANCE_BIAS_VERSION || has_compressed_synapses(version) || has_declarative_readout(version)
}

#[derive(Clone, Copy)]
enum SynapseStorage {
    Compact,
    Expanded,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Archive {
    symbols: Vec<char>,
    model: TokenTrainingCheckpoint,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct QuantizedArchive<W> {
    base: Archive,
    weights: W,
}

impl TokenTrainingCheckpoint {
    /// Number of updates applied to the backbone optimizer in this archive.
    pub fn backbone_updates(&self) -> u64 {
        self.graph.step
    }
}

/// Saves the topology, weights, vocabulary, optimizer state and phase progress.
pub fn save_training_file(
    model: &TokenModel,
    tokenizer: &Tokenizer,
    path: impl AsRef<Path>,
) -> TokenResult<()> {
    save(model, tokenizer, path.as_ref(), TRAINING, None, None)
}

/// Saves a training checkpoint and its persistent declarative readout parameters.
/// The caller supplies the training rates again when resuming.
pub fn save_declarative_training_file(
    model: &mut TokenModel,
    tokenizer: &Tokenizer,
    readout: &DeclarativeReadout,
    path: impl AsRef<Path>,
) -> TokenResult<()> {
    model.validate_declarative_readout(readout.clone())?;
    let operations = context::encode(readout)?;
    save(model, tokenizer, path.as_ref(), TRAINING, None, Some(operations))
}

/// Exports an inference model with fixed weights and its ordered vocabulary.
pub fn export_model(
    model: &TokenModel,
    tokenizer: &Tokenizer,
    path: impl AsRef<Path>,
) -> TokenResult<()> {
    save(model, tokenizer, path.as_ref(), INFERENCE, None, None)
}

/// Exports a fixed model with INT8 synapse magnitudes and per-target scales.
/// Loading reconstructs FP32 weights for either execution backend.
pub fn export_model_with_quantized_synapses(
    model: &TokenModel,
    tokenizer: &Tokenizer,
    path: impl AsRef<Path>,
) -> TokenResult<()> {
    let weights = QuantizedSynapses::from_network(model.execution().network())?;
    save(model, tokenizer, path.as_ref(), INFERENCE, Some(weights), None)
}

/// Loads a training archive and its vocabulary, with fresh sequence activity.
pub fn load_training_file(path: impl AsRef<Path>) -> TokenResult<(TokenModel, Tokenizer)> {
    load(path.as_ref(), TRAINING, false, SynapseStorage::Compact).map(|(model, tokenizer, _)| (model, tokenizer))
}

/// Loads a trainable model and its stored declarative readout with fresh activity.
pub fn load_declarative_training_file(
    path: impl AsRef<Path>,
) -> TokenResult<(TokenModel, Tokenizer, DeclarativeReadout)> {
    let (model, tokenizer, readout) = load(path.as_ref(), TRAINING, true, SynapseStorage::Compact)?;
    Ok((model, tokenizer, readout.ok_or("missing declarative readout")?))
}

/// Loads an inference export on the reference CPU backend.
pub fn load_exported_model(path: impl AsRef<Path>) -> TokenResult<(TokenModel, Tokenizer)> {
    load(path.as_ref(), INFERENCE, false, SynapseStorage::Compact).map(|(model, tokenizer, _)| (model, tokenizer))
}

/// Export an inference model together with its validated declarative readout.
pub fn export_declarative_model(
    model: &mut TokenModel,
    tokenizer: &Tokenizer,
    readout: &DeclarativeReadout,
    path: impl AsRef<Path>,
) -> TokenResult<()> {
    let operations = context::encode(readout)?;
    model.validate_declarative_readout(readout.clone())?;
    save(model, tokenizer, path.as_ref(), INFERENCE, None, Some(operations))
}

/// Loads an inference export with FP32 runtime storage for rounded synapses.
/// The archive's quantized values still determine the restored weights.
pub fn load_exported_model_with_expanded_synapses(
    path: impl AsRef<Path>,
) -> TokenResult<(TokenModel, Tokenizer)> {
    load(path.as_ref(), INFERENCE, false, SynapseStorage::Expanded)
        .map(|(model, tokenizer, _)| (model, tokenizer))
}

/// Export a declarative inference model with INT8 synapse magnitudes.
pub fn export_declarative_model_with_quantized_synapses(
    model: &mut TokenModel,
    tokenizer: &Tokenizer,
    readout: &DeclarativeReadout,
    path: impl AsRef<Path>,
) -> TokenResult<()> {
    let operations = context::encode(readout)?;
    model.validate_declarative_readout(readout.clone())?;
    let synapses = QuantizedSynapses::from_network(model.execution().network())?;
    save(model, tokenizer, path.as_ref(), INFERENCE, Some(synapses), Some(operations))
}

/// Load an inference model and the declarative readout stored in its archive.
pub fn load_declarative_model(
    path: impl AsRef<Path>,
) -> TokenResult<(TokenModel, Tokenizer, DeclarativeReadout)> {
    let (model, tokenizer, readout) = load(path.as_ref(), INFERENCE, true, SynapseStorage::Compact)?;
    Ok((model, tokenizer, readout.ok_or("missing declarative readout")?))
}

fn save(
    model: &TokenModel,
    tokenizer: &Tokenizer,
    path: &Path,
    kind: u8,
    synapses: Option<QuantizedSynapses>,
    operations: Option<Vec<context::Operation>>,
) -> TokenResult<()> {
    if model.vocab_size() != tokenizer.vocab_size() {
        return Err("model and tokenizer vocabulary sizes differ".into());
    }
    let mut archive = Archive {
        symbols: tokenizer.symbols().to_vec(),
        model: model.snapshot(kind == TRAINING)?,
    };
    if synapses.is_some() {
        let count = archive.model.graph.synapse_ids.len();
        if archive.model.graph.values.len() != count + 3 {
            return Err("invalid graph parameter count for a compressed inference archive".into());
        }
        archive.model.graph.values.drain(..count);
    }
    publish(path, |file| {
        let mut writer = BufWriter::new(file);
        writer.write_all(MAGIC)?;
        let halting = archive.model.halting;
        let normalization = archive.model.readout_normalization;
        let gate_channels = archive.model.gate_channels.clone();
        let bias_offsets = archive.model.bias_offsets.clone();
        let memory_offsets = archive.model.memory_offsets.clone();
        let attention_scales = archive.model.attention_scales.clone();
        let relative_bias = archive.model.attention_relative_bias.clone();
        let slow_groups = archive.model.slow_retention_groups.clone();
        let version = if operations.is_some() && synapses.is_some() {
            DECLARATIVE_SYNAPSE_INT8_VERSION
        } else if operations.is_some() {
            DECLARATIVE_VERSION
        } else if synapses.is_some() {
            SYNAPSE_INT8_VERSION
        } else if !relative_bias.is_empty() {
            DISTANCE_BIAS_VERSION
        } else if attention_scales.is_some() {
            ATTENTION_VERSION
        } else if !memory_offsets.is_empty() {
            MEMORY_VERSION
        } else if !bias_offsets.is_empty() {
            BIAS_VERSION
        } else if !gate_channels.is_empty() {
            GATE_VERSION
        } else if normalization != ReadoutNormalization::default() {
            READOUT_VERSION
        } else if halting.is_some() {
            HALTING_VERSION
        } else {
            FIXED_VERSION
        };
        let archive_version = version
            | if tokenizer.merges().is_empty() { 0 } else { SUBWORD_FLAG }
            | if slow_groups.is_empty() { 0 } else { SLOW_GROUPS_FLAG };
        writer.write_all(&archive_version.to_le_bytes())?;
        if let Some(weights) = model.quantized_weights() {
            writer.write_all(&[INT8_INFERENCE])?;
            postcard::to_io(
                &QuantizedArchive {
                    base: archive,
                    weights,
                },
                &mut writer,
            )?;
        } else {
            writer.write_all(&[kind])?;
            postcard::to_io(&archive, &mut writer)?;
        }
        if version == ATTENTION_VERSION || has_relative_bias(version) {
            postcard::to_io(
                &(halting, normalization, &gate_channels, &bias_offsets, &memory_offsets, &attention_scales),
                &mut writer,
            )?;
        } else if version == MEMORY_VERSION {
            postcard::to_io(
                &(halting, normalization, &gate_channels, &bias_offsets, &memory_offsets),
                &mut writer,
            )?;
        } else if version == BIAS_VERSION {
            postcard::to_io(&(halting, normalization, &gate_channels, &bias_offsets), &mut writer)?;
        } else if version == GATE_VERSION {
            postcard::to_io(&(halting, normalization, &gate_channels), &mut writer)?;
        } else if version == READOUT_VERSION {
            postcard::to_io(&(halting, normalization), &mut writer)?;
        } else if let Some(halting) = halting {
            postcard::to_io(&halting, &mut writer)?;
        }
        if has_relative_bias(version) {
            postcard::to_io(&relative_bias, &mut writer)?;
        }
        if let Some(synapses) = &synapses {
            postcard::to_io(synapses, &mut writer)?;
        }
        if let Some(operations) = &operations {
            postcard::to_io(operations, &mut writer)?;
        }
        if !tokenizer.merges().is_empty() {
            postcard::to_io(&tokenizer.merges(), &mut writer)?;
        }
        if !slow_groups.is_empty() {
            postcard::to_io(&slow_groups, &mut writer)?;
        }
        writer.flush()?;
        Ok(())
    })
}

fn load(
    path: &Path,
    expected_kind: u8,
    declarative: bool,
    storage: SynapseStorage,
) -> TokenResult<(TokenModel, Tokenizer, Option<DeclarativeReadout>)> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut header = [0; 11];
    reader.read_exact(&mut header)?;
    if &header[..8] != MAGIC {
        return Err("unrecognized NERVA Token archive".into());
    }
    let archive_version = u16::from_le_bytes([header[8], header[9]]);
    let version = archive_version & !(SUBWORD_FLAG | SLOW_GROUPS_FLAG);
    if !matches!(version, FIXED_VERSION | HALTING_VERSION | READOUT_VERSION | GATE_VERSION | BIAS_VERSION | MEMORY_VERSION | ATTENTION_VERSION | DISTANCE_BIAS_VERSION | SYNAPSE_INT8_VERSION | DECLARATIVE_VERSION | DECLARATIVE_SYNAPSE_INT8_VERSION) {
        return Err(format!("unsupported NERVA Token archive version {version}").into());
    }
    if declarative != has_declarative_readout(version) {
        return Err("NERVA Token archive requires the matching declarative or base loader".into());
    }
    let kind = header[10];
    if has_compressed_synapses(version) && kind == TRAINING {
        return Err("compressed synapses require an inference archive".into());
    }
    if kind != expected_kind && !(expected_kind == INFERENCE && kind == INT8_INFERENCE) {
        return Err("NERVA Token archive has the wrong kind for this loader".into());
    }

    let mut scratch = [0; 4096];
    let (mut archive, weights, mut reader) = if kind == INT8_INFERENCE {
        let (quantized, (reader, _)): (QuantizedArchive<QuantizedTokenWeights>, _) =
            postcard::from_io((reader, &mut scratch))?;
        (quantized.base, Some(quantized.weights), reader)
    } else {
        let (base, (reader, _)): (Archive, _) = postcard::from_io((reader, &mut scratch))?;
        (base, None, reader)
    };
    if version == ATTENTION_VERSION || has_relative_bias(version) {
        let ((halting, normalization, gate_channels, bias_offsets, memory_offsets, attention_scales), (remaining, _)) =
            postcard::from_io((reader, &mut scratch))?;
        archive.model.halting = halting;
        archive.model.readout_normalization = normalization;
        archive.model.gate_channels = gate_channels;
        archive.model.bias_offsets = bias_offsets;
        archive.model.memory_offsets = memory_offsets;
        archive.model.attention_scales = attention_scales;
        reader = remaining;
        if has_relative_bias(version) {
            let (bias, (remaining, _)) = postcard::from_io((reader, &mut scratch))?;
            archive.model.attention_relative_bias = bias;
            reader = remaining;
        }
    } else if version == MEMORY_VERSION {
        let ((halting, normalization, gate_channels, bias_offsets, memory_offsets), (remaining, _)) =
            postcard::from_io((reader, &mut scratch))?;
        archive.model.halting = halting;
        archive.model.readout_normalization = normalization;
        archive.model.gate_channels = gate_channels;
        archive.model.bias_offsets = bias_offsets;
        archive.model.memory_offsets = memory_offsets;
        reader = remaining;
    } else if version == BIAS_VERSION {
        let ((halting, normalization, gate_channels, bias_offsets), (remaining, _)) =
            postcard::from_io((reader, &mut scratch))?;
        archive.model.halting = halting;
        archive.model.readout_normalization = normalization;
        archive.model.gate_channels = gate_channels;
        archive.model.bias_offsets = bias_offsets;
        reader = remaining;
    } else if version == GATE_VERSION {
        let ((halting, normalization, gate_channels), (remaining, _)) =
            postcard::from_io((reader, &mut scratch))?;
        archive.model.halting = halting;
        archive.model.readout_normalization = normalization;
        archive.model.gate_channels = gate_channels;
        reader = remaining;
    } else if version == READOUT_VERSION {
        let ((halting, normalization), (remaining, _)) = postcard::from_io((reader, &mut scratch))?;
        archive.model.halting = halting;
        archive.model.readout_normalization = normalization;
        reader = remaining;
    } else if version == HALTING_VERSION {
        let (halting, (remaining, _)) = postcard::from_io((reader, &mut scratch))?;
        archive.model.halting = Some(halting);
        reader = remaining;
    }
    let compressed_synapses = if has_compressed_synapses(version) {
        let (synapses, (remaining, _)): (QuantizedSynapses, _) =
            postcard::from_io((reader, &mut scratch))?;
        let topology = &archive.model.topology;
        let weights = synapses.expand(topology)?;
        let by_id: std::collections::BTreeMap<_, _> = topology.synapses()
            .map(|synapse| synapse.id().get()).zip(weights).collect();
        let graph = &mut archive.model.graph;
        if graph.values.len() != 3 || graph.synapse_ids.len() != by_id.len() {
            return Err("invalid graph parameter count in compressed inference archive".into());
        }
        let mut expanded = Vec::with_capacity(by_id.len() + graph.values.len());
        for id in &graph.synapse_ids {
            expanded.push(*by_id.get(id).ok_or("compressed synapse identity missing from topology")?);
        }
        expanded.append(&mut graph.values);
        graph.values = expanded;
        reader = remaining;
        Some(synapses)
    } else {
        None
    };
    let readout = if declarative {
        let (operations, (remaining, _)) = postcard::from_io((reader, &mut scratch))?;
        reader = remaining;
        Some(context::decode(operations)?)
    } else {
        None
    };
    let merges: Vec<(usize, usize)> = if archive_version & SUBWORD_FLAG != 0 {
        let (merges, (remaining, _)) = postcard::from_io((reader, &mut scratch))?;
        reader = remaining;
        merges
    } else {
        Vec::new()
    };
    if archive_version & SLOW_GROUPS_FLAG != 0 {
        let (groups, (remaining, _)) = postcard::from_io((reader, &mut scratch))?;
        archive.model.slow_retention_groups = groups;
        if archive.model.slow_retention_groups.is_empty() {
            return Err("slow retention extension must contain groups".into());
        }
        reader = remaining;
    }
    if !reader.fill_buf()?.is_empty() {
        return Err("unexpected bytes after NERVA Token archive".into());
    }
    let tokenizer = Tokenizer::from_symbols(archive.symbols, merges)?;
    let mut model = TokenModel::from_snapshot(&archive.model, weights)?;
    if matches!(storage, SynapseStorage::Compact)
        && let Some(synapses) = &compressed_synapses
    {
        model.use_quantized_synaptic_magnitudes(synapses)?;
    }
    if tokenizer.vocab_size() != model.vocab_size() {
        return Err("archive vocabulary does not match model dimensions".into());
    }
    if let Some(readout) = &readout {
        model.validate_declarative_readout(readout.clone())?;
    }
    if expected_kind == INFERENCE {
        model.enter_inference();
    }
    Ok((model, tokenizer, readout))
}

/// Publishes a fully written file with a single rename in the same directory.
fn publish(path: &Path, write: impl FnOnce(&mut File) -> TokenResult<()>) -> TokenResult<()> {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    let parent = path
        .parent()
        .ok_or("archive destination must be a file path")?;
    let name = path
        .file_name()
        .ok_or("archive destination must have a filename")?;
    let (temp, mut file) = loop {
        let counter = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let mut temporary_name = name.to_os_string();
        temporary_name.push(format!(".{}.{}.tmp", std::process::id(), counter));
        let temp = parent.join(temporary_name);
        match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => break (temp, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    };
    let written = write(&mut file).and_then(|()| file.sync_all().map_err(Into::into));
    drop(file);
    let result = written.and_then(|()| fs::rename(&temp, path).map_err(Into::into));
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}
