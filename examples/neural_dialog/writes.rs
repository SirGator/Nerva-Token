//! The direct graph archive does not choose the fast write coefficients.
//! Pin non-default choices to the exported dialogue graph rather than
//! relying on a matching set of runtime flags.
use super::*;
use std::io::{Read, Write};

const MAGIC: [u8; 8] = *b"NVTDYNA1";

#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Writes([f32; 5]);

impl Default for Writes {
    fn default() -> Self {
        Self([0.65, -0.5, 12., 9., 8.])
    }
}

impl Writes {
    pub(super) fn parse(args: &[String]) -> TokenResult<Self> {
        if args.len() != 5 {
            return Err("expected scale, bias, coactivity, magnitude and agreement".into());
        }
        let mut values = [0.; 5];
        for (x, a) in values.iter_mut().zip(args) {
            *x = a.parse()?;
        }
        let spec = Self(values);
        spec.rule()?;
        Ok(spec)
    }

    /// Override only the magnitude of the local write for an intervention.
    /// No coefficient in the loaded checkpoint or the trained graph changes.
    pub(super) fn probe_scale(mut self, scale: &str) -> TokenResult<Self> {
        self.0[0] = scale.parse()?;
        self.rule()?;
        Ok(self)
    }

    pub(super) fn rule(self) -> TokenResult<ActivityTrace> {
        let [scale, bias, drive, magnitude, agreement] = self.0;
        if !(0.0..=1.0).contains(&scale) {
            return Err("expected a finite write scale in [0,1]".into());
        }
        Ok(ActivityTrace {
            gate: SynapticWriteGate::new([bias, drive, magnitude, agreement])?,
            scale,
            peak_retention: 0.5,
            release_fraction: 0.5,
            delayed: false,
            threshold: 1e-5,
        })
    }

    pub(super) fn export(
        self,
        checkpoint: &NeuralTokenCheckpoint,
        tokenizer: &Tokenizer,
        mut out: impl Write,
    ) -> TokenResult<()> {
        self.rule()?;
        if self != Self::default() {
            out.write_all(&MAGIC)?;
            for x in self.0 {
                out.write_all(&x.to_le_bytes())?;
            }
        }
        checkpoint.write_with_tokenizer(tokenizer, &mut out)?;
        out.flush()?;
        Ok(())
    }

    pub(super) fn read(
        mut input: impl Read,
    ) -> TokenResult<(Self, NeuralTokenCheckpoint, Tokenizer)> {
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        if magic != MAGIC {
            let (graph, tokenizer) =
                NeuralTokenCheckpoint::read_with_tokenizer(magic.as_slice().chain(input))?;
            return Ok((Self::default(), graph, tokenizer));
        }
        let mut values = [0.; 5];
        for x in &mut values {
            let mut buf = [0; 4];
            input.read_exact(&mut buf)?;
            *x = f32::from_le_bytes(buf);
        }
        let spec = Self(values);
        spec.rule()?;
        let (graph, tokenizer) = NeuralTokenCheckpoint::read_with_tokenizer(input)?;
        Ok((spec, graph, tokenizer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn change_only_the_probe_write_scale() -> TokenResult<()> {
        let saved = Writes([0.65, -0.5, 12., -6., -12.]);
        assert_eq!(saved.probe_scale("0")?.0, [0., -0.5, 12., -6., -12.]);
        assert_eq!(saved.probe_scale("0.65")?, saved);
        assert_eq!(saved.0[0], 0.65);
        for bad in ["-0.1", "1.1", "nan", "inf", ""] {
            assert!(saved.probe_scale(bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn reject_invalid_write_controls() {
        for text in [
            "1 1",
            "1.1 1 1 1 1",
            "NaN 1 2 3 4",
            "1 1 1 inf 1",
            "0 1 1 -65 0",
        ] {
            let values = text
                .split_whitespace()
                .map(str::to_string)
                .collect::<Vec<_>>();
            assert!(Writes::parse(&values).is_err());
        }
        let mut broken = MAGIC.to_vec();
        broken.extend_from_slice(&f32::NAN.to_le_bytes());
        broken.extend_from_slice(&[0; 16]);
        assert!(Writes::read(broken.as_slice()).is_err());
        assert!(Writes::read(MAGIC.as_slice()).is_err());
    }
}
