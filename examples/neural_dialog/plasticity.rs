//! Select existing training mechanisms independently. The selector only
//! restricts the phase scheduler. It cannot change inference or grant
//! structural edits during fine-tuning.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Plasticity {
    pub oja: bool,
    pub growth: bool,
    pub formation: bool,
    pub pruning: bool,
}

impl Plasticity {
    pub const FULL: Self = Self {
        oja: true,
        growth: true,
        formation: true,
        pruning: true,
    };

    pub fn parse(arg: &str) -> TokenResult<Self> {
        let mut p = Self::default();
        for name in arg.split(',') {
            let switch = match name {
                "oja" => &mut p.oja,
                "growth" => &mut p.growth,
                "formation" => &mut p.formation,
                "pruning" => &mut p.pruning,
                _ => return Err("select from oja,growth,formation,pruning".into()),
            };
            if *switch {
                return Err("duplicate plasticity mechanism".into());
            }
            *switch = true;
        }
        Ok(p)
    }

    pub fn resolve(plastic: bool, selected: Option<Self>) -> TokenResult<Self> {
        match (plastic, selected) {
            (false, Some(_)) => Err("--plasticity requires the plastic training policy".into()),
            (false, None) => Ok(Self::default()),
            (true, profile) => Ok(profile.unwrap_or(Self::FULL)),
        }
    }

    /// The order of names in the command line does not matter.
    pub fn key(self) -> [u8; 4] {
        [self.oja, self.growth, self.formation, self.pruning].map(u8::from)
    }

    pub fn at(self, phase: TrainingPhase, edit_window: bool) -> Self {
        let active = edit_window && phase != TrainingPhase::FineTuning;
        Self {
            oja: self.oja,
            growth: active && self.growth && phase == TrainingPhase::Development,
            formation: active && self.formation,
            pruning: active && self.pruning,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subsets_are_canonical_and_only_restrict_the_phase() -> TokenResult<()> {
        let mut keys = std::collections::BTreeSet::new();
        for mask in 1..16 {
            let names = ["oja", "growth", "formation", "pruning"]
                .into_iter()
                .enumerate()
                .filter_map(|(i, s)| (mask & (1 << i) != 0).then_some(s))
                .collect::<Vec<_>>();
            let p = Plasticity::parse(&names.join(","))?;
            assert!(keys.insert(p.key()));
            let reversed = names.into_iter().rev().collect::<Vec<_>>().join(",");
            assert_eq!(p, Plasticity::parse(&reversed)?);
            assert_eq!(p, p.at(TrainingPhase::Development, true));
            let closed = Plasticity {
                oja: p.oja,
                ..Default::default()
            };
            for phase in [
                TrainingPhase::Development,
                TrainingPhase::Consolidation,
                TrainingPhase::FineTuning,
            ] {
                assert_eq!(p.at(phase, false), closed);
            }
            assert_eq!(
                p.at(TrainingPhase::Consolidation, true),
                Plasticity { growth: false, ..p }
            );
            assert_eq!(p.at(TrainingPhase::FineTuning, true), closed);
        }
        assert_eq!(Plasticity::resolve(true, None)?, Plasticity::FULL);
        assert_eq!(Plasticity::resolve(false, None)?, Plasticity::default());
        assert!(Plasticity::resolve(false, Some(Plasticity::FULL)).is_err());
        for arg in ["", "oja,", ",pruning", "none", "growth,growth", "oja,form"] {
            assert!(Plasticity::parse(arg).is_err());
        }
        Ok(())
    }
}
