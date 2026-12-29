//! Optional, passive inspection of the last K updates. The loss of batch
//! s belongs to the graph before update s, not the one written afterwards.
use super::*;
use std::fs;
use std::path::PathBuf;

pub(super) struct Tail {
    first: usize,
    directory: PathBuf,
    table: BufWriter<File>,
    writes: Writes,
}

impl Tail {
    pub fn new(
        plan: &snapshot::Plan,
        steps: usize,
        resumed_step: usize,
    ) -> TokenResult<Option<Self>> {
        let Some((count, directory)) = plan.options.inspect.as_ref() else {
            return Ok(None);
        };
        if *count == 0 || *count > steps - resumed_step || plan.options.stop.is_some() {
            return Err("inspect a positive number of remaining updates without --stop-at".into());
        }
        fs::create_dir(directory)?;
        let mut table = BufWriter::new(File::create_new(directory.join("updates.tsv"))?);
        writeln!(
            table,
            "update\tepoch\ttargets\tloss_before\tgate_recurrent\tgate_input\tgate_bias\tslow_retention\tslow_input\tslow_coupling"
        )?;
        Ok(Some(Self {
            first: steps - count + 1,
            directory: directory.clone(),
            table,
            writes: plan.recipe.writes,
        }))
    }

    fn export(&self, step: usize, model: &NeuralTokenModel, tok: &Tokenizer) -> TokenResult<()> {
        let path = self.directory.join(format!("step-{step:08}.nvt"));
        self.writes.export(
            &model.inference_checkpoint()?,
            tok,
            BufWriter::new(File::create_new(path)?),
        )
    }

    pub fn before(
        &self,
        step: usize,
        model: &NeuralTokenModel,
        tok: &Tokenizer,
    ) -> TokenResult<()> {
        if step == self.first {
            self.export(step - 1, model, tok)?;
        }
        Ok(())
    }

    pub fn after(
        &mut self,
        run: &snapshot::State,
        epoch: usize,
        batch: (u64, f32),
        model: &NeuralTokenModel,
        tok: &Tokenizer,
    ) -> TokenResult<()> {
        if run.step < self.first {
            return Ok(());
        }
        let (targets, loss) = batch;
        self.export(run.step, model, tok)?;
        let cell = model
            .execution()
            .continuous_params()
            .ok_or("missing continuous cell")?;
        write!(self.table, "{}\t{epoch}\t{targets}\t{loss}", run.step)?;
        for triple in [
            cell.gate.map(|g| [g.recurrent, g.input, g.bias]),
            cell.slow.map(|s| [s.retention, s.input_gain, s.coupling]),
        ] {
            if let Some([a, b, c]) = triple {
                write!(self.table, "\t{a}\t{b}\t{c}")?;
            } else {
                write!(self.table, "\t\t\t")?;
            }
        }
        writeln!(self.table)?;
        self.table.flush()?;
        Ok(())
    }
}
