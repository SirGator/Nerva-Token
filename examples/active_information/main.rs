//! E-32. Run with --features checkpoint and a local gutenberg-prose directory.
#[cfg(feature = "checkpoint")]
mod archive;
#[cfg(feature = "checkpoint")]
mod experiment;
#[cfg(feature = "checkpoint")]
use experiment::Predictor;

#[cfg(feature = "checkpoint")]
fn main() -> nerva_token::TokenResult<()> {
    let (args, strict) = experiment::arguments();
    let [directory, draw] = &args[..] else {
        return Err("expected [--disjoint] CORPUS DRAW".into());
    };
    let root = std::path::Path::new(directory);
    experiment::compare("archive", root, draw.parse()?, false, strict, |seed| {
        archive::load(root, seed)
    })
}

#[cfg(not(feature = "checkpoint"))]
fn main() -> nerva_token::TokenResult<()> {
    Err("active_information needs --features checkpoint".into())
}
