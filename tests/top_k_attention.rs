use nerva::compute::tensor::attention::{Attention, AttentionMask, TopKAttention};
use nerva_token::{
    AttentionReadout, TokenConfig, TokenModel, TokenResult, greedy_with_top_k_attention,
};
use std::num::NonZeroUsize;

#[test]
fn streaming_top_k_reuses_causal_keys_after_wrap() -> TokenResult<()> {
    let mut baseline = TokenModel::new(8, TokenConfig::default())?;
    let mut model = TokenModel::new(8, TokenConfig::default())?;
    let options = AttentionReadout {
        window: NonZeroUsize::new(3).unwrap(),
        mix: 0.4,
        rotary_base: None,
    };
    let k = NonZeroUsize::MIN;
    let mut session = model.top_k_attention_session(options, k)?;
    let tokens = [1, 2, 3, 5, 6, 0, 1, 7];
    let mut history = Vec::new();
    for (position, token) in tokens.into_iter().enumerate() {
        let features = baseline.forward(token)?.features;
        let width = features.len();
        history.extend_from_slice(&features);
        let visible = (position + 1).min(options.window.get());
        let keys = &history[history.len() - visible * width..];
        let tape = Attention::forward_top_k(
            &features,
            keys,
            keys,
            width,
            width,
            TopKAttention {
                keys: k,
                mask: AttentionMask::Causal {
                    query_offset: visible - 1,
                },
                relative_bias: &[],
            },
        )?;
        let observed = session.forward(token)?;
        if position == 0 {
            assert_eq!(observed.features, features);
        } else {
            for ((&value, &context), feature) in
                features.iter().zip(tape.output()).zip(observed.features)
            {
                assert_eq!(feature, (1.0 - options.mix) * value + options.mix * context);
            }
        }
        assert_eq!(session.cached_tokens(), visible);
    }
    drop(session);
    let first = greedy_with_top_k_attention(&mut model, &tokens[..2], 4, options, k)?;
    let second = greedy_with_top_k_attention(&mut model, &tokens[..2], 4, options, k)?;
    assert_eq!(first, second);
    assert_eq!(first.len(), 6);
    Ok(())
}
