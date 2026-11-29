//! End-to-end CPU greedy parity test for Hy4-flash + built-in DFly2.

use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings, Weight};
use tessera_interp::Tensor;
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_speculate::{DflyDrafter, DflySpeculate};

fn synth_weights(g: &Graph, mut s: u64) -> Vec<Weight> {
    g.weights
        .iter()
        .map(|w| {
            let shape: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                    .collect();
            let data = (0..shape.iter().product::<usize>())
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((s >> 40) as f32 / (1u32 << 24) as f32) - 0.5) * 0.2
                })
                .collect();
            Weight::Floats(Tensor::f32(shape, data))
        })
        .collect()
}

#[test]
fn dfly_matches_target() {
    let mut cfg = hy4::Config::hy4_small();
    cfg.stack.max_seqs = 1;
    cfg.stack.max_context = 32;
    let dcfg = dfly::DflyConfig {
        layers: 1,
        vocab: cfg.stack.vocab,
        hidden: cfg.stack.hidden,
        heads: cfg.stack.heads,
        q_lora: cfg.q_latent,
        kv_lora: cfg.latent,
        nope: cfg.nope,
        rope: cfg.rope,
        v_head: cfg.stack.head_dim,
        intermediate: 48,
        hc_intermediate: cfg.stack.hidden,
        rope_theta: cfg.rope_theta_dsa,
        eps: cfg.eps,
        mask_token: (cfg.stack.vocab - 1) as u32,
        target_kv_layers: vec![1],
        draft_k: 3,
        slots: 1,
        max_context: 32,
    };
    let mut plain_cfg = cfg.clone();
    plain_cfg.stack.taps.clear();
    let plain_g = hy4::stepper::<PlainLatent>(&plain_cfg);
    cfg.stack.taps = dcfg.target_taps(cfg.stack.layers);
    let tapped_g = hy4::stepper::<PlainLatent>(&cfg);
    let dfly_g = dfly::stepper(&dcfg);
    let target_w = synth_weights(&plain_g, 7);
    let dfly_w = synth_weights(&dfly_g, 19);
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let mut base = Engine::open(plain_g, 32, &recipe, &settings).unwrap();
    base.load(&target_w).unwrap();
    let mut target = Engine::open(tapped_g, 32, &recipe, &settings).unwrap();
    target.load(&target_w).unwrap();
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    for (at, w) in dfly_w.iter().enumerate() {
        drafter.load_weight(at as u32, w).unwrap();
    }
    let req = || Request {
        tokens: vec![1, 3, 5, 7, 9, 11],
        max_tokens: 10,
        ..Request::default()
    };
    let (mut ref_toks, mut spec_toks) = (Vec::new(), Vec::new());
    base.generate(req(), &mut |ev| {
        if let Event::Token(t) = ev {
            ref_toks.push(t);
        }
    })
    .unwrap();
    let mut spec = DflySpeculate::new(&mut target, &mut drafter).unwrap();
    spec.generate(req(), &mut |ev| {
        if let Event::Token(t) = ev {
            spec_toks.push(t);
        }
        true
    })
    .unwrap();
    assert_eq!(spec_toks, ref_toks);
}
