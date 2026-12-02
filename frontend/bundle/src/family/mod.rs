//! Model families, each registered with `arch!`.

pub(crate) mod decoder;
pub mod encoder;
pub mod ergo;
pub mod ernie55;
#[cfg(test)]
mod ernie55_test;
pub mod flux2;
pub(crate) mod gemma4;
pub mod hy4;
pub(crate) mod inkling2;
pub mod kimi_k31;
#[cfg(test)]
mod kimi_k31_test;
pub mod mla;
#[cfg(test)]
mod mla_test;
pub mod qwen35;
pub(crate) mod qwen3_vl;
pub mod qwen4_exp;
pub mod tagger;
pub mod vae;

use crate::arch::Ask;
use crate::family::qwen3_vl::{image_token_id_from, pixel_bounds};
use crate::names::Rule;
use crate::{DecoderVision, Loaded, LoadedVision, Overrides, VisionKind, pull_raw};
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_checkpoint::Offer;
use tessera_engine::Graph;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub(crate) type VisionOffer = (Option<PathBuf>, Box<dyn Offer>);

/// Locates vision weights from `--vision-path`, `sidecars`, or `dir`.
pub(crate) fn vision_offer(
    dir: &Path,
    manifest: Option<&str>,
    overrides: &Overrides,
    sidecars: &[&str],
    sentinel: &str,
) -> Result<Option<VisionOffer>> {
    let has = |o: &dyn Offer| o.slices().iter().any(|s| s.name == sentinel);
    if let Some(path) = overrides.vision_path() {
        let offer = tessera_checkpoint::open(path, None)?;
        if !has(offer.as_ref()) {
            return Err(format!("{}: missing {sentinel}", path.display()).into());
        }
        return Ok(Some((Some(path.to_path_buf()), offer)));
    }
    for rel in sidecars {
        let sidecar = dir.join(rel);
        if sidecar.is_file()
            && let Ok(offer) = tessera_checkpoint::open(&sidecar, None)
            && has(offer.as_ref())
        {
            return Ok(Some((Some(sidecar), offer)));
        }
    }
    if let Ok(offer) = tessera_checkpoint::open(dir, manifest)
        && has(offer.as_ref())
    {
        return Ok(Some((None, offer)));
    }
    Ok(None)
}

/// Builds a shared `DecoderVision` descriptor when sidecar or weights exist.
#[allow(clippy::too_many_arguments)]
pub(crate) fn vision_desc(
    ask: &Ask,
    kind: VisionKind,
    sidecars: &[&str],
    sentinel: &str,
    bounds: (usize, usize),
    default_tok: u32,
    factor: usize,
    pos_grid: usize,
) -> Result<Option<DecoderVision>> {
    let (min_pixels, max_pixels) = pixel_bounds(ask.dir, bounds);
    let Some((vision_path, _)) =
        vision_offer(ask.dir, ask.manifest, ask.overrides, sidecars, sentinel)?
    else {
        return Ok(None);
    };
    let max_merged = (max_pixels / (factor * factor).max(1)).max(1);
    let image_token = image_token_id_from(ask.json, default_tok);
    Ok(Some(DecoderVision {
        kind,
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid,
        min_pixels,
        max_pixels,
        image_token,
        max_merged,
    }))
}

/// Loads vision graph weights onto the vision worker thread.
pub(crate) fn pull_vision(
    vis: &DecoderVision,
    sidecars: &[&str],
    sentinel: &str,
    graph: Graph,
    depth: u64,
    rules: &[Rule],
    newline: Option<Vec<f32>>,
) -> Result<LoadedVision> {
    let mut overrides = Overrides::default();
    if let Some(path) = &vis.vision_path {
        overrides.set_vision_path(path.clone());
    }
    let (_, offer) = vision_offer(
        &vis.dir,
        vis.manifest.as_deref(),
        &overrides,
        sidecars,
        sentinel,
    )?
    .ok_or("missing vision weights in checkpoint")?;
    let (raw, pins) = pull_raw(&graph, offer.as_ref(), depth, &[rules], &|_| None)?;
    let weights = raw.into_iter().map(Loaded::into_weight).collect();
    Ok(LoadedVision {
        graph,
        weights,
        pins,
        newline,
    })
}
