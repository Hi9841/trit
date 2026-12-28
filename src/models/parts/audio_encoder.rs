//! The audio encoder of Whisper, which Voxtral and MOSS run too: a conv stem
//! (stride 1, then 2) with GELU, learned positions, pre-norm layers, and a
//! final norm.

use crate::config::Json;
use crate::cpu::kernels::{QuantRef, QuantSlab, QuantSpec, Quantized};
use crate::cpu::{activation, buf::Buf, gemm::Dense, int8::Int8, team, tensors::Tensors};
use crate::layers::{
    add_into, attention_with, conv_columns, linear, stacked, Gelu, HeadMajor, HeadTiles, Norm,
};
use crate::models::parts::silence::{Counts, Thinned};

/// The exact GELU, as OpenAI Whisper and Transformers compute it. With 5
/// beams it gives 768 and 479 errors (tiny, base.en) on the 456 English
/// test clips, the tanh form of whisper.cpp 766 and 480; greedy, the tanh
/// form makes 2 fewer errors each. Beam search is the default, so exact.
pub const GELU: Gelu = Gelu::Exact;

struct EncoderLayer {
    norm_attn: Norm,
    /// q, k, v stacked: one product.
    qkv: Dense,
    out: Dense,
    norm_ffn: Norm,
    fc1: Dense,
    fc2: Dense,
}

pub struct Encoder {
    d: usize,
    heads: usize,
    mels: usize,
    positions: usize,
    /// 1 of this many positions of silence runs (`silence`).
    keep: usize,
    conv1: Dense,
    conv2: Dense,
    embed_positions: Vec<f32>,
    layers: Vec<EncoderLayer>,
    norm: Norm,
    #[cfg(feature = "gpu")]
    gpu_encoder: Option<crate::gpu::audio_encoder::AudioEncoder>,
}

/// mel bins, and positions.
pub struct EncoderShape {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub mels: usize,
    pub positions: usize,
    /// 1 of this many positions of silence runs, 1 for all (`silence`).
    pub keep: usize,
}

/// What the encoder gives for a window.
pub struct Encoded {
    /// `[t][d]`, with `t` the positions of the window or fewer.
    pub values: Buf,
    /// How many positions each row stands for, when some stand for several.
    pub(crate) counts: Option<Counts>,
}

impl Encoded {
    /// Of an encoder that runs every position.
    #[cfg(feature = "gpu")]
    pub(crate) fn whole(values: Buf) -> Self {
        let counts = None;
        Self { values, counts }
    }
}

impl EncoderShape {
    /// The shape under `encoder_config` of a model that reuses this encoder.
    pub fn parse(json: &Json) -> Result<Self, String> {
        let e = |key: &str| json.num(&format!("encoder_config.{key}"));
        Ok(Self {
            d: e("hidden_size")?,
            layers: e("num_hidden_layers")?,
            heads: e("num_attention_heads")?,
            ffn: e("intermediate_size")?,
            mels: e("num_mel_bins")?,
            positions: e("max_source_positions")?,
            keep: 1,
        })
    }
}

impl Encoder {
    /// The encoder whose tensors are under `prefix` (`model.encoder`).
    pub fn load(t: &Tensors, prefix: &str, shape: EncoderShape) -> Result<Self, String> {
        let EncoderShape {
            d,
            layers,
            heads,
            ffn,
            mels,
            positions,
            keep,
        } = shape;
        let conv1 = linear(t, &format!("{prefix}.conv1"), d, 3 * mels)?;
        let conv2 = linear(t, &format!("{prefix}.conv2"), d, 3 * d)?;
        let layers = team::map(layers, |i| -> Result<EncoderLayer, String> {
            let p = format!("{prefix}.layers.{i}");
            let attn = |n: &str| format!("{p}.self_attn.{n}");
            Ok(EncoderLayer {
                norm_attn: Norm::load(t, &format!("{p}.self_attn_layer_norm"), d)?,
                qkv: stacked(
                    t,
                    &[&attn("q_proj"), &attn("k_proj"), &attn("v_proj")],
                    d,
                    d,
                )?,
                out: linear(t, &attn("out_proj"), d, d)?,
                norm_ffn: Norm::load(t, &format!("{p}.final_layer_norm"), d)?,
                fc1: linear(t, &format!("{p}.fc1"), ffn, d)?,
                fc2: linear(t, &format!("{p}.fc2"), d, ffn)?,
            })
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        let embed_positions =
            t.f32_len(&format!("{prefix}.embed_positions.weight"), positions * d)?;
        let norm = Norm::load(t, &format!("{prefix}.layer_norm"), d)?;
        #[cfg(feature = "gpu")]
        let gpu_encoder = if t.device() == crate::Device::Gpu {
            match gpu_encoder(&shape, &conv1, &conv2, &embed_positions, &layers, &norm) {
                Ok(encoder) => Some(encoder),
                Err(error) => {
                    crate::gpu::log_fallback(&error);
                    None
                }
            }
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            embed_positions,
            layers,
            norm,
            d,
            heads,
            mels,
            positions,
            keep,
            #[cfg(feature = "gpu")]
            gpu_encoder,
        })
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn has_gpu(&self) -> bool {
        self.gpu_encoder.is_some()
    }

    #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
    pub(crate) fn on_gpu(&self) -> Option<&crate::gpu::audio_encoder::AudioEncoder> {
        self.gpu_encoder.as_ref()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn attach_cross_kv(
        &self,
        mats: Vec<crate::gpu::encoder::Mat>,
    ) -> Result<(), String> {
        let Some(encoder) = &self.gpu_encoder else {
            return Err("audio encoder has no GPU instance".into());
        };
        encoder.attach_cross_kv(mats)
    }

    /// Runs the encoder and all attached decoder `cross_kv` projections in one GPU submit.
    #[cfg(feature = "gpu")]
    pub(crate) fn encode_cross_kv(&self, mel: &[f32]) -> Option<Encoded> {
        self.gpu_encoder.as_ref()?.try_encode_cross_kv(mel)
    }

    /// The encoder output for one window of `2 * positions x mels` features.
    /// The silence after the audio runs too: encoding only the positions the
    /// audio covers raised whisper-base.en from 3.42 % to 49 % WER on
    /// LibriSpeech. But a few positions of it can stand for all (`silence`).
    pub fn encode(&self, mel: &[f32]) -> Encoded {
        #[cfg(feature = "gpu")]
        if let Some(encoder) = &self.gpu_encoder {
            if let Some(encoded) = crate::gpu::try_run(|| encoder.encode(mel)) {
                return encoded;
            }
        }
        #[cfg(feature = "gpu")]
        let _host = self.gpu_encoder.is_some().then(HostProducts::new);
        let d = self.d;
        let thin = Thinned::of(mel, self.mels, self.positions, self.keep);
        let short = thin.as_ref().map(|thin| thin.features(mel, self.mels));
        let mel = short.as_deref().unwrap_or(mel);
        let frames = mel.len() / self.mels;
        let conv = |conv: &Dense, x: &[f32], width, stride, out| {
            let columns = conv_columns(x, (frames, width), (3, stride, 1), out);
            let mut rows = conv.forward(&columns, out);
            GELU.apply(&mut rows, d);
            rows
        };
        let h = conv(&self.conv1, mel, self.mels, 1, frames);
        let mut x = conv(&self.conv2, &h, d, 2, frames / 2);
        drop(h);
        let mut places = None;
        if let Some(thin) = &thin {
            let t = thin.positions.len();
            let (mut rows, mut of_rows) = (Buf::scratch(t * d), Buf::scratch(t * d));
            for (i, &position) in thin.positions.iter().enumerate() {
                rows[i * d..][..d].copy_from_slice(&x[thin.row(i) * d..][..d]);
                of_rows[i * d..][..d].copy_from_slice(&self.embed_positions[position * d..][..d]);
            }
            (x, places) = (rows, Some(of_rows));
        }
        let places = places.as_deref().unwrap_or(&self.embed_positions);
        let counts = thin.map(|thin| thin.counts);
        let values = self.run_layers(x, places, counts);
        Encoded { values, counts }
    }

    /// The layers over `x`, the rows of the convolutions, whose positions have
    /// the embeddings `places`.
    fn run_layers(&self, mut x: Buf, places: &[f32], counts: Option<Counts>) -> Buf {
        let (d, positions) = (self.d, x.len() / self.d);
        if let Some(blocks) = self.persistent_blocks() {
            self.encode_persistent(&blocks, &mut x, places, counts);
            return x;
        }
        if self.layers.is_empty() {
            add_into(&mut x, places);
            return self.norm.apply(&x, d);
        }
        let mut normed = self.layers[0].norm_attn.residual(&mut x, places, 1.0);
        for (i, layer) in self.layers.iter().enumerate() {
            let att_out = {
                let att = {
                    let qkv = layer.qkv.forward(&normed, positions);
                    drop(normed);
                    let kv = HeadMajor::new(
                        (&qkv[d..], 3 * d),
                        (&qkv[2 * d..], 3 * d),
                        positions,
                        (d / self.heads, self.heads),
                    )
                    .counted(counts);
                    attention_with((&qkv, 3 * d), &kv, positions, (d, self.heads), false)
                };
                layer.out.forward(&att, positions)
            };
            let normed_ffn = layer.norm_ffn.residual(&mut x, &att_out, 1.0);
            drop(att_out);
            let ffn_out = layer
                .fc1
                .forward_gelu_pair(&layer.fc2, &normed_ffn, positions, GELU);
            normed = match self.layers.get(i + 1) {
                Some(next) => next.norm_attn.residual(&mut x, &ffn_out, 1.0),
                None => self.norm.residual(&mut x, &ffn_out, 1.0),
            };
        }
        normed
    }
}

/// Frames of one tile of the persistent encoder: whole strips of keys.
const STRIP: usize = 96;
/// The most values in one scale group, or outputs in one unit, of a tile.
const MAX_GROUP: usize = 128;
/// Queries of one head in one attention task.
const QUERY_ROWS: usize = 48;
/// Bytes of quantized input in one piece of a product.
const PIECE_BYTES: usize = 256 << 10;

thread_local! {
    static TILES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn release_scratch() {
    crate::cpu::buf::discard(&TILES);
}

/// An int8 layer: the weights, the bias, and the form of its quantized input.
#[derive(Clone, Copy)]
pub(crate) struct QLayer<'a> {
    pub(crate) w: &'a Int8,
    pub(crate) bias: Option<&'a [f32]>,
    pub(crate) spec: QuantSpec,
}

impl<'a> QLayer<'a> {
    pub(crate) fn of(dense: &'a Dense) -> Option<Self> {
        let (w, bias) = dense.as_int8()?;
        let spec = w.quant_spec()?;
        let fits = spec.group <= MAX_GROUP && w.unit_rows() <= MAX_GROUP;
        (fits && !dense.has_gpu_copy()).then_some(Self { w, bias, spec })
    }

    /// `x += layer(q)` for this participant's own output columns: the same in
    /// each step of a decoder, so their weights can stay in its caches.
    ///
    /// # Safety
    /// `x` has `m` rows of all outputs, and every participant is in this phase.
    pub(crate) unsafe fn add_own(
        self,
        w: &team::Worker<'_>,
        q: QuantRef<'_>,
        x: *mut f32,
        d: usize,
    ) {
        let (units, m) = (w.range(self.w.units()), q.m);
        self.w
            .forward_q_units_residual(q, units, 0..m, self.bias, 1.0, x, d);
    }
}

/// The int8 layers of one encoder layer.
struct QBlock<'a> {
    qkv: QLayer<'a>,
    out: QLayer<'a>,
    fc1: QLayer<'a>,
    fc2: QLayer<'a>,
}

/// What the phases of one persistent run share. Between two barriers every
/// participant runs the same phase; a phase writes ranges that its tasks own
/// and reads what earlier phases wrote.
struct Run<'a> {
    t: usize,
    d: usize,
    heads: usize,
    ffn: usize,
    /// The residual stream, `[t][d]`.
    x: team::SendPtr<f32>,
    /// Q as `[head][t][hd]`.
    q: team::SendPtr<f32>,
    kv: HeadTiles,
    /// The quantized input of the next product: `d` values a row, or `ffn`.
    q_d: QuantSlab<'a>,
    q_ff: QuantSlab<'a>,
}

/// The rows of one piece of a product with inputs of `k` values.
fn piece_rows(k: usize) -> usize {
    (PIECE_BYTES / k / STRIP).clamp(1, 2) * STRIP
}

/// The phases. Safety of each: call it from every participant of one
/// `team::persistent_run`, between the same two barriers, with the buffers
/// of `Run` alive.
impl Run<'_> {
    /// `q_d` gets the rows of `x` after `norm`, quantized for `spec`. `add`
    /// goes into `x` first.
    unsafe fn norm_quant(
        &self,
        w: &team::Worker<'_>,
        add: Option<&[f32]>,
        norm: &Norm,
        spec: QuantSpec,
        row: &mut [f32],
    ) {
        let d = self.d;
        for r in w.range(self.t) {
            if let Some(add) = add {
                let x = self.x.slice_mut(r * d, d);
                x.iter_mut()
                    .zip(&add[r * d..][..d])
                    .for_each(|(x, a)| *x += a);
            }
            norm.apply_row(self.x.slice(r * d, d), row);
            self.q_d.put(spec, row, r, d, 0);
        }
    }

    /// Q, K, and V of `qkv(q_d)` by head, each in the form that the
    /// attention reads.
    unsafe fn qkv_by_head(&self, shares: team::Shares<'_>, qkv: QLayer<'_>, tile: &mut [f32]) {
        let (t, d, hd) = (self.t, self.d, self.d / self.heads);
        let q_in = self.q_d.view(t, d, qkv.spec.group);
        let unit = qkv.w.unit_rows();
        let units = d / unit;
        for (u, cut) in shares.cut(3 * units, t, piece_rows(d)) {
            let col = u * unit;
            let product = |frames: std::ops::Range<usize>, out: *mut f32, stride: usize| {
                let first = frames.start;
                qkv.w.forward_q_units_tiled(
                    q_in,
                    u..u + 1,
                    frames,
                    qkv.bias,
                    out,
                    stride,
                    first,
                    col,
                );
            };
            if col < d {
                let at = (col / hd * t + cut.start) * hd + col % hd;
                product(cut, self.q.as_mut_ptr().add(at), hd);
                continue;
            }
            // `STRIP` and `piece_rows` are whole strips of keys.
            for first in cut.clone().step_by(STRIP) {
                let frames = first..(first + STRIP).min(cut.end);
                let tile = &mut tile[..frames.len() * unit];
                product(frames, tile.as_mut_ptr(), unit);
                match col.checked_sub(2 * d) {
                    None => self.kv.put_keys(tile, unit, first, col - d),
                    Some(col) => self.kv.put_values(tile, unit, first, col),
                }
            }
        }
    }

    /// `q_d` gets the attention of each head, quantized for `out`.
    unsafe fn attention_quant(&self, shares: team::Shares<'_>, out: QuantSpec) {
        let (t, d, hd) = (self.t, self.d, self.d / self.heads);
        let chunks = t.div_ceil(QUERY_ROWS);
        for task in shares.tasks(self.heads * chunks) {
            let (h, first) = (task / chunks, task % chunks * QUERY_ROWS);
            let rows = first..(first + QUERY_ROWS).min(t);
            let q = self.q.slice(h * t * hd, t * hd);
            self.kv.attend(q, h, rows, |row, values| {
                self.q_d.put(out, values, row, d, h * hd);
            });
        }
    }

    /// `x += layer(q)`, a unit of output columns at a time.
    unsafe fn add_product(
        &self,
        shares: team::Shares<'_>,
        layer: QLayer<'_>,
        q: QuantRef<'_>,
        k: usize,
    ) {
        for (unit, frames) in shares.cut(layer.w.units(), self.t, piece_rows(k)) {
            layer.w.forward_q_units_residual(
                q,
                unit..unit + 1,
                frames,
                layer.bias,
                1.0,
                self.x.as_mut_ptr(),
                self.d,
            );
        }
    }

    /// `q_ff` gets `gelu(fc1(q_d))`, quantized for `fc2`: one scale group of
    /// `fc2` at a time, so the floats never leave the cache of a core.
    unsafe fn gelu_quant(
        &self,
        shares: team::Shares<'_>,
        fc1: QLayer<'_>,
        fc2: QuantSpec,
        tile: &mut [f32],
    ) {
        let q_in = self.q_d.view(self.t, self.d, fc1.spec.group);
        let (group, unit) = (fc2.group, fc1.w.unit_rows());
        let (groups, units) = (self.ffn / group, group / unit);
        for (g, cut) in shares.cut(groups, self.t, piece_rows(self.d)) {
            for f0 in cut.clone().step_by(STRIP) {
                let frames = f0..(f0 + STRIP).min(cut.end);
                let tile = &mut tile[..frames.len() * group];
                fc1.w.forward_q_units_tiled(
                    q_in,
                    g * units..(g + 1) * units,
                    frames.clone(),
                    fc1.bias,
                    tile.as_mut_ptr(),
                    group,
                    f0,
                    g * group,
                );
                activation::gelu(tile);
                for (frame, row) in frames.zip(tile.chunks_exact(group)) {
                    self.q_ff.put_group(fc2, row, frame, groups, g);
                }
            }
        }
    }
}

impl Encoder {
    /// The int8 layers that can run efficiently in encoder tiles.
    fn persistent_blocks(&self) -> Option<Vec<QBlock<'_>>> {
        // On i8mm, run_units_into pairs every input frame again for each tile.
        // The ordinary product pairs them once before distributing the work.
        #[cfg(target_arch = "aarch64")]
        {
            use crate::cpu::kernels::Isa;
            if Isa::detect() == Isa::NeonMmla {
                return None;
            }
        }
        let (d, hd) = (self.d, self.d / self.heads.max(1));
        if !team::persistent_enabled() || self.layers.is_empty() || hd * self.heads != d {
            return None;
        }
        fn block(layer: &EncoderLayer, hd: usize) -> Option<QBlock<'_>> {
            let q = QBlock {
                qkv: QLayer::of(&layer.qkv)?,
                out: QLayer::of(&layer.out)?,
                fc1: QLayer::of(&layer.fc1)?,
                fc2: QLayer::of(&layer.fc2)?,
            };
            let ffn = layer.fc1.out_features;
            let fits = hd.is_multiple_of(q.qkv.w.unit_rows())
                && hd.is_multiple_of(q.out.spec.group)
                && ffn.is_multiple_of(q.fc2.spec.group)
                && q.fc2.spec.group.is_multiple_of(q.fc1.w.unit_rows());
            fits.then_some(q)
        }
        self.layers.iter().map(|layer| block(layer, hd)).collect()
    }

    /// The layers in one `team::persistent_run`, with the values of the path
    /// of one product at a time. That path wrote the floats between two
    /// products to memory: 24 MB for the feed-forward of a layer of medium.
    fn encode_persistent(
        &self,
        blocks: &[QBlock<'_>],
        x: &mut Buf,
        places: &[f32],
        counts: Option<Counts>,
    ) {
        let (t, d, heads) = (x.len() / self.d, self.d, self.heads);
        let ffn = self.layers[0].fc1.out_features;
        assert_eq!((x.len(), places.len()), (t * d, t * d));
        let (mut d_group, mut ff_group) = (d, ffn);
        for q in blocks {
            for layer in [q.qkv, q.out, q.fc1] {
                d_group = d_group.min(layer.spec.group);
            }
            ff_group = ff_group.min(q.fc2.spec.group);
        }
        let mut q = Buf::scratch(t * d);
        let mut kv = HeadMajor::blank(t, (d / heads, heads), false).counted(counts);
        let mut q_d = Quantized::workspace(t, d, d / d_group);
        let mut q_ff = Quantized::workspace(t, ffn, ffn / ff_group);
        let homes = team::Homes::new();
        let run = Run {
            t,
            d,
            heads,
            ffn,
            x: team::SendPtr::new(x),
            q: team::SendPtr::new(&mut q),
            kv: kv.tiles(),
            q_d: q_d.slab(),
            q_ff: q_ff.slab(),
        };
        team::persistent_run(|w| {
            TILES.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let need = d + STRIP * MAX_GROUP;
                if scratch.len() < need {
                    scratch.resize(need, 0.0);
                }
                let (row, tile) = scratch.split_at_mut(d);
                macro_rules! phase {
                    ($stage:ident, $work:expr) => {{
                        let _span =
                            (w.rank() == 0).then(|| crate::prof::span(crate::prof::Stage::$stage));
                        $work;
                        if !w.barrier() {
                            return;
                        }
                    }};
                }
                let phase = std::cell::Cell::new(0);
                let work = || homes.phase(w, &phase);
                // SAFETY: every participant runs these phases in this order with a
                // barrier after each (see `Run`), and the buffers outlive the run.
                unsafe {
                    let mut add = Some(places);
                    for (layer, q) in self.layers.iter().zip(blocks) {
                        phase!(
                            PhaseNorm,
                            run.norm_quant(w, add.take(), &layer.norm_attn, q.qkv.spec, row)
                        );
                        phase!(PhaseProject, run.qkv_by_head(work(), q.qkv, tile));
                        phase!(PhaseAttend, run.attention_quant(work(), q.out.spec));
                        phase!(
                            PhaseOutput,
                            run.add_product(work(), q.out, run.q_d.view(t, d, q.out.spec.group), d)
                        );
                        phase!(
                            PhaseNorm,
                            run.norm_quant(w, None, &layer.norm_ffn, q.fc1.spec, row)
                        );
                        phase!(PhaseFeed, run.gelu_quant(work(), q.fc1, q.fc2.spec, tile));
                        phase!(
                            PhaseOutput,
                            run.add_product(
                                work(),
                                q.fc2,
                                run.q_ff.view(t, ffn, q.fc2.spec.group),
                                ffn
                            )
                        );
                    }
                    for r in w.range(t) {
                        let x = run.x.slice_mut(r * d, d);
                        self.norm.apply_row(x, row);
                        x.copy_from_slice(row);
                    }
                }
            });
        });
    }
}

/// Keeps products on the CPU until dropped.
#[cfg(feature = "gpu")]
struct HostProducts;

#[cfg(feature = "gpu")]
impl HostProducts {
    fn new() -> Self {
        crate::gpu::use_host_products(true);
        Self
    }
}

#[cfg(feature = "gpu")]
impl Drop for HostProducts {
    fn drop(&mut self) {
        crate::gpu::use_host_products(false);
    }
}

#[cfg(feature = "gpu")]
fn gpu_mat(linear: &Dense) -> Result<crate::gpu::encoder::Mat, String> {
    linear
        .gpu_mat()
        .ok_or_else(|| "audio encoder layer has no GPU weights".to_string())
}

#[cfg(feature = "gpu")]
fn gpu_encoder(
    shape: &EncoderShape,
    conv1: &Dense,
    conv2: &Dense,
    embed_positions: &[f32],
    layers: &[EncoderLayer],
    norm: &Norm,
) -> Result<crate::gpu::audio_encoder::AudioEncoder, String> {
    let mut uploads = Vec::with_capacity(layers.len());
    for layer in layers {
        uploads.push(crate::gpu::audio_encoder::LayerUpload {
            norm_attn: (
                layer.norm_attn.weight(),
                layer.norm_attn.bias(),
                layer.norm_attn.eps(),
            ),
            norm_ffn: (
                layer.norm_ffn.weight(),
                layer.norm_ffn.bias(),
                layer.norm_ffn.eps(),
            ),
            qkv: gpu_mat(&layer.qkv)?,
            out: gpu_mat(&layer.out)?,
            fc1: gpu_mat(&layer.fc1)?,
            fc2: gpu_mat(&layer.fc2)?,
        });
    }
    let dim = |value: usize, name: &str| {
        u32::try_from(value).map_err(|_| format!("audio encoder {name} does not fit in u32"))
    };
    crate::gpu::audio_encoder::AudioEncoder::build(
        crate::gpu::audio_encoder::Cfg {
            mels: dim(shape.mels, "mels")?,
            d: dim(shape.d, "d")?,
            heads: dim(shape.heads, "heads")?,
            ffn: dim(shape.ffn, "ffn")?,
            positions: dim(shape.positions, "positions")?,
            keep: dim(shape.keep, "kept silence")?,
        },
        gpu_mat(conv1)?,
        gpu_mat(conv2)?,
        embed_positions,
        uploads,
        (norm.weight(), norm.bias(), norm.eps()),
    )
}

#[cfg(all(test, target_arch = "aarch64"))]
#[test]
fn q8_encoder_skips_tiles_only_for_i8mm() {
    use crate::cpu::{gemm::Blocks, kernels::Isa, store};

    let encoder = store::in_turn(|| {
        let dense = |n| {
            let blocks = Blocks::quantize(&vec![0.0; n * 64]);
            Dense::q8_0_named(None, blocks, None, n, 64).unwrap()
        };
        let norm = || Norm::new(vec![1.0; 64], vec![0.0; 64], 1e-5);
        Encoder {
            d: 64,
            heads: 1,
            mels: 64,
            positions: 1,
            keep: 1,
            conv1: dense(64),
            conv2: dense(64),
            embed_positions: vec![0.0; 64],
            layers: vec![EncoderLayer {
                norm_attn: norm(),
                qkv: dense(192),
                out: dense(64),
                norm_ffn: norm(),
                fc1: dense(64),
                fc2: dense(64),
            }],
            norm: norm(),
            #[cfg(feature = "gpu")]
            gpu_encoder: None,
        }
    });
    assert!(QLayer::of(&encoder.layers[0].qkv).is_some());
    assert_eq!(
        encoder.persistent_blocks().is_some(),
        team::persistent_enabled() && Isa::detect() != Isa::NeonMmla
    );
}
