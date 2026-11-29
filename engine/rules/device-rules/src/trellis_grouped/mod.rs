//! Expert-grouped CUDA Tensor-Core picked trellis prefill rule.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree};

const MOE_GROUPED_CU: &str = include_str!("moe_grouped.cu");

tessera_device::device_module!(
    _moe_grouped_source,
    moe_grouped_source_with = Cuda("moe_grouped.kernel", MOE_GROUPED_CU)
);

fn io_defs(
    mut defs: Vec<(&'static str, usize)>,
    x: bool,
    y: bool,
    o: bool,
) -> Vec<(&'static str, usize)> {
    if x {
        defs.push(("X_BF16", 1));
    }
    if y {
        defs.push(("Y_BF16", 1));
    }
    if o {
        defs.push(("O_BF16", 1));
    }
    defs
}

fn trellis_bits_book(name: &str) -> Option<(u32, u32)> {
    match name {
        "trellis_k2" => Some((2, 0)),
        "trellis_k3" => Some((3, 0)),
        "trellis_k4" => Some((4, 0)),
        "trellis_k2_mul1" => Some((2, 1)),
        "trellis_k3_mul1" => Some((3, 1)),
        "trellis_k4_mul1" => Some((4, 1)),
        "trellis_k2_pmcgx" => Some((2, 2)),
        "trellis_k3_pmcgx" => Some((3, 2)),
        "trellis_k4_pmcgx" => Some((4, 2)),
        _ => None,
    }
}

const BLOCK: usize = 128;
const THREADS: usize = 256;
const GRP_SMEM: usize = 33_024;

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_plan",
    sizes = [self.rows, self.count],
    work = self.rows,
    accepts = plan_accepts,
    emits = plan_emits,
    needs = needs(Backend::Cuda, 0, THREADS),
    order = Order::PerConfig,
    source = moe_grouped_source_with("ptr_grp_plan", Vec::new()),
    launches = plan_launches,
    load = plan_load,
    load_key = tessera_lower::load_key((self.rows, self.count, self.first)),
    unproven,
)]
struct PickedTrellisPlan {
    rows: usize,
    count: usize,
    first: usize,
}

fn plan_accepts(_: &PickedTrellisPlan, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == "u32"
}

fn plan_emits(_: &PickedTrellisPlan, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn plan_launches(k: &PickedTrellisPlan, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.count),
            Arg::count(k.first),
        ],
        shape: Shape::Grid {
            across: 1,
            down: 1,
            threads: THREADS,
        },
    }]
}

fn plan_load(k: &PickedTrellisPlan, _: usize) -> Option<Load> {
    let bytes = (k.rows * 4) as f64;
    Some(Load {
        threads: THREADS,
        group: THREADS,
        trips: k.rows.div_ceil(THREADS).max(1) as f64,
        reads: vec![bytes],
        written: bytes,
        flight: 64.0,
        ..Load::default()
    })
}

fn grp_entry(k: &PickedTrellisGrouped) -> &'static str {
    if k.site.turned && k.book == 2 {
        match k.bits {
            3 => "ptr_grp_k3_pmcgx_t",
            4 => "ptr_grp_k4_pmcgx_t",
            _ => "ptr_grp_gen",
        }
    } else {
        "ptr_grp_gen"
    }
}

fn grp_source(k: &PickedTrellisGrouped) -> Source {
    let s = &k.site;
    moe_grouped_source_with(
        grp_entry(k),
        io_defs(Vec::new(), s.x_bf16, s.y_bf16, s.o_bf16),
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "picked_trellis_grp_t" } else { "picked_trellis_grp" }),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = grp_accepts,
    emits = self.site.emits(form),
    needs = grp_needs(),
    order = Order::PerConfig,
    source = grp_source(self),
    launches = grp_launches,
    load = grp_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.count,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.site.form.name(),
        (self.site.x_bf16, self.site.y_bf16, self.site.o_bf16),
    )),
    unproven,
)]
struct PickedTrellisGrouped {
    site: Coded,
    bits: u32,
    book: u32,
    plan_input: usize,
}

fn grp_needs() -> Needs {
    Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, GRP_SMEM, THREADS)
    }
}

fn grp_accepts(k: &PickedTrellisGrouped, input: usize, form: &dyn Stored) -> bool {
    if input == k.plan_input {
        form.name() == "u32"
    } else {
        k.site.accepts(input, form)
    }
}

fn grp_max_tiles(rows: usize, count: usize) -> usize {
    rows / 64 + count + 1
}

fn grp_launches(k: &PickedTrellisGrouped, step: &Step) -> Vec<Launch> {
    let read = |on: bool, i: usize| step.read(if on { i } else { 0 });
    let s = &k.site;
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        read(s.turned, 3),
        read(s.turned, 4),
        read(s.post != 0, 5),
        step.read(k.plan_input),
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.k),
        Arg::count(s.count),
        Arg::count(s.repeat),
        Arg::count(s.first),
        Arg::value(&k.bits),
        Arg::value(&k.book),
        Arg::count(usize::from(s.turned)),
        Arg::value(&s.post),
    ];
    let shape = Shape::Grid {
        across: s.n / BLOCK,
        down: grp_max_tiles(s.rows, s.count),
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

fn grp_load(k: &PickedTrellisGrouped, _: usize) -> Option<Load> {
    let s = &k.site;
    let active = s.count.min(s.rows);
    let tiles = s.rows.div_ceil(64).max(active);
    let x_elem = if s.x_bf16 { 2 } else { 4 };
    let y_elem = if s.y_bf16 { 2 } else { 4 };
    let w_bytes = s.form.bytes(active * s.n * s.k) as f64;
    let x_bytes = (x_elem * (s.rows / s.repeat) * s.k) as f64;
    let out_bytes = (y_elem * s.rows * s.n) as f64;
    Some(Load {
        threads: (s.n / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK) as f64,
        reads: vec![w_bytes, x_bytes],
        written: out_bytes,
        flight: 64.0,
        ..Load::default()
    })
}

/// Proposes expert-grouped prefill drafts when enough rows share experts.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, BLOCK)?;
    let (bits, book) = trellis_bits_book(site.form.name())?;
    if site.rows < 256 || site.rows < 2 * site.count {
        return None;
    }
    let max_tiles = grp_max_tiles(site.rows, site.count);
    let plan_len = 4 + (site.count + 1) + site.rows + max_tiles * 3;
    let plan = PickedTrellisPlan {
        rows: site.rows,
        count: site.count,
        first: site.first,
    };
    let d0 = Draft::new(plan, vec![Read::Node(reads[2])], plan_len);
    let plan_input = reads.len();
    let mut grp_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
    grp_reads.push(Read::Draft(0));
    let grp = PickedTrellisGrouped {
        site,
        bits,
        book,
        plan_input,
    };
    let d1 = Draft::new(grp, grp_reads, site.rows * site.n);
    Some(vec![d0, d1])
}

cuda_rule!("picked_trellis_grouped", propose);
