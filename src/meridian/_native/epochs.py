"""A clock for the repeated steps of a planar map.

The schedule is known at the start of a solve, not the forces, counts,
normalizers or growth. Keep these on the stream with the rows. Read them
back only when a piece can move or when returning the map. A captured
step has fixed operand addresses; the clock, not a Python branch taken
while tracing, selects each successive set of weights.
"""
from __future__ import annotations

from .. import _arrays as xp
from .graph import Steps


_CONTROL = r"""
// clock = [epoch, order age, coarse age, patch scale, error,
//          count, rho, mu, order weight]. Table columns are path,
// row share, patch share, matching weights, passed weights, widths.
extern "C" __global__ void begin(const double* table, const double* clock,
                                float* slots, int* span, int levels) {
    int j = threadIdx.x;
    if (j == 0) {
        const double* row = table + (long long)clock[0] * (3 + 3 * levels);
        slots[0] = (float)row[1];
        slots[1] = (float)row[2];
        slots[2] = (float)clock[3];
        int first = levels, last = 0;
        for (int i = 0; i < 3 * levels; ++i) {
            float v = row[3 + i];
            slots[3 + i] = i < 2 * levels ? v : v * v;
            if (i < levels && row[3 + i] != 0.) {
                first = min(first, i);
                last = i + 1;
            }
        }
        span[0] = last ? first : 0;
        span[1] = last;
    }
}

// Same double-precision controller as optimize_all_rows. Keep the
// multiply and add roundings separate at the active-force boundary.
extern "C" __global__ void feedback(const double* table, double* clock,
        const double* sums, float* step, int n, int levels, int linked,
        int update_order, int update_scales) {
    if (threadIdx.x) return;
    const double path = table[(long long)clock[0] * (3 + 3 * levels)];
    clock[0] += 1.;
    if (!isfinite(sums[0] + sums[2] + sums[3])) {
        clock[4] = 1.;
        return;
    }
    const double count = fmax(sums[1], 1.e-12);
    const double outward = fmax(-sums[2], 1.e-30);
    const double stretch = sums[4];
    const double aged = update_order ? 1. : clock[1];
    const double slowed = update_scales ? 1. : clock[2];
    const double kept = fmax(sums[3], 0.) / outward;
    const double taken = fmax(-aged * sums[5] / fmax(sums[6], 1.e-300), 0.);
    const double free = 1. / fmax(kept + taken, 1.e-30);
    const double rho = fmin(free, 1.), w_order = fmin(free, 0.5 * (1. + free));
    const double rest = 1. - __dmul_rn(rho, kept) - __dmul_rn(w_order, taken);
    const double mu = linked && stretch > 0. ? fmax(rest, 0.) * outward / stretch : 0.;
    const double lag = (log(count) - path) / fmin(fmax(2. * outward, 1.e-6), 2.);
    const double grown = exp(fmin(fmax(lag, -0.5), 0.5));
    clock[1] = aged / grown;
    clock[2] = slowed / grown;
    clock[3] = (update_order ? 1. : clock[3]) * sqrt(grown);
    clock[5] = count;
    clock[6] = rho;
    clock[7] = mu;
    clock[8] = w_order;
    step[0] = (float)rho;
    step[1] = (float)mu;
    step[2] = (float)(w_order * aged);
    step[3] = (float)slowed;
    step[4] = (float)grown;
    step[5] = (float)(sums[7] / n);
    step[6] = (float)(sums[8] / n);
}

// For B with zero row sums, (B z)_i = sum_j B_ij (z_j-z_i).
// Contract those differences directly instead of forming a second
// distance matrix, negating its row sums and multiplying two wide
// matrices by two columns. The second pass applies the same inverse.
extern "C" __global__ void contract(const double2* z, const double* matrix,
        double2* dest, int n, int relative) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= n) return;
    double x = 0., y = 0.;
    double2 origin = relative ? z[i] : make_double2(0., 0.);
    for (int j=lane; j<n; j+=32) {
        double2 v = z[j];
        double dx = relative ? origin.x - v.x : v.x;
        double dy = relative ? origin.y - v.y : v.y;
        double a = matrix[(long long)i*n+j];
        if (relative) a /= fmax(sqrt(__dmul_rn(dx,dx) + __dmul_rn(dy,dy)), 1.e-12);
        x += dx * a;
        y += dy * a;
    }
    for (int d=16; d>0; d/=2) {
        x += __shfl_down_sync(0xffffffffu, x, d);
        y += __shfl_down_sync(0xffffffffu, y, d);
    }
    if (!lane) dest[i] = make_double2(x,y);
}
"""


def stress(z, matrix, inverse, other):
    n = len(z)
    t = xp.empty_like(z)
    gpu = z.gpu
    gpu.launch(_CONTROL, "contract", (z, matrix, t, n, 1), (n+7)//8)
    gpu.launch(_CONTROL, "contract", (t, inverse, other, n, 0), (n+7)//8)


class Clock:
    def __init__(self, y, links, order, schedule):
        self.dev = y.gpu
        self.levels = d = links.levels
        rows = []
        for path, target, renew, refresh, move, matching in schedule:
            own = order.own(target) if order is not None else 0.0
            scales = links.passed(target)
            rows.append([path, own, 1.0 - own, *matching,
                         *(w for w, _ in scales), *(s for _, s in scales)])
        self.plan = y.new_tensor(rows, dtype=xp.float64)
        self.values = y.new_tensor([0., float(order is not None), float(d > 0), 1.,
                                    0., 0., 0., 0., 0.], dtype=xp.float64)
        self.span = y.new_empty(2, dtype=xp.int32)
        self.step = y.new_zeros(7)
        self.slots = y.new_empty(3 + 3*d)
        self.weights = self.slots[3:3+d]
        self.coarse = self.slots[3+d:3+2*d]
        self.widths = self.slots[3+2*d:]
        self.unit = y.new_ones(d)

    def begin(self):
        self.dev.launch(_CONTROL, "begin", (self.plan, self.values, self.slots, self.span, self.levels), 1, 1)

    def balance(self, sums, n, linked, refresh, renew):
        args = self.plan, self.values, sums, self.step, n, self.levels
        self.dev.launch(_CONTROL, "feedback", (*args, int(linked), int(refresh), int(renew)), 1, 1)

    def read(self, epoch):
        done, _, _, root, failed, count, rho, mu, w_order = self.values.tolist()
        if failed:
            raise FloatingPointError("The map contains non-finite coordinates")
        if done != epoch + 1:
            raise RuntimeError("Incomplete CUDA step sequence")
        return root, count, rho, mu, w_order


class Mesh:
    """Device state between ordinary steps and data-dependent moves.

    The box and the list of active scales depend on the latest map. Run
    that planning first. No plan relies on last iteration's coordinates.
    On a fixed shape both Green functions, both fields, the local pairs
    and charge renewal are part of the step. A fringe needs a variable
    list of row IDs and is executed on the same stream without capture.
    """

    def __init__(self, push):
        self.push = push
        self.z = push.pot.new_tensor([push.Z_charge, push.Z_last], dtype=xp.float64)
        self.owner = None

    def plan(self, y, steps):
        p = self.push
        self.outside = p.geometry(y)
        owner, updates = p.plan()
        if owner != self.owner:
            steps.clear()
            self.owner = owner
        if updates:
            p.mesh.refresh(updates[0])
            if p.outer is not None:
                p.outer.refresh(updates[1])
        return p.G, p.near, p.nc, p.outer is not None

    def __call__(self, y, renew):
        from .direct import rescale, remember
        p = self.push
        rescale(p.charge, self.z)
        total = p.field(y, self.outside, True, True, updates=())
        remember(p, self.z, total, renew)
        return p.grad, total

    def before_trials(self):
        self.push.Z_charge, self.push.Z_last = self.z.tolist()

    def after_trials(self):
        p = self.push
        self.z.copy_(self.z.new_tensor([p.Z_charge, p.Z_last]))


def solve(y, graph, links, push, scales, order, moves, vel, gain, near, near_mass,
          far, far_mass, ordered, slow, schedule, stable, lr):
    """Execute full-map updates with a fixed stream and a changing geometry."""
    from .._allrows import _balance, _run, _MOMENTUM
    from .direct import Direct

    mesh = None if isinstance(push, Direct) else Mesh(push)
    n = len(y)
    clock = Clock(y, links, order, schedule)
    epochs = Steps()

    def advance():
        clock.begin()
        if passed is not None:
            links.device_pull(y, clock.coarse, clock.widths, slow, None, passed, links.levels)
            push.broad(y, slow, clock.coarse, clock.widths, passed)
        rep, total = push(y, count=True, renew=renew) if mesh is None else mesh(y, renew)
        graph.attract(y, near)
        if refresh:
            order(y, ordered, target, slots=clock.slots)
        if far is not None:
            links.device_pull(y, clock.weights, clock.unit, far, far_mass, 0, 0, span=clock.span)
        sums = _balance(y, rep, near, far, ordered, total, push.held)
        clock.balance(sums, n, far is not None, refresh, renew)
        args = y, vel, gain, rep, near, near_mass, far, far_mass, ordered, slow, clock.step
        _run(b"scheduled_step", args, (n, stable, lr, _MOMENTUM), n)

    try:
        for i, (_, target, renew, refresh, move, weights) in enumerate(schedule):
            refresh = refresh and order is not None
            passed = None
            if scales is not None and renew:
                if mesh is None:
                    scales.now = links.passed(target)
                    passed = sum(w == 0.0 for w, _ in scales.now)
                else:
                    scales(y, target, slow)
            shape = None if mesh is None else mesh.plan(y, epochs)
            # The first global-order force fits each target once before
            # applying it. Never record that one-off fit as a steady step.
            initial = refresh and any(not level["fresh"] for level in order.targets.levels)
            if initial or (mesh is not None and push.max_far):
                advance()
            else:
                epochs.run((renew, refresh, passed, shape), advance)
            if move:
                root, count, rho, mu, w_order = clock.read(i)
                if order is not None:
                    order.targets.root = root
                if mesh is not None:
                    mesh.before_trials()
                moves(y, vel, push, scales, count, rho, [mu / rho * w for w in weights], w_order)
                if mesh is not None:
                    mesh.after_trials()
        root = clock.read(len(schedule) - 1)[0]
        if order is not None:
            order.targets.root = root
    finally:
        epochs.clear()
        if hasattr(push, "_coarse"):
            push._coarse = None


class _SpatialRanks:
    """Stream the same rank tables with the spatial graph in tree order.

    Before every rebuild, restore the original ordering for stable
    construction. Keeping the sorted positions in a fixed buffer lets
    the graph keep its address even when every neighbour changes.
    """

    def __init__(self, term, y, lack):
        self.source = term.near
        self.near = xp.empty_like(term.near)
        self.at = xp.empty_like(y)
        self.lack = xp.empty_like(lack)
        self.room = xp.empty_like(lack)
        self.inverse = y.new_empty(len(y), dtype=xp.int32)
        self.order = None

    @classmethod
    def reserve(cls, term, y, lack):
        from .driver import DeviceFull
        # Do not displace mapped tables. Reserve the measured high-water
        # mark, including the last search, before borrowing the spare bytes.
        if not xp.is_tensor(term.near) or not xp.is_tensor(term.around):
            return None
        extra = len(y) * (4 * term.near.shape[1] + 8 + 3 * 4)
        dev = y.gpu
        if extra + dev.peak > dev.capacity()[0] + dev.reserved():
            return None
        try:
            return cls(term, y, lack)
        except DeviceFull:
            return None

    def restore(self, term, y, lack):
        from .._ranks import _run
        if self.order is not None:
            args = self.order, self.at, self.lack, y, lack
            _run(term.code, b"original", args, (len(y),), len(y))
            self.order = None

    def refresh(self, term, y, lack, room):
        from .._map_tree import MapTree
        from .._ranks import _run
        self.restore(term, y, lack)
        tree = MapTree(y)
        self.order = tree.order
        self.at.copy_(tree.places)
        tree.nearest(None, max(term.columns) + 1, term.columns, term.around, in_tree=True)
        _run(term.code, b"invert", (self.order, self.inverse), (len(y),), len(y))
        args = (self.order, self.inverse, self.source, room, lack, self.near, self.room, self.lack)
        _run(term.code, b"local_ranks", args, (len(y), self.near.shape[1]), len(y) * 32)
        term.near = self.near


def finish(term, y, g, typical, room, wanted, lack, rates, search):
    """Continue a full-map ascent from its first update. Every search
    writes the same neighbour table; it never becomes part of a replay.
    """
    from .._ranks import _run

    steps = len(rates)
    schedule = y.new_tensor(rates)
    clock = y.new_ones(1, dtype=xp.int32)
    epochs = Steps()

    at, deficit, local = y, lack, None

    def advance():
        term.forces(at, g, deficit)
        args = at, g, term.radius, deficit, wanted, schedule, clock
        _run(term.code, b"continue_ranks", args, (len(y), typical), len(y))
        _run(term.code, b"next_rank", (clock,), (), 1)

    try:
        for i in range(1, steps):
            if i in search:
                if i == min(search - {0}):
                    local = _SpatialRanks.reserve(term, y, lack)
                    if local is not None:
                        epochs.clear()
                        at, deficit = local.at, local.lack
                if local is not None:
                    local.refresh(term, y, lack, room)
                    wanted.copy_(term.mean_around(local.room))
                else:
                    old = term.around
                    term.search(y)
                    if term.around is not old:
                        epochs.clear()
                    wanted.copy_(term.mean_around(room))
            epochs.run((), advance)
    finally:
        if local is not None:
            local.restore(term, y, lack)
            term.near = local.source
        epochs.clear()
