/* Small numeric kernels for the solver, called through ctypes (_native.py).
 *
 * The package works without them: every caller has a plain Python path that
 * gives the same forecast. Compile with -ffp-contract=off, so that sums
 * round the same way on every machine and as numpy rounds them.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

#ifndef SOURCE_SHA256
#define SOURCE_SHA256 ""
#endif
EXPORT const char *source_sha256 = SOURCE_SHA256;

/* ---- strips (strips.py) ------------------------------------------------ */

static int clip_slab(double v, int n)
{
    int a = (int)floor(v) + 1;
    return a < 0 ? 0 : a > n - 1 ? n - 1 : a;
}

/* strips._slab_stats: highest, lowest, count and sum of mid per slab, one row
 * of n slabs for each depth 0..k. depth may be NULL (all points at depth 0). */
EXPORT void slab_stats(const double *f, const double *hi, const double *lo, const double *mid,
                       const int64_t *depth, int64_t points, double first, double width, double margin,
                       int n, int k, double *H, double *L, double *count, double *total)
{
    int64_t cells = (int64_t)(k + 1) * n;
    for (int64_t i = 0; i < cells; i++) {
        H[i] = -INFINITY;
        L[i] = INFINITY;
        count[i] = total[i] = 0.0;
    }
    for (int64_t i = 0; i < points; i++) {
        int64_t row = depth ? depth[i] * n : 0;
        int s = clip_slab((f[i] - first) / width, n);
        int a = clip_slab((f[i] - margin - first) / width, n);
        int b = clip_slab((f[i] + margin - first) / width, n);
        for (int j = a; j <= b; j++) {
            if (hi[i] > H[row + j]) H[row + j] = hi[i];
            if (lo[i] < L[row + j]) L[row + j] = lo[i];
        }
        count[row + s] += 1.0;
        total[row + s] += mid[i];
    }
}

/* strips._strip_table. bonus is NULL when no slabs are blocked. Returns 0
 * when it runs out of memory. */
EXPORT int strip_table(int S, int nV, const double *H, const double *L, const double *count, const double *total,
                       const double *nb_lo, const double *nb_hi, double tol, const int32_t *steps, int n_steps,
                       double v0, double n_all, double value_cost, int block_a, int block_b, const double *bonus,
                       double *dp, int64_t *arg)
{
    int64_t size = (int64_t)(S + 1) * nV;
    double *W = malloc(sizeof(double) * size), *cn = malloc(sizeof(double) * 2 * (S + 1));
    if (!W || !cn) {
        free(W);
        free(cn);
        return 0;
    }
    double *cm = cn + S + 1;
    cn[0] = cm[0] = 0.0;
    for (int i = 0; i < S; i++) {
        cn[i + 1] = cn[i] + count[i];
        cm[i + 1] = cm[i] + total[i];
    }
    for (int64_t i = 0; i < size; i++) {
        W[i] = dp[i] = INFINITY;
        arg[i] = -1;
    }
    for (int v = 0; v < nV; v++) W[v] = 0.0;
    for (int j = 1; j <= S; j++) {
        if (bonus && block_a < j && j <= block_b) continue;
        double *D = dp + (int64_t)j * nV;
        int64_t *A = arg + (int64_t)j * nV;
        double h = -INFINITY, l = INFINITY, a = -INFINITY, b = INFINITY;
        int first = -1;
        /* The last strip is slabs i..j-1: what it allows only shrinks as i falls. */
        for (int i = j - 1; i >= 0; i--) {
            if (H[i] > h) h = H[i];
            if (L[i] < l) l = L[i];
            if (nb_lo[i] > a) a = nb_lo[i];
            if (nb_hi[i] < b) b = nb_hi[i];
            double lv = ceil(h - tol - 1e-9), hv = floor(l + tol + 1e-9);
            if (a > lv) lv = a;
            if (b < hv) hv = b;
            if (!(lv <= hv)) break;
            first = i;
            double n = cn[j] - cn[i];
            double mean = n > 0 ? (cm[j] - cm[i]) / (n > 1.0 ? n : 1.0) : 0.0;
            double q = value_cost * (n / n_all);
            const double *w = W + (int64_t)i * nV;
            int x0 = lv <= v0 ? 0 : (int)(lv - v0), x1 = hv >= v0 + nV - 1 ? nV - 1 : (int)(hv - v0);
            for (int v = x0; v <= x1; v++) {
                double c = w[v] + 1.0 + q * fabs(v0 + v - mean);
                if (bonus && j > block_b && i <= block_a) c += bonus[v];
                /* <= : of equal costs the lowest i, as argmin gives. */
                if (c <= D[v] && c < INFINITY) {
                    D[v] = c;
                    A[v] = i;
                }
            }
        }
        if (first < 0) continue;
        for (int v = 0; v < nV; v++)
            if (A[v] < 0) A[v] = first;
        if (j < S) {
            double *w = W + (int64_t)j * nV;
            for (int s = 0; s < n_steps; s++)
                for (int v = 0; v < nV; v++) {
                    int u = v + steps[s];
                    if (u >= 0 && u < nV && D[u] < w[v]) w[v] = D[u];
                }
        }
    }
    free(W);
    free(cn);
    return 1;
}

/* ---- point test of a split drawing (pointtest.py) ----------------------- */

#define BLOCK 16
#define MAX_LINES 32
#define MAX_VALUES 32
#define NEAR 1e-8 /* degrees: a point this close to a line may take either side */

typedef struct {
    int32_t ny, nx, k, nt;
    double x0, dx, y0, dy;
    const int32_t *zone, *zone_at; /* runs of the zone, [from, to), and where each row's start */
    const uint8_t *cut;            /* [ny][nx]: the zone's edge passes between this point and the one a row down */
    const float *hi, *hi_b, *lo, *lo_b;     /* highest and lowest QNH, and the extremes of each block */
    const float *shi, *shi_b, *slo, *slo_b; /* the same over the hourly samples (NULL: no bound wanted) */
    const int32_t *n, *n_in; /* [ny][nx + 1]: low points, and those inside the area, west of each column */
    const double *q_sum;     /* [ny][nx + 1]: sum of the samples */
    const double *const *abs_sum; /* per value, [ny][nx + 1]: sum of |value - sample| */
    const double *values;
} Tables;

typedef struct {
    int row, a, b, face;
    uint32_t side;
} Run;

static int root(int *up, int i)
{
    while (up[i] != i) {
        up[i] = up[up[i]];
        i = up[i];
    }
    return i;
}

static float highest(const float *v, const float *blocks, int a, int b)
{
    float m = -INFINITY;
    int A = (a + BLOCK - 1) / BLOCK, B = b / BLOCK;
    if (A >= B) {
        for (int i = a; i < b; i++) m = v[i] > m ? v[i] : m;
        return m;
    }
    for (int i = a; i < A * BLOCK; i++) m = v[i] > m ? v[i] : m;
    for (int i = A; i < B; i++) m = blocks[i] > m ? blocks[i] : m;
    for (int i = B * BLOCK; i < b; i++) m = v[i] > m ? v[i] : m;
    return m;
}

static float lowest(const float *v, const float *blocks, int a, int b)
{
    float m = INFINITY;
    int A = (a + BLOCK - 1) / BLOCK, B = b / BLOCK;
    if (A >= B) {
        for (int i = a; i < b; i++) m = v[i] < m ? v[i] : m;
        return m;
    }
    for (int i = a; i < A * BLOCK; i++) m = v[i] < m ? v[i] : m;
    for (int i = A; i < B; i++) m = blocks[i] < m ? blocks[i] : m;
    for (int i = B * BLOCK; i < b; i++) m = v[i] < m ? v[i] : m;
    return m;
}

/* Which side of a line a point is on: 1 inside a ring; for an open line of
 * two or three corners carried on past both ends, 1 on its left. */
static int side_of(const double *c, int n, int ring, double x, double y)
{
    if (ring) {
        int in = 0;
        for (int i = 0; i + 1 < n; i++) {
            double ya = c[2 * i + 1], yb = c[2 * i + 3];
            if ((ya > y) != (yb > y) && c[2 * i] + (y - ya) * (c[2 * i + 2] - c[2 * i]) / (yb - ya) < x) in ^= 1;
        }
        return in;
    }
    double ax = c[0], ay = c[1], ex = c[2 * n - 2], ey = c[2 * n - 1];
    if (n <= 4) return (ex - ax) * (y - ay) - (ey - ay) * (x - ax) > 0;
    double mx = c[4], my = c[5];
    int s1 = (mx - ax) * (y - ay) - (my - ay) * (x - ax) > 0, s2 = (ex - mx) * (y - my) - (ey - my) * (x - mx) > 0;
    return (mx - ax) * (ey - my) - (my - ay) * (ex - mx) > 0 ? (s1 && s2) : (s1 || s2);
}

static double cross3(const double *a, const double *b, double x, double y)
{
    return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
}

/* Whether the segment p-q meets a line (touching counts). */
static int meets(const double *c, int n, double px, double py, double qx, double qy)
{
    double p[2] = {px, py}, q[2] = {qx, qy};
    double x0 = fmin(px, qx), x1 = fmax(px, qx), y0 = fmin(py, qy), y1 = fmax(py, qy);
    for (int i = 0; i + 1 < n; i++) {
        const double *a = c + 2 * i, *b = a + 2;
        if (fmin(a[0], b[0]) > x1 || fmax(a[0], b[0]) < x0 || fmin(a[1], b[1]) > y1 || fmax(a[1], b[1]) < y0) continue;
        double u = cross3(a, b, px, py), v = cross3(a, b, qx, qy), s = cross3(p, q, a[0], a[1]), t = cross3(p, q, b[0], b[1]);
        if (!((u > 0 && v > 0) || (u < 0 && v < 0)) && !((s > 0 && t > 0) || (s < 0 && t < 0))) return 1;
    }
    return 0;
}

typedef struct {
    int col, line;
} Crossing;

typedef struct {
    int a, b;
} Span;

/* Column of the first grid point at or east of x, and one past the last at or west of it. */
static int col_from(const Tables *t, double x)
{
    double c = ceil((x - t->x0) / t->dx);
    return c < 0 ? 0 : c > t->nx ? t->nx : (int)c;
}
static int col_to(const Tables *t, double x)
{
    double c = floor((x - t->x0) / t->dx) + 1.0;
    return c < 0 ? 0 : c > t->nx ? t->nx : (int)c;
}

/*
 * Test one drawing of split lines on the low-level points.
 *
 * Rows of points are cut into runs where the lines cross them; runs of
 * neighbouring rows on the same side of every line join into parts. Two
 * points are only joined when the step between them crosses no line, so
 * each part lies in one face of the drawing. A part that no value fits
 * therefore proves that its face has none.
 *
 * Returns 0 when some part fits no value, 1 with a lower bound of the
 * drawing's score in out, 2 when it can't tell (draw it in full), -1 when it
 * runs out of memory.
 * out: bands, sum of |error|, lowest and highest sum of error, worst error.
 * needed[i]: line i certainly separates two values.
 */
EXPORT int point_test(const Tables *t, int lines, const double *xy, const int32_t *at, const int32_t *ring,
                      const double *samples, const int32_t *sample_at, double tol, double *out, int32_t *needed)
{
    int ny = t->ny, nx = t->nx, k = t->k, status = -1;
    if (lines > MAX_LINES || k > MAX_VALUES) return 2;
    int corners = at[lines], cap = 4 * ny + 256, n = 0, n_cuts = 0;
    Run *runs = malloc(sizeof(Run) * cap);
    int *row_at = malloc(sizeof(int) * (ny + 1));
    Crossing *cr = malloc(sizeof(Crossing) * (corners + 1));
    Span *skip = malloc(sizeof(Span) * (2 * corners + 2)), *spans = NULL;
    int *up = NULL;
    double *acc = NULL;
    if (!runs || !row_at || !cr || !skip) goto done;
    int64_t skipped = 0;

    for (int r = 0; r < ny; r++) {
        row_at[r] = n;
        int z0 = t->zone_at[r], z1 = t->zone_at[r + 1];
        if (z0 == z1) continue;
        double y = t->y0 + r * t->dy;
        uint32_t side = 0;
        int m = 0, s = 0;
        for (int i = 0; i < lines; i++) {
            const double *c = xy + 2 * at[i];
            int nc = at[i + 1] - at[i];
            if (side_of(c, nc, ring[i], t->x0, y)) side |= 1u << i;
            for (int e = 0; e + 1 < nc; e++) {
                double xa = c[2 * e], ya = c[2 * e + 1], xb = c[2 * e + 2], yb = c[2 * e + 3], dy = yb - ya;
                if (fmin(ya, yb) > y + NEAR || fmax(ya, yb) < y - NEAR) continue;
                if (fabs(dy) <= 4 * NEAR) { /* runs along the row */
                    skip[s].a = col_from(t, fmin(xa, xb) - NEAR);
                    skip[s].b = col_to(t, fmax(xa, xb) + NEAR);
                    if (skip[s].b > skip[s].a) s++;
                } else {
                    double xc = xa + (y - ya) * ((xb - xa) / dy), half = NEAR * hypot(xb - xa, dy) / fabs(dy) + 1e-12;
                    skip[s].a = col_from(t, xc - half);
                    skip[s].b = col_to(t, xc + half);
                    if (skip[s].b > skip[s].a) s++;
                }
                if ((ya > y) != (yb > y)) {
                    double xc = xa + (y - ya) * ((xb - xa) / dy);
                    double col = ceil((xc - t->x0) / t->dx);
                    if (col >= 1 && col <= nx) {
                        cr[m].col = (int)col;
                        cr[m++].line = i;
                    }
                }
            }
        }
        for (int i = 1; i < m; i++) {
            Crossing v = cr[i];
            int j = i - 1;
            for (; j >= 0 && cr[j].col > v.col; j--) cr[j + 1] = cr[j];
            cr[j + 1] = v;
        }
        int c = 0;
        for (int z = z0; z < z1; z++) {
            int a = t->zone[2 * z], end = t->zone[2 * z + 1];
            while (c < m && cr[c].col <= a) side ^= 1u << cr[c++].line;
            while (a < end) {
                int b = c < m && cr[c].col < end ? cr[c].col : end;
                /* a..b, less the points too close to a line to call. */
                while (a < b) {
                    int stop = b, next = b;
                    for (int i = 0; i < s; i++) {
                        if (skip[i].b <= a || skip[i].a >= stop) continue;
                        stop = skip[i].a > a ? skip[i].a : a;
                        next = skip[i].b < b ? skip[i].b : b;
                    }
                    if (stop > a) {
                        if (n == cap) {
                            Run *more = realloc(runs, sizeof(Run) * (cap *= 2));
                            if (!more) goto done;
                            runs = more;
                        }
                        Run v = {r, a, stop, 0, side};
                        runs[n++] = v;
                    }
                    if (next > stop) {
                        const int32_t *w = t->n + (int64_t)r * (nx + 1);
                        skipped += w[next] - w[stop];
                    }
                    a = next > a ? next : a + 1;
                }
                a = b;
                while (c < m && cr[c].col <= a) side ^= 1u << cr[c++].line;
            }
        }
    }
    row_at[ny] = n;
    if (!n) {
        status = 2;
        goto done;
    }
    up = malloc(sizeof(int) * n);
    int max_spans = 8 * corners + 8;
    spans = malloc(sizeof(Span) * (max_spans + corners + 1));
    if (!up || !spans) goto done;
    Span *piece = spans + max_spans;
    for (int i = 0; i < n; i++) up[i] = i;

    for (int r = 1; r < ny; r++) {
        if (row_at[r] == row_at[r - 1] || row_at[r] == row_at[r + 1]) continue;
        double ya = t->y0 + (r - 1) * t->dy, yb = t->y0 + r * t->dy;
        double lo = fmin(ya, yb), hi = fmax(ya, yb);
        /* Columns where one line passes twice between the two rows. */
        n_cuts = 0;
        for (int i = 0; i < lines; i++) {
            const double *c = xy + 2 * at[i];
            int nc = at[i + 1] - at[i], m = 0;
            for (int e = 0; e + 1 < nc; e++) {
                double x1 = c[2 * e], y1 = c[2 * e + 1], x2 = c[2 * e + 2], y2 = c[2 * e + 3];
                if (fmin(y1, y2) > hi || fmax(y1, y2) < lo) continue;
                double xa = x1, xb = x2, dy = y2 - y1;
                if (dy != 0.0) {
                    double u0 = (lo - y1) / dy, u1 = (hi - y1) / dy;
                    double f0 = fmax(0.0, fmin(u0, u1)), f1 = fmin(1.0, fmax(u0, u1));
                    xa = x1 + f0 * (x2 - x1);
                    xb = x1 + f1 * (x2 - x1);
                }
                piece[m].a = col_from(t, fmin(xa, xb) - NEAR);
                piece[m].b = col_to(t, fmax(xa, xb) + NEAR);
                m++;
            }
            for (int p = 0; p < m; p++)
                for (int q = p + 1; q < m; q++) {
                    int a = piece[p].a > piece[q].a ? piece[p].a : piece[q].a;
                    int b = piece[p].b < piece[q].b ? piece[p].b : piece[q].b;
                    if (b <= a) continue;
                    if (n_cuts == max_spans) {
                        status = 2;
                        goto done;
                    }
                    spans[n_cuts].a = a;
                    spans[n_cuts++].b = b;
                }
        }
        const uint8_t *cut = t->cut ? t->cut + (int64_t)r * nx : NULL;
        int i = row_at[r - 1], j = row_at[r], ie = row_at[r], je = row_at[r + 1];
        while (i < ie && j < je) {
            int a = runs[i].a > runs[j].a ? runs[i].a : runs[j].a, b = runs[i].b < runs[j].b ? runs[i].b : runs[j].b;
            if (a < b && runs[i].side == runs[j].side) {
                int p = root(up, i), q = root(up, j);
                if (p != q) {
                    int open = !n_cuts && !cut;
                    for (int x = a; x < b && !open; x++) {
                        open = !(cut && cut[x]);
                        for (int s = 0; s < n_cuts && open; s++) open = x < spans[s].a || x >= spans[s].b;
                    }
                    if (open) up[p > q ? p : q] = p > q ? q : p;
                }
            }
            if (runs[i].b < runs[j].b) i++;
            else j++;
        }
    }
    int parts = 0;
    for (int i = 0; i < n; i++) runs[i].face = root(up, i) == i ? parts++ : runs[root(up, i)].face;

    /* Per part: highest, lowest, allowed values, then the sums of the bound. */
    acc = malloc(sizeof(double) * (int64_t)parts * (8 + k));
    if (!acc) goto done;
    double *H = acc, *L = acc + parts, *SH = L + parts, *SL = SH + parts, *N = SL + parts, *IN = N + parts, *Q = IN + parts,
           *ABS = Q + 2 * (int64_t)parts;
    uint32_t *ok = (uint32_t *)(Q + parts);
    for (int f = 0; f < parts; f++) {
        H[f] = SH[f] = -INFINITY;
        L[f] = SL[f] = INFINITY;
        N[f] = IN[f] = Q[f] = 0.0;
    }
    for (int i = 0; i < n; i++) {
        const Run *u = runs + i;
        int64_t row = (int64_t)u->row * nx, blocks = (int64_t)u->row * ((nx + BLOCK - 1) / BLOCK);
        double h = highest(t->hi + row, t->hi_b + blocks, u->a, u->b), l = lowest(t->lo + row, t->lo_b + blocks, u->a, u->b);
        if (h > H[u->face]) H[u->face] = h;
        if (l < L[u->face]) L[u->face] = l;
    }
    /* The tables are in single precision: allow for its rounding. */
    double limit = tol + 3e-4;
    for (int f = 0; f < parts; f++) {
        ok[f] = 0;
        for (int j = 0; j < k; j++)
            if (H[f] - t->values[j] <= limit && t->values[j] - L[f] <= limit) ok[f] |= 1u << j;
        if (!ok[f]) {
            status = 0;
            goto done;
        }
    }
    if (!t->shi) {
        status = 2;
        goto done;
    }
    for (int64_t i = 0; i < (int64_t)parts * k; i++) ABS[i] = 0.0;
    for (int i = 0; i < n; i++) {
        const Run *u = runs + i;
        int f = u->face;
        int64_t row = (int64_t)u->row * nx, sums = (int64_t)u->row * (nx + 1), blocks = (int64_t)u->row * ((nx + BLOCK - 1) / BLOCK);
        int here = t->n[sums + u->b] - t->n[sums + u->a];
        if (!here) continue;
        N[f] += here;
        IN[f] += t->n_in[sums + u->b] - t->n_in[sums + u->a];
        Q[f] += t->q_sum[sums + u->b] - t->q_sum[sums + u->a];
        double h = highest(t->shi + row, t->shi_b + blocks, u->a, u->b), l = lowest(t->slo + row, t->slo_b + blocks, u->a, u->b);
        if (h > SH[f]) SH[f] = h;
        if (l < SL[f]) SL[f] = l;
        for (int j = 0; j < k; j++)
            if (ok[f] >> j & 1) ABS[(int64_t)f * k + j] += t->abs_sum[j][sums + u->b] - t->abs_sum[j][sums + u->a];
    }
    uint32_t used = 0;
    for (int f = 0; f < parts; f++)
        if (IN[f] > 0 && !(ok[f] & (ok[f] - 1))) used |= ok[f];
    double abs_sum = 0.0, low = 0.0, high = 0.0, worst = 0.0;
    for (int f = 0; f < parts; f++) {
        if (N[f] == 0) continue;
        /* Points beyond the area's edge only: their band may be left out of the
         * drawing, and they with it. Counting them as no error is still a bound. */
        int maybe = IN[f] == 0 && (ok[f] & ~used);
        double a = INFINITY, s0 = INFINITY, s1 = -INFINITY, w = INFINITY;
        for (int j = 0; j < k; j++) {
            if (!(ok[f] >> j & 1)) continue;
            double v = t->values[j], e = v * N[f] * t->nt - Q[f], far = fmax(SH[f] - v, v - SL[f]);
            a = fmin(a, ABS[(int64_t)f * k + j]);
            s0 = fmin(s0, e);
            s1 = fmax(s1, e);
            w = fmin(w, far);
        }
        abs_sum += maybe ? 0.0 : a;
        low += maybe ? fmin(s0, 0.0) : s0;
        high += maybe ? fmax(s1, 0.0) : s1;
        worst = fmax(worst, maybe ? 0.0 : w);
    }
    if (skipped) {
        low = -INFINITY;
        high = INFINITY;
    }

    /* A line is written when the parts at one of its side samples can't share a value. */
    for (int i = 0; i < lines; i++) {
        needed[i] = 0;
        for (int s = sample_at[i]; s + 1 < sample_at[i + 1] && !needed[i]; s += 2) {
            uint32_t can[2] = {0, 0};
            for (int e = 0; e < 2; e++) {
                double x = samples[2 * (s + e)], y = samples[2 * (s + e) + 1];
                int r0 = (int)floor((y - t->y0) / t->dy), c0 = (int)floor((x - t->x0) / t->dx);
                if (r0 < 0 || r0 + 1 >= ny || c0 < 0 || c0 + 1 >= nx) break;
                int found[4] = {-1, -1, -1, -1}, whole = 1;
                for (int g = 0; g < 4; g++) {
                    int r = r0 + (g >> 1), c = c0 + (g & 1), in = 0;
                    for (int z = t->zone_at[r]; z < t->zone_at[r + 1]; z++) in |= t->zone[2 * z] <= c && c < t->zone[2 * z + 1];
                    whole &= in;
                    if (t->cut && t->cut[(int64_t)r * nx + c]) whole = 0;
                    for (int q = row_at[r]; q < row_at[r + 1]; q++)
                        if (runs[q].a <= c && c < runs[q].b) found[g] = q;
                }
                for (int g = 0; g < 4 && whole && !can[e]; g++) {
                    if (found[g] < 0) continue;
                    double gx = t->x0 + (c0 + (g & 1)) * t->dx, gy = t->y0 + (r0 + (g >> 1)) * t->dy;
                    int clear = 1;
                    for (int q = 0; q < lines && clear; q++) clear = !meets(xy + 2 * at[q], at[q + 1] - at[q], x, y, gx, gy);
                    if (clear) can[e] = ok[runs[found[g]].face];
                }
                if (!can[e]) break;
            }
            needed[i] = can[0] && can[1] && !(can[0] & can[1]);
        }
    }
    out[0] = __builtin_popcount(used);
    out[1] = abs_sum;
    out[2] = low;
    out[3] = high;
    out[4] = worst;
    status = 1;
done:
    free(runs);
    free(row_at);
    free(cr);
    free(skip);
    free(spans);
    free(up);
    free(acc);
    return status;
}
