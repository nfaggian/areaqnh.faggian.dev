/* The solver's inner loops, called through native.py, which says what each one gives.
 *
 * Each has a numpy version in the solver that gives the same forecast, except
 * the tests that only rule drawings out early, so the order of every sum and
 * comparison matters. Compile with -ffp-contract=off: a fused multiply-add
 * rounds once where numpy rounds twice.
 *
 * Every kernel is a plain C function, followed by a KERNEL() that takes its
 * arguments from Python. Array lengths are checked there. What index arrays
 * hold is checked where it costs little; the tables of cell rows, and
 * component numbers, are taken as made by the solver.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef SOURCE_SHA256
#define SOURCE_SHA256 ""
#endif

static inline double min2(double a, double b) { return a < b ? a : b; }
static inline double max2(double a, double b) { return a > b ? a : b; }
static inline int64_t min_int(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t max_int(int64_t a, int64_t b) { return a > b ? a : b; }

/* ---- arguments and memory ------------------------------------------------ */

#define MAX_ARRAYS 48

typedef struct Memory {
    struct Memory *next;
    void *unused; /* keeps what follows aligned to 16 bytes */
} Memory;

/* The arguments of one call, taken in order, with every array and block of
 * memory it holds until finish(). After a failure the rest are taken as NULL
 * or 0, so a kernel need only ask ready() and worked(). */
typedef struct {
    PyObject *const *next;
    Py_ssize_t left;
    int failed;        /* a Python exception is set */
    int out_of_memory; /* not yet an exception: scratch() may run without the GIL */
    int n_arrays;
    Memory *blocks;
    Py_buffer arrays[MAX_ARRAYS];
} Args;

static void start(Args *a, PyObject *const *args, Py_ssize_t n)
{
    a->next = args;
    a->left = n;
    a->failed = a->out_of_memory = a->n_arrays = 0;
    a->blocks = NULL;
}

static void fail(Args *a, PyObject *type, const char *message)
{
    if (!a->failed) PyErr_SetString(type, message);
    a->failed = 1;
}

static void require(Args *a, int holds, const char *message)
{
    if (!holds) fail(a, PyExc_ValueError, message);
}

/* True when every argument has been taken and fits. */
static int ready(Args *a)
{
    if (a->left) fail(a, PyExc_TypeError, "too many arguments");
    return !a->failed;
}

/* True after a run that found the memory it needed. */
static int worked(const Args *a) { return !a->failed && !a->out_of_memory; }

/* Let go of everything held; `result`, or NULL with an exception set. */
static PyObject *finish(Args *a, PyObject *result)
{
    while (a->n_arrays) PyBuffer_Release(&a->arrays[--a->n_arrays]);
    while (a->blocks) {
        Memory *next = a->blocks->next;
        free(a->blocks);
        a->blocks = next;
    }
    if (worked(a)) return result;
    Py_XDECREF(result);
    return a->failed ? NULL : PyErr_NoMemory();
}

/* Memory that lasts until finish(), or NULL. Needs no GIL. */
static void *scratch(Args *a, int64_t count, size_t size)
{
    Memory *block = malloc(sizeof(Memory) + (size_t)count * size);
    if (!block) {
        a->out_of_memory = 1;
        return NULL;
    }
    block->next = a->blocks;
    a->blocks = block;
    return block + 1;
}

static void *zeroed(Args *a, int64_t count, size_t size)
{
    void *block = scratch(a, count, size);
    return block ? memset(block, 0, (size_t)count * size) : NULL;
}

static PyObject *take(Args *a)
{
    if (!a->left) fail(a, PyExc_TypeError, "too few arguments");
    if (a->failed) return NULL;
    a->left--;
    return *a->next++;
}

static double take_double(Args *a)
{
    PyObject *given = take(a);
    double v = given ? PyFloat_AsDouble(given) : 0.0;
    if (given && v == -1.0 && PyErr_Occurred()) a->failed = 1;
    return a->failed ? 0.0 : v;
}

static int64_t take_int(Args *a)
{
    PyObject *given = take(a);
    int64_t v = given ? PyLong_AsLongLong(given) : 0;
    if (given && v == -1 && PyErr_Occurred()) a->failed = 1;
    return a->failed ? 0 : v;
}

/* Whether an array holds `type`: 'd' double, 'f' float, 'q' int64, 'i' int32, 'B' uint8 or bool, 'b' int8. */
static int holds(const Py_buffer *array, char type)
{
    if (!array->format || strlen(array->format) != 1) return 0;
    char format = array->format[0];
    switch (type) {
    case 'q': return (format == 'q' || format == 'l') && array->itemsize == 8;
    case 'i': return (format == 'i' || format == 'l') && array->itemsize == 4;
    case 'B': return format == 'B' || format == '?';
    default: return format == type;
    }
}

/* The data of a contiguous array of `type` with at least `least` elements; `count` gets how many. */
static void *data_of(Args *a, PyObject *given, char type, int writable, int64_t least, int64_t *count)
{
    if (count) *count = 0;
    if (!a->failed && a->n_arrays == MAX_ARRAYS) fail(a, PyExc_ValueError, "too many arrays");
    if (a->failed) return NULL;
    Py_buffer *array = &a->arrays[a->n_arrays];
    if (PyObject_GetBuffer(given, array, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0)) < 0) {
        a->failed = 1;
        return NULL;
    }
    a->n_arrays++;
    require(a, holds(array, type), "array of the wrong type");
    require(a, a->failed || array->len / array->itemsize >= least, "array too small");
    if (a->failed) return NULL;
    if (count) *count = array->len / array->itemsize;
    return array->buf;
}

static const void *take_in(Args *a, char type, int64_t least) { return data_of(a, take(a), type, 0, least, NULL); }

static void *take_out(Args *a, char type, int64_t least) { return data_of(a, take(a), type, 1, least, NULL); }

static const void *take_all(Args *a, char type, int64_t *count) { return data_of(a, take(a), type, 0, 0, count); }

/* NULL for None. */
static const void *take_optional(Args *a, char type, int64_t least)
{
    PyObject *given = take(a);
    return given == Py_None ? NULL : data_of(a, given, type, 0, least, NULL);
}

/* An array of `axes` axes, whose lengths go in `shape` (0 each after a failure). */
static void *take_shaped(Args *a, char type, int writable, int axes, int64_t *shape)
{
    void *data = data_of(a, take(a), type, writable, 0, NULL);
    require(a, a->failed || a->arrays[a->n_arrays - 1].ndim == axes, "array of the wrong shape");
    for (int i = 0; i < axes; i++) shape[i] = a->failed ? 0 : a->arrays[a->n_arrays - 1].shape[i];
    return data;
}

static int indices_below(const int64_t *index, int64_t n, int64_t limit)
{
    int ok = 1;
    for (int64_t i = 0; i < n; i++) ok &= index[i] >= 0 && index[i] < limit;
    return ok;
}

/* Whether at[0..n] rises from 0 or more to `limit` or less. */
static int offsets_fit(const int64_t *at, int64_t n, int64_t limit)
{
    int ok = at[0] >= 0 && at[n] <= limit;
    for (int64_t i = 0; i < n; i++) ok &= at[i] <= at[i + 1];
    return ok;
}

/* The same, by `step` or more each time. */
static int offsets_fit_32(const int32_t *at, int64_t n, int64_t limit, int32_t step)
{
    int ok = at[0] >= 0 && at[n] <= limit;
    for (int64_t i = 0; i < n; i++) ok &= at[i + 1] - at[i] >= step;
    return ok;
}

static PyObject *bytes_of(const void *data, int64_t count, size_t size)
{
    return PyBytes_FromStringAndSize(data, (Py_ssize_t)(count * (int64_t)size));
}

/* Define kernel `name` as Python calls it, by what to do with its arguments. */
#define KERNEL(name)                                                                                                   \
    static PyObject *call_##name(Args *a);                                                                             \
    static PyObject *py_##name(PyObject *Py_UNUSED(self), PyObject *const *args, Py_ssize_t n)                         \
    {                                                                                                                  \
        Args a;                                                                                                        \
        start(&a, args, n);                                                                                            \
        return finish(&a, call_##name(&a));                                                                            \
    }                                                                                                                  \
    static PyObject *call_##name(Args *a)

/* Run `work` without the GIL, when the arguments fit. */
#define RUN(a, work)                                                                                                   \
    do {                                                                                                               \
        if (ready(a)) {                                                                                                \
            Py_BEGIN_ALLOW_THREADS;                                                                                    \
            work;                                                                                                      \
            Py_END_ALLOW_THREADS;                                                                                      \
        }                                                                                                              \
    } while (0)

/* ---- shared pieces ------------------------------------------------------- */

/* First index of rising `v` with v[i] >= x. */
static inline int64_t first_from(const double *v, int64_t n, double x)
{
    int64_t lo = 0;
    while (lo < n) {
        int64_t mid = lo + ((n - lo) >> 1);
        if (v[mid] < x) lo = mid + 1;
        else n = mid;
    }
    return lo;
}

/* First index of rising `v` with v[i] > x. */
static inline int64_t first_above(const double *v, int64_t n, double x)
{
    int64_t lo = 0;
    while (lo < n) {
        int64_t mid = lo + ((n - lo) >> 1);
        if (v[mid] <= x) lo = mid + 1;
        else n = mid;
    }
    return lo;
}

/* Union-find: the root of `i`, shortening the path to it. */
static inline int32_t find(int32_t *up, int32_t i)
{
    while (up[i] != i) {
        up[i] = up[up[i]];
        i = up[i];
    }
    return i;
}

typedef struct {
    double west, east, south, north;
} Box;

static inline int in_box(const Box *b, double x, double y)
{
    return x >= b->west && x <= b->east && y >= b->south && y <= b->north;
}

typedef struct {
    int64_t n;
    const double *x, *y;
} Points;

static Points take_points(Args *a)
{
    Points p;
    p.x = take_all(a, 'd', &p.n);
    p.y = take_in(a, 'd', p.n);
    return p;
}

typedef struct {
    int64_t n;
    const double *x0, *y0, *x1, *y1;
} Segments;

static Segments take_segments(Args *a)
{
    Segments s;
    s.x0 = take_all(a, 'd', &s.n);
    s.y0 = take_in(a, 'd', s.n);
    s.x1 = take_in(a, 'd', s.n);
    s.y1 = take_in(a, 'd', s.n);
    return s;
}

/* The box round segment `i`, `margin` wider each way. */
static inline Box box_round(const Segments *s, int64_t i, double margin)
{
    return (Box){min2(s->x0[i], s->x1[i]) - margin, max2(s->x0[i], s->x1[i]) + margin,
                 min2(s->y0[i], s->y1[i]) - margin, max2(s->y0[i], s->y1[i]) + margin};
}

/* Whether a point is within sqrt(dist2) of segment `i`, which may have no length. */
static inline int is_near(const Segments *s, int64_t i, double x, double y, double dist2)
{
    double ax = s->x0[i], ay = s->y0[i], dx = s->x1[i] - ax, dy = s->y1[i] - ay;
    double length2 = dx * dx + dy * dy, t = 0.0;
    if (length2 > 0.0) {
        t = ((x - ax) * dx + (y - ay) * dy) / length2;
        t = t < 0.0 ? 0.0 : t > 1.0 ? 1.0 : t;
    }
    double ex = x - (ax + t * dx), ey = y - (ay + t * dy);
    return ex * ex + ey * ey <= dist2;
}

static Box *boxes_round(Args *a, const Segments *s, double margin)
{
    Box *boxes = scratch(a, s->n, sizeof *boxes);
    for (int64_t i = 0; boxes && i < s->n; i++) boxes[i] = box_round(s, i, margin);
    return boxes;
}

static inline int near_any(const Segments *s, const Box *boxes, double x, double y, double dist2)
{
    for (int64_t i = 0; i < s->n; i++)
        if (in_box(&boxes[i], x, y) && is_near(s, i, x, y, dist2)) return 1;
    return 0;
}

/* A grid of even steps, and a place in it: the node to its south-west and the weights of the next ones. */
typedef struct {
    int64_t ny, nx;
    double x0, per_dx, y0, per_dy;
} Axes;

typedef struct {
    int64_t node;
    double wx, wy;
} Place;

static void take_origin(Args *a, Axes *g)
{
    g->x0 = take_double(a);
    g->per_dx = take_double(a);
    g->y0 = take_double(a);
    g->per_dy = take_double(a);
    require(a, g->ny > 1 && g->nx > 1, "grid too small");
}

/* Beyond the grid, the nearest place on its edge. */
static inline Place place_of(const Axes *g, double x, double y)
{
    double fx = (x - g->x0) * g->per_dx, fy = (y - g->y0) * g->per_dy;
    int64_t col = min_int(max_int((int64_t)floor(fx), 0), g->nx - 2);
    int64_t row = min_int(max_int((int64_t)floor(fy), 0), g->ny - 2);
    double wx = fx - (double)col, wy = fy - (double)row;
    wx = wx < 0.0 ? 0.0 : wx > 1.0 ? 1.0 : wx;
    wy = wy < 0.0 ? 0.0 : wy > 1.0 ? 1.0 : wy;
    return (Place){row * g->nx + col, wx, wy};
}

static inline double value_at(const double *grid, const Axes *g, Place p)
{
    const double *south = grid + p.node, *north = south + g->nx;
    double a = south[0] * (1.0 - p.wx) + south[1] * p.wx;
    double b = north[0] * (1.0 - p.wx) + north[1] * p.wx;
    return a * (1.0 - p.wy) + b * p.wy;
}

/* ---- fields on a grid ---------------------------------------------------- */

static void bilinear(const double *grid, const Axes *g, const Points *p, double *out)
{
    for (int64_t i = 0; i < p->n; i++) out[i] = value_at(grid, g, place_of(g, p->x[i], p->y[i]));
}

KERNEL(bilinear)
{
    int64_t shape[2];
    const double *grid = take_shaped(a, 'd', 0, 2, shape);
    Axes g = {.ny = shape[0], .nx = shape[1]};
    take_origin(a, &g);
    Points p = take_points(a);
    double *out = take_out(a, 'd', p.n);
    RUN(a, bilinear(grid, &g, &p, out));
    Py_RETURN_NONE;
}

static void refine(const double *grid, int64_t ny, int64_t nx, int64_t factor, double *out)
{
    int64_t rows = (ny - 1) * factor + 1, cols = (nx - 1) * factor + 1;
    double per_step = 1.0 / (double)factor;
    for (int64_t r = 0; r < rows; r++) {
        int64_t y = min_int(r / factor, ny - 2);
        double wy = (double)(r - y * factor) * per_step;
        const double *south = grid + y * nx, *north = south + nx;
        for (int64_t c = 0; c < cols; c++) {
            int64_t x = min_int(c / factor, nx - 2);
            double wx = (double)(c - x * factor) * per_step;
            double a = south[x] * (1.0 - wx) + south[x + 1] * wx;
            double b = north[x] * (1.0 - wx) + north[x + 1] * wx;
            *out++ = a * (1.0 - wy) + b * wy;
        }
    }
}

KERNEL(refine)
{
    int64_t shape[2];
    const double *grid = take_shaped(a, 'd', 0, 2, shape);
    int64_t ny = shape[0], nx = shape[1], factor = take_int(a);
    require(a, ny > 1 && nx > 1 && factor > 0, "grid too small");
    double *out = take_out(a, 'd', ((ny - 1) * factor + 1) * ((nx - 1) * factor + 1));
    RUN(a, refine(grid, ny, nx, factor, out));
    Py_RETURN_NONE;
}

/* One sweep over the grid, from its south-west corner (step 1) or from the
 * opposite one (step -1). True when any distance fell. */
static inline int sweep_distances(double *d, int64_t ny, int64_t nx, double sx, double sy, int step)
{
    double diagonal = hypot(sx, sy);
    int fell = 0;
    for (int64_t j = 0; j < ny; j++) {
        double *row = d + (step > 0 ? j : ny - 1 - j) * nx;
        const double *before = j ? row - step * nx : NULL;
        for (int64_t i = 0; i < nx; i++) {
            int64_t x = step > 0 ? i : nx - 1 - i;
            double v = row[x];
            if (i > 0) v = min2(row[x - step] + sx, v);
            if (before) {
                v = min2(before[x] + sy, v);
                if (i > 0) v = min2(before[x - step] + diagonal, v);
                if (i + 1 < nx) v = min2(before[x + step] + diagonal, v);
            }
            if (v < row[x]) {
                row[x] = v;
                fell = 1;
            }
        }
    }
    return fell;
}

static void distance_to(const uint8_t *mask, int64_t ny, int64_t nx, double sx, double sy, double *d)
{
    int any = 0;
    for (int64_t i = 0; i < ny * nx; i++) {
        d[i] = mask[i] ? 0.0 : INFINITY;
        any |= mask[i];
    }
    for (int fell = any; fell;) {
        fell = sweep_distances(d, ny, nx, sx, sy, 1);
        fell |= sweep_distances(d, ny, nx, sx, sy, -1);
    }
}

KERNEL(distance_to)
{
    int64_t shape[2];
    const uint8_t *mask = take_shaped(a, 'B', 0, 2, shape);
    double sx = take_double(a), sy = take_double(a);
    double *out = take_out(a, 'd', shape[0] * shape[1]);
    RUN(a, distance_to(mask, shape[0], shape[1], sx, sy, out));
    Py_RETURN_NONE;
}

static int is_lowest(const double *field, int64_t ny, int64_t nx, int64_t y, int64_t x, int64_t reach)
{
    double v = field[y * nx + x];
    for (int64_t r = max_int(y - reach, 0); r <= min_int(y + reach, ny - 1); r++)
        for (int64_t c = max_int(x - reach, 0); c <= min_int(x + reach, nx - 1); c++)
            if (field[r * nx + c] < v) return 0;
    return 1;
}

static void low_centres(const double *field, int64_t ny, int64_t nx, int64_t reach, uint8_t *out)
{
    memset(out, 0, (size_t)(ny * nx));
    for (int64_t y = 1; y < ny - 1; y++)
        for (int64_t x = 1; x < nx - 1; x++) out[y * nx + x] = (uint8_t)is_lowest(field, ny, nx, y, x, reach);
}

KERNEL(low_centres)
{
    int64_t shape[2];
    const double *field = take_shaped(a, 'd', 0, 2, shape);
    int64_t reach = take_int(a);
    uint8_t *out = take_out(a, 'B', shape[0] * shape[1]);
    RUN(a, low_centres(field, shape[0], shape[1], reach, out));
    Py_RETURN_NONE;
}

/* Put two trees together under the smaller root, so that a tree is named by its smallest member. */
static inline void join(int32_t *up, int32_t i, int32_t j)
{
    i = find(up, i);
    j = find(up, j);
    if (i < j) up[j] = i;
    else up[i] = j;
}

static void components(Args *a, const int64_t *labels, int64_t ny, int64_t nx, int64_t *out)
{
    int32_t *up = scratch(a, ny * nx, sizeof *up);
    if (!up) return;
    for (int64_t y = 0; y < ny; y++)
        for (int64_t x = 0; x < nx; x++) {
            int32_t i = (int32_t)(y * nx + x);
            up[i] = labels[i] < 0 ? -1 : i;
            if (up[i] < 0) continue;
            if (x > 0 && labels[i - 1] == labels[i]) join(up, i - 1, i);
            if (y > 0 && labels[i - nx] == labels[i]) join(up, (int32_t)(i - nx), i);
        }
    for (int32_t i = 0; i < ny * nx; i++) out[i] = up[i] < 0 ? -1 : find(up, i);
}

KERNEL(components)
{
    int64_t shape[2];
    const int64_t *labels = take_shaped(a, 'q', 0, 2, shape);
    int64_t *out = take_out(a, 'q', shape[0] * shape[1]);
    require(a, shape[0] * shape[1] < INT32_MAX, "grid too large");
    RUN(a, components(a, labels, shape[0], shape[1], out));
    Py_RETURN_NONE;
}

/* Regions of a grid, each point labelled with the index of its value, or -1. */
typedef struct {
    int64_t ny, nx, n_values;
    int64_t *labels;
    const int64_t *component;
    const uint8_t *low;
    const double *hi, *lo, *values;
    double *field, tol;
    int64_t max_diff;
    int edges; /* fold pieces that reach the area's edge too */
} Regions;

typedef struct {
    int32_t size, root;
} Stray;

/* What lies round one stray piece. */
typedef struct {
    double highest, lowest; /* of the low-level points in the piece */
    int32_t *touching;      /* labels next to the piece, */
    int n_touching;
    int32_t *count;       /* and how many points of each label touch it */
    int32_t *seen, stamp; /* points already counted for this piece hold its stamp */
} Border;

static int by_size(const void *a, const void *b)
{
    const Stray *s = a, *t = b;
    if (s->size != t->size) return s->size < t->size ? -1 : 1;
    return s->root < t->root ? -1 : s->root > t->root;
}

/* Every piece but the largest of each label (the first of equals), smallest first; the count, or -1. */
static int64_t find_strays(Args *a, const Regions *g, Stray *strays)
{
    int64_t n = g->ny * g->nx, count = 0;
    int32_t *size = zeroed(a, n, sizeof *size), *largest = scratch(a, g->n_values, sizeof *largest);
    if (!size || !largest) return -1;
    for (int64_t v = 0; v < g->n_values; v++) largest[v] = -1;
    for (int64_t i = 0; i < n; i++)
        if (g->component[i] >= 0) size[g->component[i]]++;
    for (int32_t i = 0; i < n; i++) {
        int64_t label = g->labels[i];
        if (g->component[i] == i && label < g->n_values && (largest[label] < 0 || size[i] > size[largest[label]]))
            largest[label] = i;
    }
    for (int32_t i = 0; i < n; i++)
        if (g->component[i] == i && g->labels[i] < g->n_values && largest[g->labels[i]] != i)
            strays[count++] = (Stray){size[i], i};
    qsort(strays, (size_t)count, sizeof *strays, by_size);
    return count;
}

/* Fill `b` for the piece whose points are chained from `first` by `next`. 0 when it may not be folded. */
static int look_round(const Regions *g, int32_t first, const int32_t *next, Border *b)
{
    int64_t ny = g->ny, nx = g->nx;
    int64_t piece = g->component[first];
    b->highest = -INFINITY;
    b->lowest = INFINITY;
    for (int32_t i = first; i >= 0; i = next[i]) {
        int64_t y = i / nx, x = i % nx;
        const int inside[4] = {y > 0, y + 1 < ny, x > 0, x + 1 < nx};
        const int64_t beside[4] = {i - nx, i + nx, i - 1, i + 1};
        if (g->low[i]) {
            b->highest = max2(g->hi[i], b->highest);
            b->lowest = min2(g->lo[i], b->lowest);
        }
        for (int k = 0; k < 4; k++) {
            int64_t label = inside[k] ? g->labels[beside[k]] : -1;
            if (label < 0 && !g->edges) return 0;
            if (label < 0 || label >= g->n_values || g->component[beside[k]] == piece) continue;
            if (b->seen[beside[k]] == b->stamp) continue;
            b->seen[beside[k]] = b->stamp;
            if (!b->count[label]++) b->touching[b->n_touching++] = (int32_t)label;
        }
    }
    return 1;
}

/* The label the piece takes: the one it touches most (then the lowest) that its points and neighbours allow, or -1. */
static int32_t new_label(const Regions *g, Border *b)
{
    for (int i = 1; i < b->n_touching; i++)
        for (int j = i; j > 0; j--) {
            int32_t p = b->touching[j - 1], q = b->touching[j];
            if (b->count[p] > b->count[q] || (b->count[p] == b->count[q] && p < q)) break;
            b->touching[j - 1] = q;
            b->touching[j] = p;
        }
    double limit = g->tol + 1e-9;
    for (int i = 0; i < b->n_touching; i++) {
        double v = g->values[b->touching[i]];
        int fits = !(b->highest - v > limit || v - b->lowest > limit);
        for (int j = 0; j < b->n_touching && fits; j++)
            fits = !(fabs(g->values[b->touching[j]] - v) > (double)g->max_diff);
        if (fits) return b->touching[i];
    }
    return -1;
}

/* A piece folded earlier in the round has its new label when the next ones are looked at. */
static int fold_strays(Args *a, const Regions *g)
{
    int64_t n = g->ny * g->nx;
    Stray *strays = scratch(a, n, sizeof *strays);
    int32_t *first = scratch(a, n, sizeof *first), *next = scratch(a, n, sizeof *next);
    Border b = {.touching = scratch(a, g->n_values, sizeof(int32_t)),
                .count = zeroed(a, g->n_values, sizeof(int32_t)),
                .seen = zeroed(a, n, sizeof(int32_t))};
    int64_t n_strays = a->out_of_memory ? -1 : find_strays(a, g, strays);
    if (n_strays <= 0) return 0;
    for (int64_t i = 0; i < n; i++) first[i] = -1;
    for (int32_t i = (int32_t)n - 1; i >= 0; i--) {
        if (g->component[i] < 0) continue;
        next[i] = first[g->component[i]];
        first[g->component[i]] = i;
    }
    int moved = 0;
    for (int64_t k = 0; k < n_strays; k++) {
        int32_t from = first[strays[k].root];
        b.stamp = (int32_t)k + 1;
        b.n_touching = 0;
        int32_t label = look_round(g, from, next, &b) ? new_label(g, &b) : -1;
        for (int i = 0; i < b.n_touching; i++) b.count[b.touching[i]] = 0;
        if (label < 0) continue;
        for (int32_t i = from; i >= 0; i = next[i]) {
            g->labels[i] = label;
            g->field[i] = g->values[label];
        }
        moved = 1;
    }
    return moved;
}

KERNEL(fold_strays)
{
    int64_t shape[2];
    Regions g;
    g.labels = take_shaped(a, 'q', 1, 2, shape);
    g.ny = shape[0];
    g.nx = shape[1];
    int64_t n = g.ny * g.nx;
    g.component = take_in(a, 'q', n);
    g.low = take_in(a, 'B', n);
    g.hi = take_in(a, 'd', n);
    g.lo = take_in(a, 'd', n);
    g.values = take_all(a, 'd', &g.n_values);
    g.field = take_out(a, 'd', n);
    g.tol = take_double(a);
    g.max_diff = take_int(a);
    g.edges = take_int(a) != 0;
    require(a, n < INT32_MAX, "grid too large");
    int moved = 0;
    RUN(a, moved = fold_strays(a, &g));
    return PyBool_FromLong(moved);
}

/* ---- polygons, lines and points ------------------------------------------ */

/* Cells in rows from south to north, each row from west to east. Row r's cells
 * west of column c are the start[r] + cum[r][c] first ones. With no `cum`
 * there is a cell at every row and column. */
typedef struct {
    int64_t n_rows, n_cols;
    const double *y, *x;
    const int64_t *cum, *start;
} Rows;

static inline int64_t cells_before(const Rows *rows, int64_t r, int64_t c)
{
    return rows->cum ? rows->start[r] + rows->cum[r * (rows->n_cols + 1) + c] : r * rows->n_cols + c;
}

static Rows take_rows(Args *a)
{
    Rows rows;
    rows.y = take_all(a, 'd', &rows.n_rows);
    rows.x = take_all(a, 'd', &rows.n_cols);
    rows.cum = take_in(a, 'q', rows.n_rows * (rows.n_cols + 1));
    rows.start = take_in(a, 'q', rows.n_rows + 1);
    return rows;
}

enum { FLIP = 1, DOUBT = 2 };

/* A byte for each cell from number `first` on. */
typedef struct {
    int64_t first, n;
    uint8_t *of;
} Marks;

static inline void mark_doubt(const Rows *rows, const Marks *marks, int64_t r, int64_t c0, int64_t c1)
{
    if (c1 <= c0) return;
    int64_t from = max_int(cells_before(rows, r, c0) - marks->first, 0);
    int64_t to = min_int(cells_before(rows, r, c1) - marks->first, marks->n);
    for (int64_t i = from; i < to; i++) marks->of[i] |= DOUBT;
}

/* Mark the cells from `west` to `east` in doubt, if there is a row at `y`. */
static void mark_along(const Rows *rows, const Marks *marks, double y, double west, double east)
{
    int64_t r = first_from(rows->y, rows->n_rows, y);
    if (r < rows->n_rows && rows->y[r] == y)
        mark_doubt(rows, marks, r, first_from(rows->x, rows->n_cols, west), first_above(rows->x, rows->n_cols, east));
}

/* Mark the cells where the count of a polygon's edges west of them changes
 * (FLIP), and those within `near` of an edge or corner along their row, too
 * close to say (DOUBT). An edge counts for a row when one end is above it and
 * the other is not, so each row is crossed an even number of times. */
static void mark_edges(const Segments *edges, const Points *corners, const Rows *rows, double near, const Marks *marks)
{
    for (int64_t e = 0; e < edges->n; e++) {
        double ax = edges->x0[e], ay = edges->y0[e], bx = edges->x1[e], by = edges->y1[e];
        if (ay == by) {
            mark_along(rows, marks, ay, min2(ax, bx) - near, max2(ax, bx) + near);
            continue;
        }
        double slope = (bx - ax) / (by - ay), top = max2(ay, by);
        for (int64_t r = first_from(rows->y, rows->n_rows, min2(ay, by)); r < rows->n_rows && rows->y[r] < top; r++) {
            double x = ax + (rows->y[r] - ay) * slope;
            int64_t c0 = first_above(rows->x, rows->n_cols, x - near), c1 = first_from(rows->x, rows->n_cols, x + near);
            int64_t i = cells_before(rows, r, c1) - marks->first;
            if (i >= 0 && i < marks->n) marks->of[i] ^= FLIP;
            mark_doubt(rows, marks, r, c0, c1);
        }
    }
    for (int64_t i = 0; i < corners->n; i++)
        mark_along(rows, marks, corners->y[i], corners->x[i] - near, corners->x[i] + near);
}

/* Turn the marks of mark_edges() into 1 inside, 0 outside, 2 in doubt. */
static void fill_marks(const Marks *marks)
{
    uint8_t inside = 0;
    for (int64_t i = 0; i < marks->n; i++) {
        inside ^= marks->of[i] & FLIP;
        marks->of[i] = marks->of[i] & DOUBT ? 2 : inside;
    }
}

static void polygon_mask(const Segments *edges, const Points *corners, const Rows *rows, double near, uint8_t *out)
{
    Marks marks = {0, rows->n_rows * rows->n_cols, out};
    memset(out, 0, (size_t)marks.n);
    mark_edges(edges, corners, rows, near, &marks);
    fill_marks(&marks);
}

KERNEL(polygon_mask)
{
    Segments edges = take_segments(a);
    Points corners = take_points(a);
    Rows rows = {0};
    rows.x = take_all(a, 'd', &rows.n_cols);
    rows.y = take_all(a, 'd', &rows.n_rows);
    double near = take_double(a);
    uint8_t *out = take_out(a, 'B', rows.n_rows * rows.n_cols);
    RUN(a, polygon_mask(&edges, &corners, &rows, near, out));
    Py_RETURN_NONE;
}

typedef struct {
    int64_t n;
    int64_t *of;
} Numbers;

/* The numbers of the cells marked `mark`, in order. */
static Numbers cells_marked(Args *a, const Marks *marks, uint8_t mark)
{
    Numbers cells = {0, NULL};
    int64_t n = 0;
    for (int64_t i = 0; i < marks->n; i++) n += marks->of[i] == mark;
    cells.of = scratch(a, n, sizeof *cells.of);
    if (!cells.of) return cells;
    for (int64_t i = 0; cells.n < n; i++)
        if (marks->of[i] == mark) cells.of[cells.n++] = marks->first + i;
    return cells;
}

static void cells_in_polygon(Args *a, const Segments *edges, const Points *corners, const Rows *rows,
                             const uint8_t *claimed, double south, double north, double near, Numbers *inside,
                             Numbers *doubt)
{
    Marks marks;
    marks.first = rows->start[first_from(rows->y, rows->n_rows, south)];
    marks.n = rows->start[first_above(rows->y, rows->n_rows, north)] - marks.first;
    if (marks.n <= 0) return;
    marks.of = zeroed(a, marks.n, 1);
    if (!marks.of) return;
    mark_edges(edges, corners, rows, near, &marks);
    fill_marks(&marks);
    for (int64_t i = 0; claimed && i < marks.n; i++)
        if (claimed[marks.first + i]) marks.of[i] = 0;
    *inside = cells_marked(a, &marks, 1);
    *doubt = cells_marked(a, &marks, 2);
}

KERNEL(cells_in_polygon)
{
    Segments edges = take_segments(a);
    Points corners = take_points(a);
    Rows rows = take_rows(a);
    const uint8_t *claimed = take_optional(a, 'B', a->failed ? 0 : rows.start[rows.n_rows]);
    double south = take_double(a), north = take_double(a), near = take_double(a);
    Numbers inside = {0, NULL}, doubt = {0, NULL};
    RUN(a, cells_in_polygon(a, &edges, &corners, &rows, claimed, south, north, near, &inside, &doubt));
    if (!worked(a)) return NULL;
    return Py_BuildValue("(NN)", bytes_of(inside.of, inside.n, sizeof(int64_t)),
                         bytes_of(doubt.of, doubt.n, sizeof(int64_t)));
}

/* Along each row, look only at the cells within twice `dist` of where the segment's line crosses it. */
static Numbers cells_near(Args *a, const Segments *s, const Rows *rows, const Points *cells, double dist)
{
    Marks marks = {0, cells->n, zeroed(a, cells->n, 1)};
    if (!marks.of) return (Numbers){0, NULL};
    for (int64_t i = 0; i < s->n; i++) {
        double ax = s->x0[i], ay = s->y0[i], dx = s->x1[i] - ax, dy = s->y1[i] - ay;
        Box box = box_round(s, i, 2.0 * dist);
        double half = dy != 0.0 ? 2.0 * dist * hypot(dx, dy) / fabs(dy) + 1e-9 : 0.0;
        double slope = dy != 0.0 ? dx / dy : 0.0;
        for (int64_t r = first_from(rows->y, rows->n_rows, box.south); r < rows->n_rows && rows->y[r] <= box.north;
             r++) {
            double x = ax + (rows->y[r] - ay) * slope;
            double west = dy != 0.0 ? max2(x - half, box.west) : box.west;
            double east = dy != 0.0 ? min2(x + half, box.east) : box.east;
            int64_t c0 = first_from(rows->x, rows->n_cols, west), c1 = first_above(rows->x, rows->n_cols, east);
            int64_t end = cells_before(rows, r, c1);
            for (int64_t k = cells_before(rows, r, c0); k < end; k++)
                if (!marks.of[k] && is_near(s, i, cells->x[k], cells->y[k], dist * dist)) marks.of[k] = 1;
        }
    }
    return cells_marked(a, &marks, 1);
}

KERNEL(cells_near)
{
    Segments s = take_segments(a);
    Rows rows = take_rows(a);
    Points cells = take_points(a);
    double dist = take_double(a);
    require(a, a->failed || rows.start[rows.n_rows] <= cells.n, "array too small");
    Numbers found = {0, NULL};
    RUN(a, found = cells_near(a, &s, &rows, &cells, dist));
    return bytes_of(found.of, found.n, sizeof(int64_t));
}

/* 1 inside, 0 outside, -1 within `near` of an edge or of the ray east past one of its ends. */
static int8_t in_polygon(const Segments *edges, double x, double y, double near)
{
    int inside = 0;
    for (int64_t e = 0; e < edges->n; e++) {
        double ax = edges->x0[e], ay = edges->y0[e], bx = edges->x1[e], by = edges->y1[e];
        Box box = box_round(edges, e, near);
        if (in_box(&box, x, y) && is_near(edges, e, x, y, near * near)) return -1;
        if (fabs(y - ay) <= near || fabs(y - by) <= near) {
            if (max2(ax, bx) >= x - near) return -1;
        } else if ((ay > y) != (by > y)) {
            double cross = ax + (y - ay) * (bx - ax) / (by - ay);
            if (fabs(cross - x) <= near) return -1;
            inside ^= cross > x;
        }
    }
    return (int8_t)inside;
}

static void points_in_polygon(const Segments *edges, const Points *p, double near, int8_t *out)
{
    for (int64_t i = 0; i < p->n; i++) out[i] = in_polygon(edges, p->x[i], p->y[i], near);
}

KERNEL(points_in_polygon)
{
    Segments edges = take_segments(a);
    Points p = take_points(a);
    double near = take_double(a);
    int8_t *out = take_out(a, 'b', p.n);
    RUN(a, points_in_polygon(&edges, &p, near, out));
    Py_RETURN_NONE;
}

static int any_point_near(Args *a, const Points *p, const Segments *s, double dist)
{
    const Box *boxes = boxes_round(a, s, dist);
    for (int64_t i = 0; boxes && i < p->n; i++)
        if (near_any(s, boxes, p->x[i], p->y[i], dist * dist)) return 1;
    return 0;
}

KERNEL(any_point_near)
{
    Points p = take_points(a);
    Segments s = take_segments(a);
    double dist = take_double(a);
    int found = 0;
    RUN(a, found = any_point_near(a, &p, &s, dist));
    return PyBool_FromLong(found);
}

/* ---- bands and their errors ---------------------------------------------- */

/* One row of samples per cell; a flat array is one sample each. */
static const double *take_samples(Args *a, int64_t *n_cells, int64_t *n_times)
{
    const double *samples = data_of(a, take(a), 'd', 0, 0, NULL);
    const Py_buffer *array = a->failed ? NULL : &a->arrays[a->n_arrays - 1];
    require(a, !array || array->ndim == 1 || array->ndim == 2, "array of the wrong shape");
    *n_cells = a->failed ? 0 : array->shape[0];
    *n_times = a->failed ? 0 : array->ndim == 2 ? array->shape[1] : 1;
    return samples;
}

typedef struct {
    double n, sum;           /* of the bin's samples, less the first value */
    double n_over, sum_over; /* of those above the last value */
} BinTotals;

/* Counting a bin's samples by their whole part, with their sums, gives the sum
 * of |value - sample| for every whole value from running sums. */
static void bin_value_costs(Args *a, const double *samples, int64_t n_cells, int64_t n_times, const int64_t *bin_of,
                            double first_value, int64_t n_bins, int64_t n_values, double *out)
{
    double *count = zeroed(a, n_bins * n_values, sizeof *count), *sum = zeroed(a, n_bins * n_values, sizeof *sum);
    BinTotals *totals = zeroed(a, n_bins, sizeof *totals);
    if (!count || !sum || !totals) return;
    for (int64_t i = 0; i < n_cells; i++) {
        BinTotals cell = {0};
        double *n_at = count + bin_of[i] * n_values, *sum_at = sum + bin_of[i] * n_values;
        for (int64_t t = 0; t < n_times; t++) {
            double q = samples[i * n_times + t] - first_value;
            int64_t whole = (int64_t)floor(q);
            cell.n += 1.0;
            cell.sum += q;
            if (whole < 0) continue;
            if (whole < n_values) {
                n_at[whole] += 1.0;
                sum_at[whole] += q;
            } else {
                cell.n_over += 1.0;
                cell.sum_over += q;
            }
        }
        BinTotals *bin = &totals[bin_of[i]];
        bin->n += cell.n;
        bin->sum += cell.sum;
        bin->n_over += cell.n_over;
        bin->sum_over += cell.sum_over;
    }
    double per_time = 1.0 / (double)n_times;
    for (int64_t b = 0; b < n_bins; b++) {
        double n_above = totals[b].n_over, sum_above = totals[b].sum_over;
        for (int64_t v = n_values - 1; v >= 0; v--) {
            n_above += count[b * n_values + v];
            sum_above += sum[b * n_values + v];
            double over = sum_above - (double)v * n_above;
            double under = (double)v * (totals[b].n - n_above) - (totals[b].sum - sum_above);
            out[b * n_values + v] = (over + under) * per_time;
        }
    }
}

KERNEL(bin_value_costs)
{
    int64_t n_cells, n_times, shape[2];
    const double *samples = take_samples(a, &n_cells, &n_times);
    const int64_t *bin_of = take_in(a, 'q', n_cells);
    double first_value = (double)take_int(a);
    double *out = take_shaped(a, 'd', 1, 2, shape);
    require(a, a->failed || indices_below(bin_of, n_cells, shape[0]), "bin out of range");
    RUN(a, bin_value_costs(a, samples, n_cells, n_times, bin_of, first_value, shape[0], shape[1], out));
    Py_RETURN_NONE;
}

/* Costs closer than this count as equal: the first is taken. */
#define TIE_HPA 1e-9

typedef struct {
    int32_t from, to;
} Span;

typedef struct {
    int32_t start, value; /* the last band's first bin, and the value index of the band before it */
} Step;

typedef struct {
    int32_t value; /* index of the last band's value; -1 when this many bands won't do */
    double cost;
} Best;

typedef struct {
    int64_t n_bins, n_values, first_value, max_diff, extra;
    const double *hi, *lo, *prefix; /* prefix[i][v]: cost of the bins before i at value v */
    double tol;
    const int64_t *run_at; /* where each first bin's runs start in `allowed` */
    const Span *allowed;   /* value indices [from, to) that each run of bins allows */
    Best *best;            /* by band count */
    Step **steps;          /* by band count, then by [bins covered][value] */
    int64_t most;          /* the highest band count looked at */
} Banding;

/* The runs of bins that share a value, by first bin; what a longer run allows only shrinks. With no
 * `allowed`, only fill `run_at`. */
static void list_runs(const Banding *b, int64_t *run_at, Span *allowed)
{
    int64_t n = 0;
    for (int64_t s = 0; s < b->n_bins; s++) {
        double hi = -INFINITY, lo = INFINITY;
        run_at[s] = n;
        for (int64_t e = s; e < b->n_bins; e++) {
            hi = max2(b->hi[e], hi);
            lo = min2(b->lo[e], lo);
            int64_t lowest = (int64_t)ceil(hi - b->tol - 1e-9), highest = (int64_t)floor(lo + b->tol + 1e-9);
            if (lowest > highest) break;
            if (allowed) {
                allowed[n].from = (int32_t)max_int(lowest - b->first_value, 0);
                allowed[n].to = (int32_t)min_int(highest - b->first_value + 1, b->n_values);
            }
            n++;
        }
    }
    run_at[b->n_bins] = n;
}

/* Index of the first of v[from..to) within TIE_HPA of the least, or `from` when none is finite. */
static int64_t first_least(const double *v, int64_t from, int64_t to)
{
    double least = INFINITY;
    for (int64_t i = from; i < to; i++) least = min2(v[i], least);
    int64_t i = from;
    while (isfinite(least) && v[i] > least + TIE_HPA) i++;
    return i;
}

static int any_finite(const double *v, int64_t n)
{
    for (int64_t i = 0; i < n; i++)
        if (isfinite(v[i])) return 1;
    return 0;
}

/* Costs of one more band, from the costs `before` by [bins covered][value of the last band]. `least` and `value`
 * have room for a row. */
static void add_band(const Banding *b, const double *before, double *cost, Step *steps, double *least, int32_t *value)
{
    int64_t n_values = b->n_values;
    for (int64_t s = 0; s < b->n_bins; s++) {
        const double *row = before + s * n_values;
        if (!any_finite(row, n_values)) continue;
        for (int64_t v = 0; v < n_values; v++) {
            int64_t from = max_int(v - b->max_diff, 0), to = min_int(v + b->max_diff + 1, n_values);
            value[v] = (int32_t)first_least(row, from, to);
            least[v] = row[value[v]];
        }
        const double *up_to_s = b->prefix + s * n_values;
        for (int64_t run = b->run_at[s]; run < b->run_at[s + 1]; run++) {
            int64_t e = s + 1 + run - b->run_at[s];
            const double *up_to_e = b->prefix + e * n_values;
            double *cost_e = cost + e * n_values;
            Step *steps_e = steps + e * n_values;
            for (int32_t v = b->allowed[run].from; v < b->allowed[run].to; v++) {
                double total = least[v] + (up_to_e[v] - up_to_s[v]);
                if (total < cost_e[v] - TIE_HPA) {
                    cost_e[v] = total;
                    steps_e[v] = (Step){(int32_t)s, value[v]};
                }
            }
        }
    }
}

/* Dynamic programme over (bins covered, value of the last band), one band at
 * a time, up to `extra` bands more than the fewest that will do. */
static void cheapest_bandings(Args *a, Banding *b)
{
    int64_t n_values = b->n_values, size = (b->n_bins + 1) * n_values, fewest = 0;
    int64_t *run_at = scratch(a, b->n_bins + 1, sizeof *run_at);
    double *before = scratch(a, size, sizeof *before), *cost = scratch(a, size, sizeof *cost);
    double *least = scratch(a, n_values, sizeof *least);
    int32_t *value = scratch(a, n_values, sizeof *value);
    b->best = scratch(a, b->n_bins + 1, sizeof *b->best);
    b->steps = scratch(a, b->n_bins + 1, sizeof *b->steps);
    if (a->out_of_memory) return;
    list_runs(b, run_at, NULL);
    Span *allowed = scratch(a, run_at[b->n_bins], sizeof *allowed);
    if (!allowed) return;
    list_runs(b, run_at, allowed);
    b->run_at = run_at;
    b->allowed = allowed;

    for (int64_t i = 0; i < size; i++) before[i] = i < n_values ? 0.0 : INFINITY;
    for (int64_t k = 1; k <= b->n_bins && (!fewest || k <= fewest + b->extra); k++) {
        b->steps[k] = scratch(a, size, sizeof(Step));
        if (!b->steps[k]) return;
        for (int64_t i = 0; i < size; i++) cost[i] = INFINITY;
        add_band(b, before, cost, b->steps[k], least, value);
        const double *all = cost + b->n_bins * n_values;
        b->most = k;
        b->best[k].value = -1;
        if (any_finite(all, n_values)) {
            b->best[k].value = (int32_t)first_least(all, 0, n_values);
            b->best[k].cost = all[b->best[k].value];
            if (!fewest) fewest = k;
        }
        if (!any_finite(cost, size)) return;
        double *spare = before;
        before = cost;
        cost = spare;
    }
}

/* [(first bin, end bin, value index), ...] of the cheapest `k` bands. */
static PyObject *read_bands(const Banding *b, int64_t k)
{
    PyObject *bands = PyList_New((Py_ssize_t)k);
    int32_t end = (int32_t)b->n_bins, value = b->best[k].value;
    for (int64_t i = k; bands && i > 0; i--) {
        Step step = b->steps[i][end * b->n_values + value];
        PyObject *band = Py_BuildValue("(iii)", step.start, end, value);
        if (!band) Py_CLEAR(bands);
        else PyList_SET_ITEM(bands, (Py_ssize_t)(i - 1), band);
        end = step.start;
        value = step.value;
    }
    return bands;
}

KERNEL(cheapest_bandings)
{
    Banding b = {0};
    int64_t shape[2];
    b.hi = take_all(a, 'd', &b.n_bins);
    b.lo = take_in(a, 'd', b.n_bins);
    b.prefix = take_shaped(a, 'd', 0, 2, shape);
    b.n_values = shape[1];
    b.tol = take_double(a);
    b.first_value = take_int(a);
    b.max_diff = take_int(a);
    b.extra = take_int(a);
    require(a, shape[0] > b.n_bins, "array too small");
    RUN(a, cheapest_bandings(a, &b));
    if (!worked(a)) return NULL;
    PyObject *found = PyDict_New();
    for (int64_t k = 1; found && k <= b.most; k++) {
        if (b.best[k].value < 0) continue;
        PyObject *count = PyLong_FromLongLong(k), *banding = Py_BuildValue("(dN)", b.best[k].cost, read_bands(&b, k));
        if (!count || !banding || PyDict_SetItem(found, count, banding) < 0) Py_CLEAR(found);
        Py_XDECREF(count);
        Py_XDECREF(banding);
    }
    if (found && !PyDict_GET_SIZE(found)) Py_SETREF(found, Py_NewRef(Py_None));
    return found;
}

typedef struct {
    double abs_sum, sum, worst;
    int64_t n;
} Errors;

static Errors band_error_sums(double value, const int64_t *cell_band, int64_t band, const double *samples,
                              int64_t n_cells, int64_t n_times)
{
    Errors errors = {0};
    for (int64_t i = 0; i < n_cells; i++) {
        if (cell_band[i] != band) continue;
        for (int64_t t = 0; t < n_times; t++) {
            double e = value - samples[i * n_times + t];
            errors.abs_sum += fabs(e);
            errors.sum += e;
            errors.worst = max2(fabs(e), errors.worst);
        }
        errors.n += n_times;
    }
    return errors;
}

KERNEL(band_error_sums)
{
    int64_t n_bands, n_cells, n_times;
    double value = take_double(a);
    const int64_t *cell_band = take_all(a, 'q', &n_bands);
    int64_t band = take_int(a);
    const double *samples = take_samples(a, &n_cells, &n_times);
    require(a, n_bands == n_cells, "need a band for each cell");
    Errors e = {0};
    RUN(a, e = band_error_sums(value, cell_band, band, samples, n_cells, n_times));
    return worked(a) ? Py_BuildValue("(dddL)", e.abs_sum, e.sum, e.worst, (long long)e.n) : NULL;
}

/* Points along a polygon's rings, where the field is checked between the grid's own points. */
typedef struct {
    int64_t n;
    const double *x, *y;
    const int64_t *at; /* ring i is corners at[i]..at[i + 1] - 1, the first one repeated last */
    double spacing;
} Rings;

static Rings take_rings(Args *a)
{
    Rings rings;
    Points corners = take_points(a);
    int64_t n_at;
    rings.x = corners.x;
    rings.y = corners.y;
    rings.at = take_all(a, 'q', &n_at);
    rings.n = n_at - 1;
    rings.spacing = take_double(a);
    require(a, a->failed || (n_at > 0 && offsets_fit(rings.at, rings.n, corners.n)), "rings don't fit the corners");
    require(a, a->failed || rings.spacing > 0.0, "spacing must be above 0");
    return rings;
}

static Box take_bounds(Args *a)
{
    Box b;
    b.west = take_double(a);
    b.east = take_double(a);
    b.south = take_double(a);
    b.north = take_double(a);
    return b;
}

static double ring_length(const double *x, const double *y, int64_t corners)
{
    double length = 0.0;
    for (int64_t i = 0; i + 1 < corners; i++) length += hypot(x[i + 1] - x[i], y[i + 1] - y[i]);
    return length;
}

/* `n` even steps round one ring, from its first corner; those in `box` go to `out_x`, `out_y`. How many did. */
static int64_t walk_ring(const double *x, const double *y, int64_t corners, double length, int64_t n, const Box *box,
                         double *out_x, double *out_y)
{
    int64_t kept = 0, k = 0;
    double step = length / (double)n, from = 0.0;
    for (int64_t i = 0; i + 1 < corners && k < n; i++) {
        double ax = x[i], ay = y[i], bx = x[i + 1], by = y[i + 1], dx = bx - ax, dy = by - ay;
        double side = hypot(dx, dy), to = from + side, per_length = side > 0.0 ? 1.0 / side : 0.0;
        int last = i + 2 == corners;
        int outside = max2(ax, bx) < box->west || min2(ax, bx) > box->east || max2(ay, by) < box->south ||
                      min2(ay, by) > box->north;
        for (; k < n && (last || (double)k * step < to); k++) {
            if (outside) continue;
            double t = side > 0.0 ? ((double)k * step - from) * per_length : 0.0;
            double px = ax + dx * t, py = ay + dy * t;
            if (!in_box(box, px, py)) continue;
            out_x[kept] = px;
            out_y[kept++] = py;
        }
        from = to;
    }
    return kept;
}

/* Points every `spacing` along the rings (at least 4 to a ring), those in `box` only. */
static Points points_along(Args *a, const Rings *rings, const Box *box)
{
    Points found = {0, NULL, NULL};
    double *length = scratch(a, rings->n, sizeof *length);
    int64_t *steps = scratch(a, rings->n, sizeof *steps), room = 0;
    if (!length || !steps) return found;
    for (int64_t i = 0; i < rings->n; i++) {
        int64_t from = rings->at[i];
        length[i] = ring_length(rings->x + from, rings->y + from, rings->at[i + 1] - from);
        steps[i] = max_int((int64_t)(length[i] / rings->spacing), 4);
        room += steps[i];
    }
    double *x = scratch(a, room, sizeof *x), *y = scratch(a, room, sizeof *y);
    if (!x || !y) return found;
    found.x = x;
    found.y = y;
    for (int64_t i = 0; i < rings->n; i++) {
        const double *ring_x = rings->x + rings->at[i], *ring_y = rings->y + rings->at[i];
        int64_t corners = rings->at[i + 1] - rings->at[i];
        if (length[i] > 0.0) {
            found.n += walk_ring(ring_x, ring_y, corners, length[i], steps[i], box, x + found.n, y + found.n);
        } else if (corners > 1 && in_box(box, ring_x[0], ring_y[0])) {
            x[found.n] = ring_x[0];
            y[found.n++] = ring_y[0];
        }
    }
    return found;
}

/* The highest and lowest QNH of a period, and the terrain that says where the forecast must hold. */
typedef struct {
    Axes axes;
    const double *elev, *hi, *lo;
    double low_level_ft;
    int any_height; /* the area has no low ground: it must hold everywhere */
    double value;
} Check;

static Check take_check(Args *a)
{
    Check c;
    int64_t shape[2];
    c.elev = take_shaped(a, 'd', 0, 2, shape);
    c.axes.ny = shape[0];
    c.axes.nx = shape[1];
    c.hi = take_in(a, 'd', shape[0] * shape[1]);
    c.lo = take_in(a, 'd', shape[0] * shape[1]);
    take_origin(a, &c.axes);
    c.low_level_ft = take_double(a);
    c.any_height = take_int(a) != 0;
    c.value = take_double(a);
    return c;
}

static inline int must_hold(const Check *c, Place p)
{
    return c->any_height || value_at(c->elev, &c->axes, p) < c->low_level_ft;
}

static double edge_worst(Args *a, const Rings *rings, Box box, const Segments *lines, double near, const Check *c)
{
    Box round = {INFINITY, -INFINITY, INFINITY, -INFINITY};
    const Box *boxes = boxes_round(a, lines, near);
    for (int64_t i = 0; boxes && i < lines->n; i++) {
        round.west = min2(boxes[i].west, round.west);
        round.east = max2(boxes[i].east, round.east);
        round.south = min2(boxes[i].south, round.south);
        round.north = max2(boxes[i].north, round.north);
    }
    box = (Box){max2(round.west, box.west), min2(round.east, box.east), max2(round.south, box.south),
                min2(round.north, box.north)};
    double worst = 0.0;
    if (box.west > box.east || box.south > box.north) return worst;
    Points p = points_along(a, rings, &box);
    for (int64_t i = 0; i < p.n; i++) {
        if (!near_any(lines, boxes, p.x[i], p.y[i], near * near)) continue;
        Place at = place_of(&c->axes, p.x[i], p.y[i]);
        if (!must_hold(c, at)) continue;
        double e = max2(value_at(c->hi, &c->axes, at) - c->value, c->value - value_at(c->lo, &c->axes, at));
        if (e > worst || isnan(e)) worst = e;
    }
    return worst;
}

KERNEL(edge_worst)
{
    Rings rings = take_rings(a);
    Box box = take_bounds(a);
    Segments lines = take_segments(a);
    double near = take_double(a);
    Check check = take_check(a);
    double worst = 0.0;
    RUN(a, worst = edge_worst(a, &rings, box, &lines, near, &check));
    return PyFloat_FromDouble(worst);
}

/* `found` gets the points; 0 when a value is not a number. */
static int edge_beyond(Args *a, const Rings *rings, const Box *box, const Check *c, double limit, Points *found)
{
    Points p = points_along(a, rings, box);
    double *x = scratch(a, p.n, sizeof *x), *y = scratch(a, p.n, sizeof *y);
    if (!x || !y) return 0;
    *found = (Points){0, x, y};
    for (int64_t i = 0; i < p.n; i++) {
        Place at = place_of(&c->axes, p.x[i], p.y[i]);
        if (!must_hold(c, at)) continue;
        double over = value_at(c->hi, &c->axes, at) - c->value, under = c->value - value_at(c->lo, &c->axes, at);
        if (isnan(over) || isnan(under)) return 0;
        if (!(max2(over, under) > limit)) continue;
        x[found->n] = p.x[i];
        y[found->n++] = p.y[i];
    }
    return 1;
}

KERNEL(edge_beyond)
{
    Rings rings = take_rings(a);
    Box box = take_bounds(a);
    Check check = take_check(a);
    double limit = take_double(a);
    Points found = {0, NULL, NULL};
    int known = 0;
    RUN(a, known = edge_beyond(a, &rings, &box, &check, limit, &found));
    if (!worked(a)) return NULL;
    if (!known) Py_RETURN_NONE;
    return Py_BuildValue("(NN)", bytes_of(found.x, found.n, sizeof(double)),
                         bytes_of(found.y, found.n, sizeof(double)));
}

/* ---- drawings of split lines --------------------------------------------- */

static inline double turn(double ax, double ay, double bx, double by, double cx, double cy)
{
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

/* Whether the segments a-b and c-d meet. When their boxes overlap, an end in
 * line with the other segment counts, touching or not: rounding can't tell. */
static inline int meet(double ax, double ay, double bx, double by, double cx, double cy, double dx, double dy)
{
    if (max2(ax, bx) < min2(cx, dx) || max2(cx, dx) < min2(ax, bx)) return 0;
    if (max2(ay, by) < min2(cy, dy) || max2(cy, dy) < min2(ay, by)) return 0;
    double a = turn(cx, cy, dx, dy, ax, ay), b = turn(cx, cy, dx, dy, bx, by);
    double c = turn(ax, ay, bx, by, cx, cy), d = turn(ax, ay, bx, by, dx, dy);
    return a == 0 || b == 0 || c == 0 || d == 0 || ((a > 0) != (b > 0) && (c > 0) != (d > 0));
}

#define MAX_FITS 64 /* values a uint64_t has a bit for */

/* The low-level cells of an area as points of a grid. */
typedef struct {
    int64_t ny, nx, n_cells, n_values;
    const double *x, *y;
    const int64_t *cell;   /* the cell at each point, or -1 */
    const double *hi, *lo; /* by cell */
    const double *values;
    double limit;
    double near;           /* a point this close to a line is joined to nothing */
    double step_x, step_y; /* nor are points further apart than this */
} CellGrid;

enum { BY_LINE = 1, CUT_EAST = 2, CUT_NORTH = 4 };

/* Flag the points near segment `s`, and those it cuts off from the next point east or north. */
static void mark_cuts(const CellGrid *g, const Segments *lines, int64_t s, uint8_t *cut)
{
    double ax = lines->x0[s], ay = lines->y0[s], bx = lines->x1[s], by = lines->y1[s], dx = bx - ax, dy = by - ay;
    double pad = g->near + 1e-7;
    Box box = {min2(ax, bx) - pad - g->step_x, max2(ax, bx) + pad + g->step_x, min2(ay, by) - pad - g->step_y,
               max2(ay, by) + pad + g->step_y};
    int slopes = fabs(dy) > 1e-12;
    /* How far along a row from where the line crosses it a point can matter. */
    double half =
        slopes ? (g->step_y * fabs(dx) + (pad + g->step_x) * hypot(dx, dy)) / fabs(dy) + 2.0 * g->step_x : 0.0;
    int64_t r = max_int(first_from(g->y, g->ny, box.south) - 1, 0);
    int64_t last_row = min_int(first_above(g->y, g->ny, box.north), g->ny - 1);
    int64_t west = max_int(first_from(g->x, g->nx, box.west) - 1, 0);
    int64_t east = min_int(first_above(g->x, g->nx, box.east), g->nx - 1);
    for (; r <= last_row; r++) {
        double y = g->y[r];
        int64_t c = west, last = east;
        if (slopes) {
            double cross = ax + (y - ay) * (dx / dy);
            c = max_int(first_from(g->x, g->nx, cross - half), west);
            last = min_int(first_above(g->x, g->nx, cross + half), east);
        }
        for (; c <= last; c++) {
            double x = g->x[c];
            uint8_t *flags = &cut[r * g->nx + c];
            if (is_near(lines, s, x, y, g->near * g->near)) *flags |= BY_LINE;
            if (c + 1 < g->nx && g->x[c + 1] - x <= g->step_x && meet(x, y, g->x[c + 1], y, ax, ay, bx, by))
                *flags |= CUT_EAST;
            if (r + 1 < g->ny && g->y[r + 1] - y <= g->step_y && meet(x, y, x, g->y[r + 1], ax, ay, bx, by))
                *flags |= CUT_NORTH;
        }
    }
}

/* A bit for each value within the limit of cell `i`. */
static inline uint64_t fits_of(const CellGrid *g, int64_t i)
{
    double hi = g->hi[i], lo = g->lo[i], limit = g->limit;
    uint64_t fits = 0;
    for (int64_t k = 0; k < g->n_values; k++) {
        double v = g->values[k];
        fits |= (uint64_t)((hi - v <= limit) & (v - lo <= limit)) << k;
    }
    return fits;
}

static int drawing_can_hold(Args *a, const CellGrid *g, const Segments *lines)
{
    int64_t nx = g->nx, n = g->ny * nx;
    uint8_t *cut = zeroed(a, n, 1);
    int32_t *up = scratch(a, n, sizeof *up);      /* -1 for a point joined to nothing */
    uint64_t *fits = scratch(a, n, sizeof *fits); /* by root: the values that fit every point joined to it */
    if (!cut || !up || !fits) return 1;
    for (int64_t s = 0; s < lines->n; s++) mark_cuts(g, lines, s, cut);
    for (int64_t r = 0; r < g->ny; r++) {
        int joins_south = r > 0 && g->y[r] - g->y[r - 1] <= g->step_y;
        int32_t west = -1; /* the root of the point before, when that joins this one */
        for (int64_t c = 0; c < nx; c++) {
            int32_t i = (int32_t)(r * nx + c), root = i, south;
            up[i] = -1;
            if (g->cell[i] < 0 || g->cell[i] >= g->n_cells || cut[i] & BY_LINE) {
                west = -1;
                continue;
            }
            uint64_t here = fits_of(g, g->cell[i]);
            if (west >= 0 && g->x[c] - g->x[c - 1] <= g->step_x) {
                root = west;
                here &= fits[root];
            }
            up[i] = root;
            if (joins_south && up[i - nx] >= 0 && !(cut[i - nx] & CUT_NORTH) &&
                (south = find(up, (int32_t)(i - nx))) != root) {
                here &= fits[south];
                if (south < root) up[root] = south, root = south;
                else up[south] = root;
            }
            if (!here) return 0;
            fits[root] = here;
            west = cut[i] & CUT_EAST ? -1 : root;
        }
    }
    return 1;
}

KERNEL(drawing_can_hold)
{
    CellGrid g;
    int64_t shape[2];
    g.x = take_all(a, 'd', &g.nx);
    g.y = take_all(a, 'd', &g.ny);
    g.cell = take_shaped(a, 'q', 0, 2, shape);
    g.hi = take_all(a, 'd', &g.n_cells);
    g.lo = take_in(a, 'd', g.n_cells);
    g.values = take_all(a, 'd', &g.n_values);
    Segments lines = take_segments(a);
    g.limit = take_double(a);
    g.near = take_double(a);
    g.step_x = take_double(a);
    g.step_y = take_double(a);
    require(a, shape[0] == g.ny && shape[1] == g.nx, "cell map doesn't fit the axes");
    require(a, g.ny * g.nx < INT32_MAX, "grid too large");
    int can = 1;
    if (g.n_values <= MAX_FITS) RUN(a, can = drawing_can_hold(a, &g, &lines));
    return PyBool_FromLong(can);
}

/* Circles round one centre. Ring k holds the points between radii k and k + 1; the bands of circles
 * are chained outwards, circle i at radius index b[i] > b[i - 1]. */
typedef struct {
    int64_t n_radii, n_targets, n_values;
    const double *hi, *lo; /* by ring */
    const int64_t *radii;
    const double *targets;  /* the radius wanted for each of the first circles */
    const uint8_t *within;  /* the circle at this radius lies wholly in the area */
    const uint8_t *crosses; /* it crosses another split line */
    const int64_t *values;
    const int64_t *inner;            /* index of the value inside each of the first circles */
    const double *tail_hi, *tail_lo; /* over the rings from k on that must take the outer value */
    int64_t extra;                   /* circles allowed beyond the targets */
    int64_t pad;                     /* rings either side of a circle that its bands must also hold */
    int64_t outer, max_diff;
    double tol, extra_cost;
} Circles;

typedef struct {
    double cost;             /* infinite when no chain ends here */
    int32_t from;            /* radius index of the circle inside this one */
    int32_t lowest, highest; /* values the band inside this circle may have */
} Link;

#define ANY_VALUE 1000000 /* beyond any value: no limit */

/* Try circle `i` at every radius outside radius `from`, where `inside` ends (NULL for the first circle). */
static void add_circle(const Circles *c, int64_t i, int64_t from, const Link *inside, Link *links)
{
    double hi = -INFINITY, lo = INFINITY;
    int64_t seen = max_int(from - c->pad, 0);
    for (int64_t b = from + 1; b < c->n_radii && !c->crosses[b]; b++) {
        for (; seen <= min_int(b - 1 + c->pad, c->n_radii - 1); seen++) {
            hi = max2(c->hi[seen], hi);
            lo = min2(c->lo[seen], lo);
        }
        int64_t lowest = isfinite(hi) ? (int64_t)ceil(hi - c->tol - 1e-9) : -ANY_VALUE;
        int64_t highest = isfinite(lo) ? (int64_t)floor(lo + c->tol + 1e-9) : ANY_VALUE;
        if (lowest > highest) break; /* and wider bands hold more */
        if (!c->within[b]) {
            if (i >= c->n_targets) continue;
            lowest = max_int(lowest, c->values[c->inner[i]]);
            highest = min_int(highest, c->values[c->inner[i]]);
        }
        if (inside) {
            lowest = max_int(lowest, inside->lowest - c->max_diff);
            highest = min_int(highest, inside->highest + c->max_diff);
        }
        if (lowest > highest) continue;
        double cost = inside ? inside->cost : 0.0;
        cost += i < c->n_targets ? fabs((double)c->radii[b] - c->targets[i]) : c->extra_cost;
        if (cost < links[b].cost) links[b] = (Link){cost, (int32_t)from, (int32_t)lowest, (int32_t)highest};
    }
}

/* Links by [circle][radius index]. Sets the last circle and its radius, or leaves them when no chain holds. */
static Link *circle_chain(Args *a, const Circles *c, int64_t *last, int64_t *last_radius)
{
    int64_t circles = c->n_targets + c->extra, n = c->n_radii;
    Link *links = scratch(a, circles * n, sizeof *links);
    if (!links) return NULL;
    for (int64_t i = 0; i < circles * n; i++) links[i].cost = INFINITY;
    double v = (double)c->values[c->outer], best = INFINITY;
    for (int64_t i = 0; i < circles; i++) {
        Link *here = links + i * n;
        if (!i) add_circle(c, 0, 0, NULL, here);
        for (int64_t from = 1; i && from < n; from++)
            if (isfinite(here[from - n].cost)) add_circle(c, i, from, &here[from - n], here);
        for (int64_t b = 1; b < n; b++) {
            if (!isfinite(here[b].cost)) continue;
            if (here[b].lowest - c->max_diff > v || v > here[b].highest + c->max_diff) continue;
            int64_t tail = max_int(b - c->pad, 0);
            if (!(c->tail_hi[tail] - v <= c->tol + 1e-9 && v - c->tail_lo[tail] <= c->tol + 1e-9)) continue;
            double cost = here[b].cost; /* and each target left without a circle costs as much as an extra one */
            if (i < c->n_targets - 1) cost += (double)(c->n_targets - 1 - i) * c->extra_cost;
            if (cost < best) {
                best = cost;
                *last = i;
                *last_radius = b;
            }
        }
    }
    return links;
}

KERNEL(circle_chain)
{
    Circles c;
    c.hi = take_all(a, 'd', &c.n_radii);
    c.lo = take_in(a, 'd', c.n_radii);
    c.radii = take_in(a, 'q', c.n_radii);
    c.targets = take_all(a, 'd', &c.n_targets);
    c.within = take_in(a, 'B', c.n_radii);
    c.crosses = take_in(a, 'B', c.n_radii);
    c.values = take_all(a, 'q', &c.n_values);
    c.inner = take_in(a, 'q', c.n_targets);
    c.tail_hi = take_in(a, 'd', c.n_radii);
    c.tail_lo = take_in(a, 'd', c.n_radii);
    c.extra = take_int(a);
    c.pad = take_int(a);
    c.outer = take_int(a);
    c.max_diff = take_int(a);
    c.tol = take_double(a);
    c.extra_cost = take_double(a);
    require(a, c.extra >= 0 && c.pad >= 0, "extra and pad must not be negative");
    require(a, a->failed || (indices_below(&c.outer, 1, c.n_values) && indices_below(c.inner, c.n_targets, c.n_values)),
            "value index out of range");
    int64_t last = -1, radius = 0;
    Link *links = NULL;
    RUN(a, links = circle_chain(a, &c, &last, &radius));
    if (!worked(a)) return NULL;
    if (last < 0) Py_RETURN_NONE;
    PyObject *chain = PyList_New((Py_ssize_t)last + 1);
    for (int64_t i = last; chain && i >= 0; i--) {
        const Link *link = &links[i * c.n_radii + radius];
        PyObject *circle = Py_BuildValue("(iiii)", (int)i, (int)radius, link->lowest, link->highest);
        if (!circle) Py_CLEAR(chain);
        else PyList_SET_ITEM(chain, (Py_ssize_t)i, circle);
        radius = link->from;
    }
    return chain;
}

/* ---- point test of a split drawing (pointtest.py) ------------------------ */

#define BLOCK 16 /* points in each block of the extremes' tables; pointtest.py has the same */
#define MAX_LINES 32
#define MAX_VALUES 32
#define CLOSE 1e-8 /* degrees: a point this close to a line may take either side */

/* What the tests of one area and period share. All but `values` are by row and then column of the grid. */
typedef struct {
    int ny, nx, n_values, n_times;
    double x0, dx, y0, dy;
    const Span *zone;           /* runs of points in the zone */
    const int32_t *zone_at;     /* where each row's start */
    const uint8_t *cut;         /* the zone's edge passes between this point and the one a row down, or NULL */
    const float *hi, *hi_block; /* highest QNH, and the highest of each block */
    const float *lo, *lo_block;
    const float *sample_hi, *sample_hi_block; /* the same over the hourly samples; NULL when no bound is wanted */
    const float *sample_lo, *sample_lo_block;
    const int32_t *n, *n_inside;       /* [ny][nx + 1]: low points, and those in the area itself, west of each column */
    const double *sum;                 /* [ny][nx + 1]: sum of their samples */
    const double *abs_sum[MAX_VALUES]; /* per value, [ny][nx + 1]: sum of |value - sample| */
    const double *values;
} Tables;

/* One drawing: open lines carried on past both ends, and closed rings. */
typedef struct {
    int n;
    const double *corners; /* x, y of each */
    const int32_t *at;     /* where each line's corners start */
    const int32_t *ring;
    const double *sides; /* x, y of points in pairs, one either side of a line */
    const int32_t *side_at;
    double tol;
} Drawing;

/* Neighbouring points of a row with no line between them. */
typedef struct {
    int row, from, to, part;
    uint32_t side; /* a bit for each line */
} Run;

/* Runs joined from row to row without crossing a line. */
typedef struct {
    double highest, lowest;
    double sample_highest, sample_lowest;
    double n, n_inside, sum;
    uint32_t fits; /* a bit for each value */
} Part;

typedef struct {
    const Tables *t;
    const Drawing *d;
    int n, room;
    Run *runs;
    int *row_at; /* where each row's runs start */
    int skipped; /* some low point is too close to a line to say */
    Part *parts;
    int n_parts;
    double *abs_sums; /* [part][value] */
} Split;

typedef struct {
    int col, line;
} Crossing;

/* Column of the first grid point at or east of x. */
static int col_from(const Tables *t, double x)
{
    double c = ceil((x - t->x0) / t->dx);
    return c < 0 ? 0 : c > t->nx ? t->nx : (int)c;
}

/* One past the last column at or west of x. */
static int col_to(const Tables *t, double x)
{
    double c = floor((x - t->x0) / t->dx) + 1.0;
    return c < 0 ? 0 : c > t->nx ? t->nx : (int)c;
}

/* 1 inside a ring; for an open line of up to three corners between its two far ends, 1 on its left. */
static int side_of(const double *c, int n, int ring, double x, double y)
{
    if (ring) {
        int inside = 0;
        for (int i = 0; i + 1 < n; i++) {
            const double *a = c + 2 * i, *b = a + 2;
            if ((a[1] > y) != (b[1] > y)) inside ^= a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) < x;
        }
        return inside;
    }
    const double *first = c, *last = c + 2 * (n - 1);
    if (n <= 4) return turn(first[0], first[1], last[0], last[1], x, y) > 0;
    const double *bend = c + 4;
    int left1 = turn(first[0], first[1], bend[0], bend[1], x, y) > 0;
    int left2 = turn(bend[0], bend[1], last[0], last[1], x, y) > 0;
    int bends_left = (bend[0] - first[0]) * (last[1] - bend[1]) - (bend[1] - first[1]) * (last[0] - bend[0]) > 0;
    return bends_left ? left1 && left2 : left1 || left2;
}

/* Where the lines cross the row at `y`, in order of column, and the columns too close to a line to call.
 * `side` gets the sides of the row's west end. */
static void cross_row(const Tables *t, const Drawing *d, double y, uint32_t *side, Crossing *crossings,
                      int *n_crossings, Span *close, int *n_close)
{
    *side = 0;
    *n_crossings = *n_close = 0;
    for (int i = 0; i < d->n; i++) {
        const double *c = d->corners + 2 * d->at[i];
        int n = d->at[i + 1] - d->at[i];
        if (side_of(c, n, d->ring[i], t->x0, y)) *side |= 1u << i;
        for (int e = 0; e + 1 < n; e++) {
            const double *a = c + 2 * e, *b = a + 2;
            double dy = b[1] - a[1];
            if (min2(a[1], b[1]) > y + CLOSE || max2(a[1], b[1]) < y - CLOSE) continue;
            double west = min2(a[0], b[0]) - CLOSE, east = max2(a[0], b[0]) + CLOSE, x = 0.0;
            if (dy != 0.0) x = a[0] + (y - a[1]) * ((b[0] - a[0]) / dy);
            if (fabs(dy) > 4 * CLOSE) { /* else it runs along the row */
                double half = CLOSE * hypot(b[0] - a[0], dy) / fabs(dy) + 1e-12;
                west = x - half;
                east = x + half;
            }
            Span span = {col_from(t, west), col_to(t, east)};
            if (span.to > span.from) close[(*n_close)++] = span;
            if ((a[1] > y) == (b[1] > y)) continue;
            double col = ceil((x - t->x0) / t->dx);
            if (col < 1 || col > t->nx) continue;
            int j = (*n_crossings)++;
            for (; j > 0 && crossings[j - 1].col > (int)col; j--) crossings[j] = crossings[j - 1];
            crossings[j] = (Crossing){(int)col, i};
        }
    }
}

static int add_run(Args *a, Split *s, Run run)
{
    if (s->n == s->room) {
        Run *more = scratch(a, 2 * (int64_t)s->room, sizeof *more);
        if (!more) return 0;
        if (s->n) memcpy(more, s->runs, (size_t)s->n * sizeof *more);
        s->runs = more;
        s->room *= 2;
    }
    s->runs[s->n++] = run;
    return 1;
}

/* Add row r's points from..to-1, less those in `close`. */
static int add_runs(Args *a, Split *s, int r, int from, int to, uint32_t side, const Span *close, int n_close)
{
    const int32_t *n = s->t->n + (int64_t)r * (s->t->nx + 1);
    while (from < to) {
        int stop = to, next = to;
        for (int i = 0; i < n_close; i++) {
            if (close[i].to <= from || close[i].from >= stop) continue;
            stop = close[i].from > from ? close[i].from : from;
            next = close[i].to < to ? close[i].to : to;
        }
        if (stop > from && !add_run(a, s, (Run){r, from, stop, 0, side})) return 0;
        if (next > stop && n[next] > n[stop]) s->skipped = 1;
        from = next > from ? next : from + 1;
    }
    return 1;
}

/* Cut each row of the zone into runs where the lines cross it. */
static int cut_rows(Args *a, Split *s)
{
    const Tables *t = s->t;
    int corners = s->d->at[s->d->n];
    Crossing *crossings = scratch(a, corners + 1, sizeof *crossings);
    Span *close = scratch(a, corners + 1, sizeof *close);
    s->room = 4 * t->ny + 256;
    s->runs = scratch(a, s->room, sizeof *s->runs);
    s->row_at = scratch(a, t->ny + 1, sizeof *s->row_at);
    if (a->out_of_memory) return 0;
    for (int r = 0; r < t->ny; r++) {
        uint32_t side;
        int n_crossings, n_close, c = 0;
        s->row_at[r] = s->n;
        if (t->zone_at[r] == t->zone_at[r + 1]) continue;
        cross_row(t, s->d, t->y0 + r * t->dy, &side, crossings, &n_crossings, close, &n_close);
        for (int z = t->zone_at[r]; z < t->zone_at[r + 1]; z++) {
            int from = t->zone[z].from, end = t->zone[z].to;
            while (from < end) {
                for (; c < n_crossings && crossings[c].col <= from; c++) side ^= 1u << crossings[c].line;
                int to = c < n_crossings && crossings[c].col < end ? crossings[c].col : end;
                if (!add_runs(a, s, r, from, to, side, close, n_close)) return 0;
                from = to;
            }
        }
    }
    s->row_at[t->ny] = s->n;
    return 1;
}

/* Columns where one line passes twice between two rows: points there can be
 * on the same side of every line and still have a line between them. The
 * count, or -1 when there are more than `room`. */
static int doubled_columns(const Tables *t, const Drawing *d, double south, double north, Span *piece, Span *doubled,
                           int room)
{
    int count = 0;
    for (int i = 0; i < d->n; i++) {
        int n = 0;
        for (int e = d->at[i]; e + 1 < d->at[i + 1]; e++) {
            const double *a = d->corners + 2 * e, *b = a + 2;
            if (min2(a[1], b[1]) > north || max2(a[1], b[1]) < south) continue;
            double x0 = a[0], x1 = b[0], dy = b[1] - a[1];
            if (dy != 0.0) {
                double at_south = (south - a[1]) / dy, at_north = (north - a[1]) / dy;
                x0 = a[0] + max2(0.0, min2(at_south, at_north)) * (b[0] - a[0]);
                x1 = a[0] + min2(1.0, max2(at_south, at_north)) * (b[0] - a[0]);
            }
            piece[n++] = (Span){col_from(t, min2(x0, x1) - CLOSE), col_to(t, max2(x0, x1) + CLOSE)};
        }
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++) {
                Span both = {(int32_t)max_int(piece[p].from, piece[q].from),
                             (int32_t)min_int(piece[p].to, piece[q].to)};
                if (both.to <= both.from) continue;
                if (count == room) return -1;
                doubled[count++] = both;
            }
    }
    return count;
}

/* Whether some column of from..to-1 has nothing between its two points. */
static int open_between(int from, int to, const uint8_t *cut, const Span *doubled, int n_doubled)
{
    if (!cut && !n_doubled) return 1;
    for (int x = from; x < to; x++) {
        int open = !(cut && cut[x]);
        for (int i = 0; i < n_doubled && open; i++) open = x < doubled[i].from || x >= doubled[i].to;
        if (open) return 1;
    }
    return 0;
}

/* Join the runs of neighbouring rows into parts and number them. 0 when it can't tell. */
static int join_rows(Args *a, Split *s)
{
    const Tables *t = s->t;
    int corners = s->d->at[s->d->n], room = 8 * corners + 8;
    int32_t *up = scratch(a, s->n, sizeof *up);
    Span *doubled = scratch(a, room, sizeof *doubled), *piece = scratch(a, corners + 1, sizeof *piece);
    if (a->out_of_memory) return 0;
    for (int i = 0; i < s->n; i++) up[i] = i;
    for (int r = 1; r < t->ny; r++) {
        int i = s->row_at[r - 1], j = s->row_at[r], end_i = j, end_j = s->row_at[r + 1];
        if (i == end_i || j == end_j) continue;
        double y0 = t->y0 + (r - 1) * t->dy, y1 = t->y0 + r * t->dy;
        int n_doubled = doubled_columns(t, s->d, min2(y0, y1), max2(y0, y1), piece, doubled, room);
        if (n_doubled < 0) return 0;
        const uint8_t *cut = t->cut ? t->cut + (int64_t)r * t->nx : NULL;
        while (i < end_i && j < end_j) {
            const Run *p = &s->runs[i], *q = &s->runs[j];
            int from = p->from > q->from ? p->from : q->from, to = p->to < q->to ? p->to : q->to;
            if (from < to && p->side == q->side && find(up, i) != find(up, j) &&
                open_between(from, to, cut, doubled, n_doubled))
                join(up, i, j);
            if (p->to < q->to) i++;
            else j++;
        }
    }
    for (int i = 0; i < s->n; i++) s->runs[i].part = up[i] == i ? s->n_parts++ : s->runs[find(up, i)].part;
    return 1;
}

static inline float further(float a, float b, int up) { return (up ? a > b : a < b) ? a : b; }

/* Highest (`up`) or lowest of a row's values from..to-1, by whole blocks where it can. */
static inline double extreme(const float *row, const float *blocks, int from, int to, int up)
{
    float m = up ? -INFINITY : INFINITY;
    int first = (from + BLOCK - 1) / BLOCK, last = to / BLOCK;
    if (first >= last) {
        for (int i = from; i < to; i++) m = further(row[i], m, up);
        return m;
    }
    for (int i = from; i < first * BLOCK; i++) m = further(row[i], m, up);
    for (int i = first; i < last; i++) m = further(blocks[i], m, up);
    for (int i = last * BLOCK; i < to; i++) m = further(row[i], m, up);
    return m;
}

/* The values each part allows. 0 when some part allows none. */
static int fit_values(Split *s)
{
    const Tables *t = s->t;
    int blocks = (t->nx + BLOCK - 1) / BLOCK;
    for (int f = 0; f < s->n_parts; f++) {
        s->parts[f].highest = s->parts[f].sample_highest = -INFINITY;
        s->parts[f].lowest = s->parts[f].sample_lowest = INFINITY;
    }
    for (int i = 0; i < s->n; i++) {
        const Run *u = &s->runs[i];
        Part *p = &s->parts[u->part];
        int64_t row = (int64_t)u->row * t->nx, block = (int64_t)u->row * blocks;
        p->highest = max2(extreme(t->hi + row, t->hi_block + block, u->from, u->to, 1), p->highest);
        p->lowest = min2(extreme(t->lo + row, t->lo_block + block, u->from, u->to, 0), p->lowest);
    }
    /* The tables are in single precision: allow for its rounding. */
    double limit = s->d->tol + 3e-4;
    for (int f = 0; f < s->n_parts; f++) {
        Part *p = &s->parts[f];
        for (int v = 0; v < t->n_values; v++)
            if (p->highest - t->values[v] <= limit && t->values[v] - p->lowest <= limit) p->fits |= 1u << v;
        if (!p->fits) return 0;
    }
    return 1;
}

/* Each part's counts, sums and extremes of samples, from the running sums. */
static void add_up_samples(Split *s)
{
    const Tables *t = s->t;
    int blocks = (t->nx + BLOCK - 1) / BLOCK;
    for (int i = 0; i < s->n; i++) {
        const Run *u = &s->runs[i];
        Part *p = &s->parts[u->part];
        int64_t row = (int64_t)u->row * t->nx, block = (int64_t)u->row * blocks;
        int64_t from = (int64_t)u->row * (t->nx + 1) + u->from, to = from + u->to - u->from;
        if (t->n[to] == t->n[from]) continue;
        p->n += t->n[to] - t->n[from];
        p->n_inside += t->n_inside[to] - t->n_inside[from];
        p->sum += t->sum[to] - t->sum[from];
        p->sample_highest =
            max2(extreme(t->sample_hi + row, t->sample_hi_block + block, u->from, u->to, 1), p->sample_highest);
        p->sample_lowest =
            min2(extreme(t->sample_lo + row, t->sample_lo_block + block, u->from, u->to, 0), p->sample_lowest);
        double *abs_sums = s->abs_sums + (int64_t)u->part * t->n_values;
        for (int v = 0; v < t->n_values; v++)
            if (p->fits >> v & 1) abs_sums[v] += t->abs_sum[v][to] - t->abs_sum[v][from];
    }
}

/* sums: bands the drawing can't do without, then the least it can have of the sum of |error|, the lowest
 * and highest sum of error, and the least worst error. */
static void bound_errors(const Split *s, double *sums)
{
    const Tables *t = s->t;
    uint32_t used = 0;
    double abs_sum = 0.0, low = 0.0, high = 0.0, worst = 0.0;
    for (int f = 0; f < s->n_parts; f++) {
        const Part *p = &s->parts[f];
        if (p->n_inside > 0 && !(p->fits & (p->fits - 1))) used |= p->fits;
    }
    for (int f = 0; f < s->n_parts; f++) {
        const Part *p = &s->parts[f];
        if (p->n == 0) continue;
        double part_abs = INFINITY, part_low = INFINITY, part_high = -INFINITY, part_worst = INFINITY;
        for (int v = 0; v < t->n_values; v++) {
            if (!(p->fits >> v & 1)) continue;
            double value = t->values[v], sum = value * p->n * t->n_times - p->sum;
            part_abs = min2(part_abs, s->abs_sums[(int64_t)f * t->n_values + v]);
            part_low = min2(part_low, sum);
            part_high = max2(part_high, sum);
            part_worst = min2(part_worst, max2(p->sample_highest - value, value - p->sample_lowest));
        }
        /* Points beyond the area's edge only: their band may be left out of the
         * drawing, and they with it. Counting them as no error is still a bound. */
        if (p->n_inside == 0 && p->fits & ~used) {
            part_abs = part_worst = 0.0;
            part_low = min2(part_low, 0.0);
            part_high = max2(part_high, 0.0);
        }
        abs_sum += part_abs;
        low += part_low;
        high += part_high;
        worst = max2(worst, part_worst);
    }
    sums[0] = __builtin_popcount(used);
    sums[1] = abs_sum;
    sums[2] = s->skipped ? -INFINITY : low;
    sums[3] = s->skipped ? INFINITY : high;
    sums[4] = worst;
}

static int crosses_none(const Drawing *d, double ax, double ay, double bx, double by)
{
    for (int i = 0; i < d->n; i++)
        for (int e = d->at[i]; e + 1 < d->at[i + 1]; e++) {
            const double *c = d->corners + 2 * e;
            if (meet(ax, ay, bx, by, c[0], c[1], c[2], c[3])) return 0;
        }
    return 1;
}

/* The values allowed at a place, from a grid point beside it with no line between. 0 when it can't tell. */
static uint32_t values_at(const Split *s, double x, double y)
{
    const Tables *t = s->t;
    int r0 = (int)floor((y - t->y0) / t->dy), c0 = (int)floor((x - t->x0) / t->dx);
    if (r0 < 0 || r0 + 1 >= t->ny || c0 < 0 || c0 + 1 >= t->nx) return 0;
    for (int k = 0; k < 4; k++) {
        int r = r0 + (k >> 1), c = c0 + (k & 1), in_zone = 0;
        for (int z = t->zone_at[r]; z < t->zone_at[r + 1]; z++) in_zone |= t->zone[z].from <= c && c < t->zone[z].to;
        if (!in_zone || (t->cut && t->cut[(int64_t)r * t->nx + c])) return 0;
    }
    for (int k = 0; k < 4; k++) {
        int r = r0 + (k >> 1), c = c0 + (k & 1);
        for (int i = s->row_at[r]; i < s->row_at[r + 1]; i++)
            if (s->runs[i].from <= c && c < s->runs[i].to &&
                crosses_none(s->d, x, y, t->x0 + c * t->dx, t->y0 + r * t->dy))
                return s->parts[s->runs[i].part].fits;
    }
    return 0;
}

/* Whether line `i` certainly separates two values: at one of its pairs of sides, no value is allowed at both. */
static int is_needed(const Split *s, int i)
{
    for (int k = s->d->side_at[i]; k + 1 < s->d->side_at[i + 1]; k += 2) {
        const double *side = s->d->sides + 2 * k;
        uint32_t left = values_at(s, side[0], side[1]), right = left ? values_at(s, side[2], side[3]) : 0;
        if (left && right && !(left & right)) return 1;
    }
    return 0;
}

/* Two points are only joined when the step between them crosses no line, so
 * each part lies in one face of the drawing. A part that no value fits
 * therefore proves that its face has none.
 *
 * 0 when some part fits no value, 1 with `sums` (see bound_errors) and
 * `needed` for each line, 2 when it can't tell. */
static int point_test(Args *a, const Tables *t, const Drawing *d, double *sums, int32_t *needed)
{
    Split s = {.t = t, .d = d};
    if (!cut_rows(a, &s) || !s.n || !join_rows(a, &s)) return 2;
    s.parts = zeroed(a, s.n_parts, sizeof *s.parts);
    s.abs_sums = zeroed(a, (int64_t)s.n_parts * t->n_values, sizeof *s.abs_sums);
    if (a->out_of_memory) return 2;
    if (!fit_values(&s)) return 0;
    if (!t->sample_hi) return 2;
    add_up_samples(&s);
    bound_errors(&s, sums);
    for (int i = 0; i < d->n; i++) needed[i] = is_needed(&s, i);
    return 1;
}

typedef struct {
    Tables tables;
    Args held; /* keeps the arrays alive */
} PointTables;

static const char TABLES_NAME[] = "areaqnh.point_tables";

static void free_tables(PyObject *capsule)
{
    PointTables *p = PyCapsule_GetPointer(capsule, TABLES_NAME);
    finish(&p->held, NULL);
    free(p);
}

/* The array called `name`; without it, NULL when `optional`. */
static const void *field(Args *a, PyObject *arrays, const char *name, char type, int64_t least, int optional)
{
    PyObject *given = a->failed ? NULL : PyDict_GetItemString(arrays, name);
    if (given && given != Py_None) return data_of(a, given, type, 0, least, NULL);
    require(a, optional, "an array is missing");
    return NULL;
}

static void take_tables(Args *a, Tables *t)
{
    t->ny = (int)take_int(a);
    t->nx = (int)take_int(a);
    t->n_times = (int)take_int(a);
    t->x0 = take_double(a);
    t->dx = take_double(a);
    t->y0 = take_double(a);
    t->dy = take_double(a);
    PyObject *arrays = take(a);
    if (arrays && !PyDict_Check(arrays)) fail(a, PyExc_TypeError, "arrays must be a dict");
    require(a, t->ny > 0 && t->nx > 0, "grid too small");

    int64_t n = (int64_t)t->ny * t->nx, sums = n + t->ny, blocks = (int64_t)t->ny * ((t->nx + BLOCK - 1) / BLOCK);
    t->zone_at = field(a, arrays, "zone_at", 'i', t->ny + 1, 0);
    int runs = a->failed ? 0 : t->zone_at[t->ny];
    t->zone = field(a, arrays, "zone", 'i', 2 * (int64_t)runs, 0);
    require(a, a->failed || offsets_fit_32(t->zone_at, t->ny, runs, 0), "the zone's runs are out of order");
    for (int i = 0; !a->failed && i < runs; i++)
        require(a, t->zone[i].from >= 0 && t->zone[i].to <= t->nx, "the zone's runs don't fit the grid");
    t->cut = field(a, arrays, "cut", 'B', n, 1);
    t->hi = field(a, arrays, "hi", 'f', n, 0);
    t->hi_block = field(a, arrays, "hi_b", 'f', blocks, 0);
    t->lo = field(a, arrays, "lo", 'f', n, 0);
    t->lo_block = field(a, arrays, "lo_b", 'f', blocks, 0);
    t->n = field(a, arrays, "n", 'i', sums, 0);
    t->n_inside = field(a, arrays, "n_in", 'i', sums, 0);
    t->values = field(a, arrays, "values", 'd', 0, 0);
    int64_t n_values = a->failed ? 0 : a->arrays[a->n_arrays - 1].len / (int64_t)sizeof(double);
    require(a, n_values <= MAX_VALUES, "too many values");
    t->n_values = (int)n_values;

    t->sample_hi = field(a, arrays, "shi", 'f', n, 1);
    if (!t->sample_hi) return;
    t->sample_hi_block = field(a, arrays, "shi_b", 'f', blocks, 0);
    t->sample_lo = field(a, arrays, "slo", 'f', n, 0);
    t->sample_lo_block = field(a, arrays, "slo_b", 'f', blocks, 0);
    t->sum = field(a, arrays, "q_sum", 'd', sums, 0);
    PyObject *abs_sums = a->failed ? NULL : PyDict_GetItemString(arrays, "abs_sum");
    int is_list = abs_sums && (PyList_Check(abs_sums) || PyTuple_Check(abs_sums));
    require(a, is_list && PySequence_Fast_GET_SIZE(abs_sums) == n_values,
            "abs_sum must be a list of one array per value");
    for (int v = 0; !a->failed && v < t->n_values; v++)
        t->abs_sum[v] = data_of(a, PySequence_Fast_GET_ITEM(abs_sums, v), 'd', 0, sums, NULL);
}

/* `arrays` holds the tables of one area and period (see Tables) under the names used above: zone and
 * zone_at, cut, hi, lo and their blocks hi_b and lo_b, n, n_in and values; and, when a bound is wanted,
 * shi, slo, shi_b, slo_b, q_sum and abs_sum, a list of one array per value. */
static PyObject *py_point_tables(PyObject *Py_UNUSED(self), PyObject *const *args, Py_ssize_t n)
{
    PointTables *p = calloc(1, sizeof *p);
    if (!p) return PyErr_NoMemory();
    start(&p->held, args, n);
    take_tables(&p->held, &p->tables);
    PyObject *capsule = ready(&p->held) ? PyCapsule_New(p, TABLES_NAME, free_tables) : NULL;
    if (!capsule) {
        finish(&p->held, NULL);
        free(p);
    }
    return capsule;
}

KERNEL(point_test)
{
    PyObject *capsule = take(a);
    const PointTables *p = capsule ? PyCapsule_GetPointer(capsule, TABLES_NAME) : NULL;
    if (!p) a->failed = 1;
    Drawing d;
    int64_t n_corners, n_sides, n_lines;
    d.corners = take_all(a, 'd', &n_corners);
    PyObject *at = take(a);
    d.ring = take_all(a, 'i', &n_lines);
    d.at = data_of(a, at, 'i', 0, n_lines + 1, NULL);
    d.sides = take_all(a, 'd', &n_sides);
    d.side_at = take_in(a, 'i', n_lines + 1);
    d.tol = take_double(a);
    double *sums = take_out(a, 'd', 5);
    int32_t *needed = take_out(a, 'i', n_lines);
    d.n = (int)n_lines;
    require(a, n_lines <= MAX_LINES, "too many lines");
    require(a, a->failed || offsets_fit_32(d.at, n_lines, n_corners / 2, 2), "lines don't fit their corners");
    require(a, a->failed || offsets_fit_32(d.side_at, n_lines, n_sides / 2, 0), "lines don't fit their sides");
    int status = 2;
    RUN(a, status = point_test(a, &p->tables, &d, sums, needed));
    return PyLong_FromLong(status);
}

/* ---- strips (strips/) ---------------------------------------------------- */

/* Candidate centres of circles, to be scored by the rings of points round them. */
typedef struct {
    int64_t n_centres;
    const double *cx, *cy;
    Points points;
    const double *hi, *lo;
    double most; /* a ring or strip spanning more than this is too wide for one value */
    double ring_km;
    int64_t *too_wide, *strips;
    double *widest;
} Centres;

/* The ring each point is in round centre `i`, with circles.py's kilometres per degree; how many rings. */
static int32_t rings_round(const Centres *c, int64_t i, int32_t *ring_of)
{
    double cos_lat = max2(cos(c->cy[i] * (3.14159265358979323846 / 180.0)), 0.05), lat_per_km = 1.0 / 111.195;
    double per_ring = 1.0 / c->ring_km;
    double x_scale = (1.0 / (lat_per_km / cos_lat)) * per_ring, y_scale = (1.0 / lat_per_km) * per_ring;
    int32_t furthest = 0;
    for (int64_t k = 0; k < c->points.n; k++) {
        ring_of[k] = (int32_t)hypot((c->points.x[k] - c->cx[i]) * x_scale, (c->points.y[k] - c->cy[i]) * y_scale);
        if (ring_of[k] > furthest) furthest = ring_of[k];
    }
    return furthest + 1;
}

static void centre_scores(Args *a, const Centres *c)
{
    int32_t *ring_of = scratch(a, c->points.n, sizeof *ring_of);
    for (int64_t i = 0; ring_of && i < c->n_centres; i++) {
        int32_t n = rings_round(c, i, ring_of);
        double *hi = scratch(a, n, sizeof *hi), *lo = scratch(a, n, sizeof *lo);
        if (!hi || !lo) return;
        for (int32_t k = 0; k < n; k++) {
            hi[k] = -INFINITY;
            lo[k] = INFINITY;
        }
        for (int64_t k = 0; k < c->points.n; k++) {
            hi[ring_of[k]] = max2(c->hi[k], hi[ring_of[k]]);
            lo[ring_of[k]] = min2(c->lo[k], lo[ring_of[k]]);
        }
        double highest = -INFINITY, lowest = INFINITY;
        c->too_wide[i] = 0;
        c->strips[i] = 1;
        c->widest[i] = -INFINITY;
        for (int32_t k = 0; k < n; k++) {
            if (isfinite(hi[k])) {
                c->too_wide[i] += hi[k] - lo[k] > c->most;
                c->widest[i] = max2(hi[k] - lo[k], c->widest[i]);
            }
            highest = max2(hi[k], highest);
            lowest = min2(lo[k], lowest);
            if (highest - lowest > c->most) {
                c->strips[i]++;
                highest = hi[k];
                lowest = lo[k];
            }
        }
    }
}

KERNEL(centre_scores)
{
    Centres c;
    c.cx = take_all(a, 'd', &c.n_centres);
    c.cy = take_in(a, 'd', c.n_centres);
    c.points = take_points(a);
    c.hi = take_in(a, 'd', c.points.n);
    c.lo = take_in(a, 'd', c.points.n);
    c.most = take_double(a);
    c.ring_km = take_double(a);
    c.too_wide = take_out(a, 'q', c.n_centres);
    c.strips = take_out(a, 'q', c.n_centres);
    c.widest = take_out(a, 'd', c.n_centres);
    RUN(a, centre_scores(a, &c));
    Py_RETURN_NONE;
}

/* Slabs across an area: the places between consecutive, evenly spaced levels of `at`. */
typedef struct {
    int64_t n_points, n_rows, n_slabs;
    const double *at, *hi, *lo, *mid;
    const int64_t *depth; /* the row of each point; NULL when all are in the first */
    double first, width, margin;
    double *highest, *lowest, *count, *total; /* [row][slab] */
} Slabs;

static inline int64_t slab_of(const Slabs *s, double at)
{
    return min_int(max_int((int64_t)floor((at - s->first) / s->width) + 1, 0), s->n_slabs - 1);
}

/* A point counts for the extremes of every slab within `margin` of it. */
static void slab_stats(const Slabs *s)
{
    for (int64_t i = 0; i < s->n_rows * s->n_slabs; i++) {
        s->highest[i] = -INFINITY;
        s->lowest[i] = INFINITY;
        s->count[i] = s->total[i] = 0.0;
    }
    for (int64_t i = 0; i < s->n_points; i++) {
        int64_t row = s->depth ? s->depth[i] * s->n_slabs : 0, last = row + slab_of(s, s->at[i] + s->margin);
        for (int64_t k = row + slab_of(s, s->at[i] - s->margin); k <= last; k++) {
            s->highest[k] = max2(s->hi[i], s->highest[k]);
            s->lowest[k] = min2(s->lo[i], s->lowest[k]);
        }
        int64_t k = row + slab_of(s, s->at[i]);
        s->count[k] += 1.0;
        s->total[k] += s->mid[i];
    }
}

KERNEL(slab_stats)
{
    Slabs s;
    int64_t shape[3];
    s.at = take_all(a, 'd', &s.n_points);
    s.hi = take_in(a, 'd', s.n_points);
    s.lo = take_in(a, 'd', s.n_points);
    s.mid = take_in(a, 'd', s.n_points);
    s.depth = take_optional(a, 'q', s.n_points);
    s.first = take_double(a);
    s.width = take_double(a);
    s.margin = take_double(a);
    double *out = take_shaped(a, 'd', 1, 3, shape);
    s.n_rows = shape[1];
    s.n_slabs = shape[2];
    require(a, shape[0] == 4 && s.n_rows > 0 && s.n_slabs > 0, "array of the wrong shape");
    require(a, a->failed || !s.depth || indices_below(s.depth, s.n_points, s.n_rows), "depth out of range");
    if (!a->failed) {
        s.highest = out;
        s.lowest = s.highest + s.n_rows * s.n_slabs;
        s.count = s.lowest + s.n_rows * s.n_slabs;
        s.total = s.count + s.n_rows * s.n_slabs;
    }
    RUN(a, slab_stats(&s));
    Py_RETURN_NONE;
}

/* The problem of strips/planning.py's _strip_table: slabs to cover with strips of one value each. */
typedef struct {
    int64_t n_slabs, n_values, n_moves;
    const double *highest, *lowest, *count, *total; /* by slab */
    const double *from_value, *to_value;            /* what the neighbouring areas allow */
    double tol;
    const int32_t *moves; /* steps from a strip's value index to that of the strip before it */
    double first_value, n_all, value_cost;
    int64_t block_from, block_to; /* no strip may end inside these slabs, and the one that holds them */
    const double *block_cost;     /* costs this much more, by value; NULL for no block */
    double *cost;                 /* [slabs covered][value of the last strip] */
    int64_t *start;               /* the slab it starts at */
} Strips;

/* The best last strip for the first `end` slabs. `before[i][v]`: least cost of the first i when the next strip has
 * value v. The last strip is slabs i..end-1: what it allows only shrinks as i falls. */
static void last_strip(const Strips *s, int64_t end, const double *before, const double *count, const double *total)
{
    double *cost = s->cost + end * s->n_values;
    int64_t *start = s->start + end * s->n_values, first = -1;
    double highest = -INFINITY, lowest = INFINITY, from = -INFINITY, to = INFINITY;
    double last_value = s->first_value + (double)s->n_values - 1;
    for (int64_t i = end - 1; i >= 0; i--) {
        highest = max2(s->highest[i], highest);
        lowest = min2(s->lowest[i], lowest);
        from = max2(s->from_value[i], from);
        to = min2(s->to_value[i], to);
        double least = max2(from, ceil(highest - s->tol - 1e-9)), most = min2(to, floor(lowest + s->tol + 1e-9));
        if (!(least <= most)) break;
        first = i;
        double n = count[end] - count[i];
        double mean = n > 0 ? (total[end] - total[i]) / max2(n, 1.0) : 0.0;
        double per_hpa = s->value_cost * (n / s->n_all);
        int holds_block = s->block_cost && end > s->block_to && i <= s->block_from;
        int64_t v = least <= s->first_value ? 0 : (int64_t)(least - s->first_value);
        int64_t last = most >= last_value ? s->n_values - 1 : (int64_t)(most - s->first_value);
        for (; v <= last; v++) {
            double c = before[i * s->n_values + v] + 1.0 + per_hpa * fabs(s->first_value + (double)v - mean);
            if (holds_block) c += s->block_cost[v];
            if (c <= cost[v] && c < INFINITY) { /* of equal costs the lowest i, as argmin gives */
                cost[v] = c;
                start[v] = i;
            }
        }
    }
    for (int64_t v = 0; v < s->n_values && first >= 0; v++)
        if (start[v] < 0) start[v] = first;
}

static void strip_table(Args *a, const Strips *s)
{
    int64_t n_values = s->n_values, size = (s->n_slabs + 1) * n_values;
    double *before = scratch(a, size, sizeof *before);
    double *count = scratch(a, s->n_slabs + 1, sizeof *count), *total = scratch(a, s->n_slabs + 1, sizeof *total);
    if (!before || !count || !total) return;
    count[0] = total[0] = 0.0;
    for (int64_t i = 0; i < s->n_slabs; i++) {
        count[i + 1] = count[i] + s->count[i];
        total[i + 1] = total[i] + s->total[i];
    }
    for (int64_t i = 0; i < size; i++) {
        before[i] = i < n_values ? 0.0 : INFINITY;
        s->cost[i] = INFINITY;
        s->start[i] = -1;
    }
    for (int64_t end = 1; end <= s->n_slabs; end++) {
        if (s->block_cost && s->block_from < end && end <= s->block_to) continue;
        last_strip(s, end, before, count, total);
        const double *cost = s->cost + end * n_values;
        for (int64_t k = 0; k < s->n_moves; k++)
            for (int64_t v = 0; v < n_values; v++) {
                int64_t u = v + s->moves[k];
                if (u >= 0 && u < n_values) before[end * n_values + v] = min2(cost[u], before[end * n_values + v]);
            }
    }
}

KERNEL(strip_table)
{
    Strips s;
    int64_t shape[2];
    s.highest = take_all(a, 'd', &s.n_slabs);
    s.lowest = take_in(a, 'd', s.n_slabs);
    s.count = take_in(a, 'd', s.n_slabs);
    s.total = take_in(a, 'd', s.n_slabs);
    s.from_value = take_in(a, 'd', s.n_slabs);
    s.to_value = take_in(a, 'd', s.n_slabs);
    s.tol = take_double(a);
    s.moves = take_all(a, 'i', &s.n_moves);
    s.first_value = take_double(a);
    s.n_all = take_double(a);
    s.value_cost = take_double(a);
    s.block_from = take_int(a);
    s.block_to = take_int(a);
    int64_t n_block_cost = 0;
    PyObject *block_cost = take(a);
    s.block_cost = block_cost == Py_None ? NULL : data_of(a, block_cost, 'd', 0, 0, &n_block_cost);
    s.cost = take_shaped(a, 'd', 1, 2, shape);
    s.n_values = shape[1];
    s.start = take_out(a, 'q', shape[0] * shape[1]);
    require(a, shape[0] == s.n_slabs + 1, "array of the wrong shape");
    require(a, !s.block_cost || n_block_cost >= s.n_values, "array too small");
    RUN(a, strip_table(a, &s));
    Py_RETURN_NONE;
}

/* ---- the module ---------------------------------------------------------- */

#define METHOD(name)                                                                                                   \
    {                                                                                                                  \
        #name, (PyCFunction)(void (*)(void))py_##name, METH_FASTCALL, NULL                                             \
    }

static PyMethodDef methods[] = {
    METHOD(any_point_near),   METHOD(band_error_sums), METHOD(bilinear),          METHOD(bin_value_costs),
    METHOD(cells_in_polygon), METHOD(cells_near),      METHOD(centre_scores),     METHOD(cheapest_bandings),
    METHOD(circle_chain),     METHOD(components),      METHOD(distance_to),       METHOD(drawing_can_hold),
    METHOD(edge_beyond),      METHOD(edge_worst),      METHOD(fold_strays),       METHOD(low_centres),
    METHOD(point_tables),     METHOD(point_test),      METHOD(points_in_polygon), METHOD(polygon_mask),
    METHOD(refine),           METHOD(slab_stats),      METHOD(strip_table),       {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_kernels", NULL, -1, methods, NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__kernels(void)
{
    PyObject *m = PyModule_Create(&module);
    if (m && PyModule_AddStringConstant(m, "SOURCE_SHA256", SOURCE_SHA256) < 0) Py_CLEAR(m);
    return m;
}
