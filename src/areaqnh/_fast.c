/*
 * Fast C99 + OpenMP kernels for areaqnh.
 *
 * Uses only the standard CPython Buffer Protocol (no NumPy C-API headers
 * required at build time) and releases the GIL around every compute loop
 * so ThreadPoolExecutor and OpenMP scale cleanly across CPU cores.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static int get_buf(PyObject *obj, Py_buffer *view, int writable) {
    int flags = PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : PyBUF_SIMPLE);
    if (PyObject_GetBuffer(obj, view, flags) != 0) {
        return -1;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * 1. Exact 8-neighbour chamfer distance (bit-for-bit identical to full sweeps)
 * ------------------------------------------------------------------------- */
static PyObject *py_chamfer_distance(PyObject *self, PyObject *args) {
    PyObject *mask_obj, *out_obj;
    Py_ssize_t h, w;
    double sx, sy;
    if (!PyArg_ParseTuple(args, "OnnddO", &mask_obj, &h, &w, &sx, &sy, &out_obj))
        return NULL;

    Py_buffer mask_buf, out_buf;
    if (get_buf(mask_obj, &mask_buf, 0) < 0) return NULL;
    if (get_buf(out_obj, &out_buf, 1) < 0) {
        PyBuffer_Release(&mask_buf);
        return NULL;
    }

    Py_ssize_t n = h * w;
    if (mask_buf.len < n || out_buf.len < n * (Py_ssize_t)sizeof(double)) {
        PyBuffer_Release(&mask_buf);
        PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "buffer too small");
        return NULL;
    }

    const uint8_t *mask = (const uint8_t *)mask_buf.buf;
    double *d = (double *)out_buf.buf;

    Py_BEGIN_ALLOW_THREADS
    double diag = hypot(sx, sy);
    int any = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        if (mask[i]) {
            d[i] = 0.0;
            any = 1;
        } else {
            d[i] = INFINITY;
        }
    }
    if (any) {
        for (;;) {
            int changed = 0;
            for (Py_ssize_t y = 0; y < h; y++) {
                double *row = d + y * w;
                const double *prev = y > 0 ? d + (y - 1) * w : NULL;
                for (Py_ssize_t x = 0; x < w; x++) {
                    double v = row[x];
                    if (x > 0) {
                        double c = row[x - 1] + sx;
                        if (c < v) v = c;
                    }
                    if (prev) {
                        double c = prev[x] + sy;
                        if (c < v) v = c;
                        if (x > 0) {
                            c = prev[x - 1] + diag;
                            if (c < v) v = c;
                        }
                        if (x + 1 < w) {
                            c = prev[x + 1] + diag;
                            if (c < v) v = c;
                        }
                    }
                    if (v < row[x]) {
                        row[x] = v;
                        changed = 1;
                    }
                }
            }
            for (Py_ssize_t y = h - 1; y >= 0; y--) {
                double *row = d + y * w;
                const double *next = y + 1 < h ? d + (y + 1) * w : NULL;
                for (Py_ssize_t x = w - 1; x >= 0; x--) {
                    double v = row[x];
                    if (x + 1 < w) {
                        double c = row[x + 1] + sx;
                        if (c < v) v = c;
                    }
                    if (next) {
                        double c = next[x] + sy;
                        if (c < v) v = c;
                        if (x + 1 < w) {
                            c = next[x + 1] + diag;
                            if (c < v) v = c;
                        }
                        if (x > 0) {
                            c = next[x - 1] + diag;
                            if (c < v) v = c;
                        }
                    }
                    if (v < row[x]) {
                        row[x] = v;
                        changed = 1;
                    }
                }
            }
            if (!changed) break;
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&mask_buf);
    PyBuffer_Release(&out_buf);
    Py_RETURN_NONE;
}

/* -------------------------------------------------------------------------
 * 2. 4-neighbour connected components (id = smallest flat index, -1 for < 0)
 * ------------------------------------------------------------------------- */
static inline int64_t uf_find(int64_t *par, int64_t x) {
    int64_t r = x;
    while (par[r] != r) r = par[r];
    while (par[x] != r) {
        int64_t nxt = par[x];
        par[x] = r;
        x = nxt;
    }
    return r;
}

static inline void uf_union_min(int64_t *par, int64_t a, int64_t b) {
    int64_t ra = uf_find(par, a);
    int64_t rb = uf_find(par, b);
    if (ra < rb) par[rb] = ra;
    else if (rb < ra) par[ra] = rb;
}

static PyObject *py_connected_components(PyObject *self, PyObject *args) {
    PyObject *lab_obj, *out_obj;
    Py_ssize_t h, w;
    if (!PyArg_ParseTuple(args, "OnnO", &lab_obj, &h, &w, &out_obj))
        return NULL;

    Py_buffer lab_buf, out_buf;
    if (get_buf(lab_obj, &lab_buf, 0) < 0) return NULL;
    if (get_buf(out_obj, &out_buf, 1) < 0) {
        PyBuffer_Release(&lab_buf);
        return NULL;
    }

    Py_ssize_t n = h * w;
    const int64_t *lab = (const int64_t *)lab_buf.buf;
    int64_t *par = (int64_t *)out_buf.buf;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t y = 0; y < h; y++) {
        Py_ssize_t row = y * w;
        for (Py_ssize_t x = 0; x < w; x++) {
            Py_ssize_t idx = row + x;
            int64_t lv = lab[idx];
            if (lv < 0) {
                par[idx] = -1;
                continue;
            }
            par[idx] = (int64_t)idx;
            if (x > 0 && lab[idx - 1] == lv) {
                uf_union_min(par, idx - 1, idx);
            }
            if (y > 0 && lab[idx - w] == lv) {
                uf_union_min(par, idx - w, idx);
            }
        }
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        if (par[i] >= 0) {
            par[i] = par[par[i]];
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&lab_buf);
    PyBuffer_Release(&out_buf);
    Py_RETURN_NONE;
}

/* -------------------------------------------------------------------------
 * 3. bin_value_costs: exact O(n_cells * nt + nb * nv) single-pass accumulator
 * ------------------------------------------------------------------------- */
static PyObject *py_bin_value_costs(PyObject *self, PyObject *args) {
    PyObject *samples_obj, *inv_obj, *out_obj;
    Py_ssize_t n_cells, nt, nb, nv;
    long long vmin_ll;
    if (!PyArg_ParseTuple(args, "OOnnnLnO", &samples_obj, &inv_obj, &n_cells, &nt, &nb, &vmin_ll, &nv, &out_obj))
        return NULL;

    Py_buffer s_buf, inv_buf, out_buf;
    if (get_buf(samples_obj, &s_buf, 0) < 0) return NULL;
    if (get_buf(inv_obj, &inv_buf, 0) < 0) {
        PyBuffer_Release(&s_buf);
        return NULL;
    }
    if (get_buf(out_obj, &out_buf, 1) < 0) {
        PyBuffer_Release(&s_buf);
        PyBuffer_Release(&inv_buf);
        return NULL;
    }

    const double *samples = (const double *)s_buf.buf;
    const int64_t *inv = (const int64_t *)inv_buf.buf;
    double *out = (double *)out_buf.buf;
    double vmin = (double)vmin_ll;

    size_t sz = (size_t)nb * (size_t)nv;
    double *cnt = (double *)calloc(sz > 0 ? sz : 1, sizeof(double));
    double *tot = (double *)calloc(sz > 0 ? sz : 1, sizeof(double));
    double *n_all = (double *)calloc(nb > 0 ? (size_t)nb : 1, sizeof(double));
    double *s_all = (double *)calloc(nb > 0 ? (size_t)nb : 1, sizeof(double));
    double *n_over = (double *)calloc(nb > 0 ? (size_t)nb : 1, sizeof(double));
    double *s_over = (double *)calloc(nb > 0 ? (size_t)nb : 1, sizeof(double));
    if (!cnt || !tot || !n_all || !s_all || !n_over || !s_over) {
        free(cnt); free(tot); free(n_all); free(s_all); free(n_over); free(s_over);
        PyBuffer_Release(&s_buf); PyBuffer_Release(&inv_buf); PyBuffer_Release(&out_buf);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n_cells; i++) {
        Py_ssize_t b = (Py_ssize_t)inv[i];
        const double *row = samples + i * nt;
        double *cb = cnt + b * nv;
        double *tb = tot + b * nv;
        double na = 0.0, sa = 0.0, no = 0.0, so = 0.0;
        for (Py_ssize_t t = 0; t < nt; t++) {
            double q = row[t] - vmin;
            na += 1.0;
            sa += q;
            long long k = (long long)floor(q);
            if (k >= 0) {
                if (k < nv) {
                    cb[k] += 1.0;
                    tb[k] += q;
                } else {
                    no += 1.0;
                    so += q;
                }
            }
        }
        n_all[b] += na;
        s_all[b] += sa;
        n_over[b] += no;
        s_over[b] += so;
    }
    double inv_nt = 1.0 / (double)nt;
    for (Py_ssize_t b = 0; b < nb; b++) {
        const double *cb = cnt + b * nv;
        const double *tb = tot + b * nv;
        double *ob = out + b * nv;
        double na = n_all[b], sa = s_all[b];
        double nge = n_over[b], sge = s_over[b];
        for (Py_ssize_t j = nv - 1; j >= 0; j--) {
            nge += cb[j];
            sge += tb[j];
            double jd = (double)j;
            double above = sge - jd * nge;
            double below = jd * (na - nge) - (sa - sge);
            ob[j] = (above + below) * inv_nt;
        }
    }
    Py_END_ALLOW_THREADS

    free(cnt); free(tot); free(n_all); free(s_all); free(n_over); free(s_over);
    PyBuffer_Release(&s_buf); PyBuffer_Release(&inv_buf); PyBuffer_Release(&out_buf);
    Py_RETURN_NONE;
}

/* -------------------------------------------------------------------------
 * 4. banding_dp: exact C99 DP for bands.banding_options
 * ------------------------------------------------------------------------- */
static PyObject *py_banding_dp(PyObject *self, PyObject *args) {
    PyObject *bhi_obj, *blo_obj, *pref_obj;
    Py_ssize_t nb, nv;
    double tol;
    int max_diff, extra;
    long long vmin_ll;
    if (!PyArg_ParseTuple(args, "OOOnndLii",
                          &bhi_obj, &blo_obj, &pref_obj, &nb, &nv,
                          &tol, &vmin_ll, &max_diff, &extra))
        return NULL;

    Py_buffer bhi_buf, blo_buf, pref_buf;
    if (get_buf(bhi_obj, &bhi_buf, 0) < 0) return NULL;
    if (get_buf(blo_obj, &blo_buf, 0) < 0) { PyBuffer_Release(&bhi_buf); return NULL; }
    if (get_buf(pref_obj, &pref_buf, 0) < 0) {
        PyBuffer_Release(&bhi_buf); PyBuffer_Release(&blo_buf); return NULL;
    }

    const double *bin_hi = (const double *)bhi_buf.buf;
    const double *bin_lo = (const double *)blo_buf.buf;
    const double *prefix = (const double *)pref_buf.buf;
    const double TIE = 1e-9;

    /* Precompute feasible run end and [j0, j1) per (s, e) */
    Py_ssize_t *run_n = (Py_ssize_t *)calloc((size_t)nb, sizeof(Py_ssize_t));
    size_t max_pairs = 0;
    for (Py_ssize_t s = 0; s < nb; s++) {
        double bh = -INFINITY, bl = INFINITY;
        Py_ssize_t cnt = 0;
        for (Py_ssize_t e = s; e < nb; e++) {
            if (bin_hi[e] > bh) bh = bin_hi[e];
            if (bin_lo[e] < bl) bl = bin_lo[e];
            long long lo = (long long)ceil(bh - tol - 1e-9);
            long long hi = (long long)floor(bl + tol + 1e-9);
            if (lo > hi) break;
            cnt++;
        }
        run_n[s] = cnt;
        max_pairs += (size_t)cnt;
    }

    Py_ssize_t *run_off = (Py_ssize_t *)malloc(((size_t)nb + 1) * sizeof(Py_ssize_t));
    int *run_j0 = (int *)malloc((max_pairs > 0 ? max_pairs : 1) * sizeof(int));
    int *run_j1 = (int *)malloc((max_pairs > 0 ? max_pairs : 1) * sizeof(int));
    if (!run_n || !run_off || !run_j0 || !run_j1) {
        free(run_n); free(run_off); free(run_j0); free(run_j1);
        PyBuffer_Release(&bhi_buf); PyBuffer_Release(&blo_buf); PyBuffer_Release(&pref_buf);
        return PyErr_NoMemory();
    }

    Py_ssize_t pos = 0;
    for (Py_ssize_t s = 0; s < nb; s++) {
        run_off[s] = pos;
        double bh = -INFINITY, bl = INFINITY;
        for (Py_ssize_t d = 0; d < run_n[s]; d++) {
            if (bin_hi[s + d] > bh) bh = bin_hi[s + d];
            if (bin_lo[s + d] < bl) bl = bin_lo[s + d];
            long long lo = (long long)ceil(bh - tol - 1e-9) - vmin_ll;
            long long hi = (long long)floor(bl + tol + 1e-9) - vmin_ll;
            if (lo < 0) lo = 0;
            if (hi >= nv) hi = nv - 1;
            run_j0[pos] = (int)lo;
            run_j1[pos] = (int)hi;
            pos++;
        }
    }
    run_off[nb] = pos;

    size_t layer_sz = (size_t)(nb + 1) * (size_t)nv;
    double *prev = (double *)malloc(layer_sz * sizeof(double));
    double *cur = (double *)malloc(layer_sz * sizeof(double));
    double *pv_all = (double *)malloc(layer_sz * sizeof(double));
    int *pj_all = (int *)malloc(layer_sz * sizeof(int));
    uint8_t *live = (uint8_t *)malloc((size_t)(nb + 1));

    /* Store parent tables for each layer dynamically */
    Py_ssize_t cap_layers = 8;
    int **par_s_layers = (int **)malloc((size_t)cap_layers * sizeof(int *));
    int **par_j_layers = (int **)malloc((size_t)cap_layers * sizeof(int *));
    Py_ssize_t n_layers = 0;

    int *found_k = (int *)malloc((size_t)(extra + 2) * sizeof(int));
    int *found_j = (int *)malloc((size_t)(extra + 2) * sizeof(int));
    double *found_tot = (double *)malloc((size_t)(extra + 2) * sizeof(double));
    int n_found = 0;
    int kmin = -1;
    int oom = 0;

    if (!prev || !cur || !pv_all || !pj_all || !live || !par_s_layers || !par_j_layers || !found_k || !found_j || !found_tot) {
        oom = 1;
    }

    Py_BEGIN_ALLOW_THREADS
    for (int k = 1; !oom && k <= nb; k++) {
        if (n_layers >= cap_layers) {
            cap_layers *= 2;
            int **ns = (int **)realloc(par_s_layers, (size_t)cap_layers * sizeof(int *));
            int **nj = (int **)realloc(par_j_layers, (size_t)cap_layers * sizeof(int *));
            if (!ns || !nj) {
                if (ns) par_s_layers = ns;
                if (nj) par_j_layers = nj;
                oom = 1;
                break;
            }
            par_s_layers = ns;
            par_j_layers = nj;
        }
        int *par_s = (int *)malloc(layer_sz * sizeof(int));
        int *par_j = (int *)malloc(layer_sz * sizeof(int));
        if (!par_s || !par_j) {
            free(par_s); free(par_j);
            oom = 1;
            break;
        }
        par_s_layers[n_layers] = par_s;
        par_j_layers[n_layers] = par_j;
        n_layers++;

        for (size_t i = 0; i < layer_sz; i++) {
            cur[i] = INFINITY;
            par_s[i] = -1;
            par_j[i] = -1;
        }

        if (k == 1) {
            Py_ssize_t rn = run_n[0];
            Py_ssize_t off = run_off[0];
            const double *p0 = prefix;
            for (Py_ssize_t d = 0; d < rn; d++) {
                Py_ssize_t e = d + 1;
                int j0 = run_j0[off + d], j1 = run_j1[off + d];
                const double *pe = prefix + e * nv;
                double *ce = cur + e * nv;
                int *pse = par_s + e * nv;
                for (int j = j0; j <= j1; j++) {
                    ce[j] = pe[j] - p0[j];
                    pse[j] = 0;
                }
            }
        } else {
            /* Best predecessor within max_diff (first-min within TIE) */
            for (Py_ssize_t s = 0; s < nb; s++) {
                const double *prow = prev + s * nv;
                int has_fin = 0;
                for (Py_ssize_t j = 0; j < nv; j++) {
                    if (isfinite(prow[j])) { has_fin = 1; break; }
                }
                live[s] = (uint8_t)has_fin;
                if (!has_fin) continue;
                double *pv = pv_all + s * nv;
                int *pj = pj_all + s * nv;
                for (Py_ssize_t j = 0; j < nv; j++) {
                    Py_ssize_t lo = j - max_diff; if (lo < 0) lo = 0;
                    Py_ssize_t hi = j + max_diff; if (hi >= nv) hi = nv - 1;
                    double m = INFINITY;
                    for (Py_ssize_t q = lo; q <= hi; q++) {
                        if (prow[q] < m) m = prow[q];
                    }
                    if (!isfinite(m)) {
                        pv[j] = INFINITY;
                        pj[j] = (int)lo;
                    } else {
                        double lim = m + TIE;
                        for (Py_ssize_t q = lo; q <= hi; q++) {
                            if (prow[q] <= lim) {
                                pv[j] = prow[q];
                                pj[j] = (int)q;
                                break;
                            }
                        }
                    }
                }
            }

            for (Py_ssize_t s = 0; s < nb; s++) {
                if (!live[s]) continue;
                Py_ssize_t rn = run_n[s];
                if (!rn) continue;
                Py_ssize_t off = run_off[s];
                const double *pv = pv_all + s * nv;
                const int *pj = pj_all + s * nv;
                const double *ps = prefix + s * nv;
                for (Py_ssize_t d = 0; d < rn; d++) {
                    Py_ssize_t e = s + d + 1;
                    int j0 = run_j0[off + d], j1 = run_j1[off + d];
                    const double *pe = prefix + e * nv;
                    double *ce = cur + e * nv;
                    int *pse = par_s + e * nv;
                    int *pje = par_j + e * nv;
                    for (int j = j0; j <= j1; j++) {
                        double tot = pv[j] + (pe[j] - ps[j]);
                        if (tot < ce[j] - TIE) {
                            ce[j] = tot;
                            pse[j] = (int)s;
                            pje[j] = pj[j];
                        }
                    }
                }
            }
        }

        /* Check if cur[nb] has any finite entry */
        const double *last = cur + nb * nv;
        double m = INFINITY;
        for (Py_ssize_t j = 0; j < nv; j++) {
            if (last[j] < m) m = last[j];
        }
        if (isfinite(m)) {
            double lim = m + TIE;
            int best_j = 0;
            for (Py_ssize_t j = 0; j < nv; j++) {
                if (last[j] <= lim) { best_j = (int)j; break; }
            }
            found_k[n_found] = k;
            found_j[n_found] = best_j;
            found_tot[n_found] = last[best_j];
            n_found++;
            if (kmin < 0) kmin = k;
        }
        if (kmin >= 0 && k >= kmin + extra) break;

        int any_fin = 0;
        for (size_t i = 0; i < layer_sz; i++) {
            if (isfinite(cur[i])) { any_fin = 1; break; }
        }
        if (!any_fin) break;

        double *tmp = prev; prev = cur; cur = tmp;
    }
    Py_END_ALLOW_THREADS

    PyObject *result = NULL;
    if (oom) {
        PyErr_NoMemory();
    } else if (kmin < 0) {
        Py_INCREF(Py_None);
        result = Py_None;
    } else {
        /* Backtrack each found k into a dict {k: (total, [(s, e, j), ...])} */
        result = PyDict_New();
        if (result) {
            for (int f = 0; f < n_found; f++) {
                int k = found_k[f];
                int j = found_j[f];
                int e = (int)nb;
                PyObject *segs = PyList_New(k);
                if (!segs) { Py_DECREF(result); result = NULL; break; }
                for (int layer = k - 1; layer >= 0; layer--) {
                    int s = par_s_layers[layer][(size_t)e * (size_t)nv + (size_t)j];
                    int pj = par_j_layers[layer][(size_t)e * (size_t)nv + (size_t)j];
                    PyObject *tup = Py_BuildValue("(iii)", s, e, j);
                    if (!tup) { Py_DECREF(segs); Py_DECREF(result); result = NULL; break; }
                    PyList_SET_ITEM(segs, layer, tup);
                    e = s;
                    j = pj;
                }
                if (!result) break;
                PyObject *val = Py_BuildValue("(dO)", found_tot[f], segs);
                Py_DECREF(segs);
                PyObject *key = PyLong_FromLong(k);
                if (!val || !key || PyDict_SetItem(result, key, val) < 0) {
                    Py_XDECREF(val); Py_XDECREF(key); Py_DECREF(result); result = NULL; break;
                }
                Py_DECREF(val); Py_DECREF(key);
            }
        }
    }

    for (Py_ssize_t i = 0; i < n_layers; i++) {
        free(par_s_layers[i]);
        free(par_j_layers[i]);
    }
    free(par_s_layers); free(par_j_layers);
    free(run_n); free(run_off); free(run_j0); free(run_j1);
    free(prev); free(cur); free(pv_all); free(pj_all); free(live);
    free(found_k); free(found_j); free(found_tot);
    PyBuffer_Release(&bhi_buf); PyBuffer_Release(&blo_buf); PyBuffer_Release(&pref_buf);
    return result;
}

/* -------------------------------------------------------------------------
 * 5. slab_stats: single-pass O(N) slab extrema + margin dilation for strips.py
 * ------------------------------------------------------------------------- */
static PyObject *py_slab_stats(PyObject *self, PyObject *args) {
    PyObject *f_obj, *hi_obj, *lo_obj, *mid_obj, *H_obj, *L_obj, *cnt_obj, *tot_obj;
    Py_ssize_t n_cells, n_slabs;
    double level0, width, margin;
    if (!PyArg_ParseTuple(args, "OOOOnndddOOOO",
                          &f_obj, &hi_obj, &lo_obj, &mid_obj, &n_cells, &n_slabs,
                          &level0, &width, &margin,
                          &H_obj, &L_obj, &cnt_obj, &tot_obj))
        return NULL;

    Py_buffer bf, bhi, blo, bmid, bH, bL, bcnt, btot;
    if (get_buf(f_obj, &bf, 0) < 0) return NULL;
    if (get_buf(hi_obj, &bhi, 0) < 0) { PyBuffer_Release(&bf); return NULL; }
    if (get_buf(lo_obj, &blo, 0) < 0) { PyBuffer_Release(&bf); PyBuffer_Release(&bhi); return NULL; }
    if (get_buf(mid_obj, &bmid, 0) < 0) {
        PyBuffer_Release(&bf); PyBuffer_Release(&bhi); PyBuffer_Release(&blo); return NULL;
    }
    if (get_buf(H_obj, &bH, 1) < 0 || get_buf(L_obj, &bL, 1) < 0 ||
        get_buf(cnt_obj, &bcnt, 1) < 0 || get_buf(tot_obj, &btot, 1) < 0) {
        PyBuffer_Release(&bf); PyBuffer_Release(&bhi); PyBuffer_Release(&blo); PyBuffer_Release(&bmid);
        return NULL;
    }

    const double *f = (const double *)bf.buf;
    const double *hi = (const double *)bhi.buf;
    const double *lo = (const double *)blo.buf;
    const double *mid = (const double *)bmid.buf;
    double *H = (double *)bH.buf;
    double *L = (double *)bL.buf;
    double *cnt = (double *)bcnt.buf;
    double *tot = (double *)btot.buf;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t s = 0; s < n_slabs; s++) {
        H[s] = -INFINITY;
        L[s] = INFINITY;
        cnt[s] = 0.0;
        tot[s] = 0.0;
    }
    if (n_slabs == 1) {
        double h = -INFINITY, l = INFINITY, tsum = 0.0;
        for (Py_ssize_t i = 0; i < n_cells; i++) {
            if (hi[i] > h) h = hi[i];
            if (lo[i] < l) l = lo[i];
            tsum += mid[i];
        }
        H[0] = h; L[0] = l; cnt[0] = (double)n_cells; tot[0] = tsum;
    } else {
        double inv_w = 1.0 / width;
        Py_ssize_t last = n_slabs - 1;
        for (Py_ssize_t i = 0; i < n_cells; i++) {
            double fv = f[i];
            double hv = hi[i], lv = lo[i];
            Py_ssize_t s = (Py_ssize_t)floor((fv - level0) * inv_w) + 1;
            if (s < 0) s = 0; else if (s > last) s = last;
            cnt[s] += 1.0;
            tot[s] += mid[i];

            Py_ssize_t s0 = (Py_ssize_t)floor((fv - margin - level0) * inv_w) + 1;
            if (s0 < 0) s0 = 0; else if (s0 > last) s0 = last;
            Py_ssize_t s1 = (Py_ssize_t)floor((fv + margin - level0) * inv_w) + 1;
            if (s1 < 0) s1 = 0; else if (s1 > last) s1 = last;
            for (Py_ssize_t t = s0; t <= s1; t++) {
                if (hv > H[t]) H[t] = hv;
                if (lv < L[t]) L[t] = lv;
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bf); PyBuffer_Release(&bhi); PyBuffer_Release(&blo); PyBuffer_Release(&bmid);
    PyBuffer_Release(&bH); PyBuffer_Release(&bL); PyBuffer_Release(&bcnt); PyBuffer_Release(&btot);
    Py_RETURN_NONE;
}

/* -------------------------------------------------------------------------
 * 6. strip_table: exact C99 DP for strips._strip_table with early i-break
 * ------------------------------------------------------------------------- */
static PyObject *py_strip_table(PyObject *self, PyObject *args) {
    PyObject *H_obj, *L_obj, *cnt_obj, *tot_obj, *nblo_obj, *nbhi_obj, *V_obj;
    PyObject *bonus_obj, *dp_obj, *arg_obj;
    Py_ssize_t S, nV, block_a, block_b;
    double tol, n_all, value_cost;
    int max_diff, mode_kind, mode_step;

    if (!PyArg_ParseTuple(args, "OOOOOOOnndiiidnnOOO",
                          &H_obj, &L_obj, &cnt_obj, &tot_obj, &nblo_obj, &nbhi_obj, &V_obj,
                          &S, &nV, &tol, &max_diff, &mode_kind, &mode_step, &n_all,
                          &block_a, &block_b, &bonus_obj, &dp_obj, &arg_obj))
        return NULL;
    value_cost = 0.02;

    Py_buffer bH, bL, bcnt, btot, bnblo, bnbhi, bV, bdp, barg, bbon;
    int has_block = (block_a >= 0 && bonus_obj != Py_None);
    if (get_buf(H_obj, &bH, 0) < 0) return NULL;
    if (get_buf(L_obj, &bL, 0) < 0) { PyBuffer_Release(&bH); return NULL; }
    if (get_buf(cnt_obj, &bcnt, 0) < 0) { PyBuffer_Release(&bH); PyBuffer_Release(&bL); return NULL; }
    if (get_buf(tot_obj, &btot, 0) < 0) {
        PyBuffer_Release(&bH); PyBuffer_Release(&bL); PyBuffer_Release(&bcnt); return NULL;
    }
    if (get_buf(nblo_obj, &bnblo, 0) < 0 || get_buf(nbhi_obj, &bnbhi, 0) < 0 ||
        get_buf(V_obj, &bV, 0) < 0 || get_buf(dp_obj, &bdp, 1) < 0 ||
        get_buf(arg_obj, &barg, 1) < 0) {
        PyBuffer_Release(&bH); PyBuffer_Release(&bL); PyBuffer_Release(&bcnt); PyBuffer_Release(&btot);
        return NULL;
    }
    const double *bonus = NULL;
    if (has_block) {
        if (get_buf(bonus_obj, &bbon, 0) < 0) {
            PyBuffer_Release(&bH); PyBuffer_Release(&bL); PyBuffer_Release(&bcnt); PyBuffer_Release(&btot);
            PyBuffer_Release(&bnblo); PyBuffer_Release(&bnbhi); PyBuffer_Release(&bV);
            PyBuffer_Release(&bdp); PyBuffer_Release(&barg);
            return NULL;
        }
        bonus = (const double *)bbon.buf;
    }

    const double *H = (const double *)bH.buf;
    const double *L = (const double *)bL.buf;
    const double *count = (const double *)bcnt.buf;
    const double *total = (const double *)btot.buf;
    const double *nb_lo = (const double *)bnblo.buf;
    const double *nb_hi = (const double *)bnbhi.buf;
    const int64_t *V = (const int64_t *)bV.buf;
    double *dp = (double *)bdp.buf;
    int64_t *arg = (int64_t *)barg.buf;

    double *cn = (double *)malloc((size_t)(S + 1) * sizeof(double));
    double *cm = (double *)malloc((size_t)(S + 1) * sizeof(double));
    double *W = (double *)malloc((size_t)(S + 1) * (size_t)nV * sizeof(double));
    if (!cn || !cm || !W) {
        free(cn); free(cm); free(W);
        if (has_block) PyBuffer_Release(&bbon);
        PyBuffer_Release(&bH); PyBuffer_Release(&bL); PyBuffer_Release(&bcnt); PyBuffer_Release(&btot);
        PyBuffer_Release(&bnblo); PyBuffer_Release(&bnbhi); PyBuffer_Release(&bV);
        PyBuffer_Release(&bdp); PyBuffer_Release(&barg);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    cn[0] = 0.0;
    cm[0] = 0.0;
    for (Py_ssize_t s = 0; s < S; s++) {
        cn[s + 1] = cn[s] + count[s];
        cm[s + 1] = cm[s] + total[s];
    }

    size_t mat_sz = (size_t)(S + 1) * (size_t)nV;
    for (size_t i = 0; i < mat_sz; i++) {
        dp[i] = INFINITY;
        arg[i] = -1;
        W[i] = INFINITY;
    }
    for (Py_ssize_t v = 0; v < nV; v++) W[v] = 0.0;

    int steps[16];
    int n_steps = 0;
    if (mode_kind == 0) {
        for (int d = 1; d <= max_diff; d++) steps[n_steps++] = -d;
    } else if (mode_kind == 1) {
        for (int d = 1; d <= max_diff; d++) steps[n_steps++] = d;
    } else {
        steps[n_steps++] = -mode_step;
        steps[n_steps++] = mode_step;
    }

    int64_t v0 = nV > 0 ? V[0] : 0;
    double inv_nall = value_cost / n_all;

    for (Py_ssize_t j = 1; j <= S; j++) {
        if (has_block && block_a < j && j <= block_b) continue;
        double *dpj = dp + j * nV;
        int64_t *argj = arg + j * nV;

        double hmax = -INFINITY, lmin = INFINITY;
        double nlo = -INFINITY, nhi = INFINITY;
        for (Py_ssize_t i = j - 1; i >= 0; i--) {
            if (H[i] > hmax) hmax = H[i];
            if (L[i] < lmin) lmin = L[i];
            if (nb_lo[i] > nlo) nlo = nb_lo[i];
            if (nb_hi[i] < nhi) nhi = nb_hi[i];

            double lo_d = ceil(hmax - tol - 1e-9);
            if (nlo > lo_d) lo_d = nlo;
            double hi_d = floor(lmin + tol + 1e-9);
            if (nhi < hi_d) hi_d = nhi;
            if (lo_d > hi_d) break; /* monotone: smaller i only shrinks interval */

            Py_ssize_t vi0 = isfinite(lo_d) ? (Py_ssize_t)((int64_t)ceil(lo_d) - v0) : 0;
            Py_ssize_t vi1 = isfinite(hi_d) ? (Py_ssize_t)((int64_t)floor(hi_d) - v0) : nV - 1;
            if (vi0 < 0) vi0 = 0;
            if (vi1 >= nV) vi1 = nV - 1;
            if (vi0 > vi1) continue;

            double n = cn[j] - cn[i];
            double mean = n > 0.0 ? (cm[j] - cm[i]) / n : 0.0;
            double wscale = inv_nall * n;
            const double *Wi = W + i * nV;
            int add_bon = (has_block && j > block_b && i <= block_a);

            /* Note: iterate i downward; break ties by smaller i (matching np.argmin on i ascending) */
            for (Py_ssize_t vi = vi0; vi <= vi1; vi++) {
                double wi = Wi[vi];
                if (!isfinite(wi)) continue;
                double c = wi + 1.0 + wscale * fabs((double)V[vi] - mean);
                if (add_bon) c += bonus[vi];
                if (c <= dpj[vi]) {
                    /* <= because i decreases, so smaller i wins exact ties */
                    dpj[vi] = c;
                    argj[vi] = (int64_t)i;
                }
            }
        }
        /* For any column with all INF, argj stays -1 (matching Python when ok_i is false;
           Python sets arg[j, v] = first when all costs are inf, which is never traced since dp[j, v] == inf) */

        if (j < S) {
            double *Wj = W + j * nV;
            for (int si = 0; si < n_steps; si++) {
                int d = steps[si];
                if (d < 0) {
                    int off = -d;
                    for (Py_ssize_t v = off; v < nV; v++) {
                        double c = dpj[v - off];
                        if (c < Wj[v]) Wj[v] = c;
                    }
                } else {
                    for (Py_ssize_t v = 0; v < nV - d; v++) {
                        double c = dpj[v + d];
                        if (c < Wj[v]) Wj[v] = c;
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    free(cn); free(cm); free(W);
    if (has_block) PyBuffer_Release(&bbon);
    PyBuffer_Release(&bH); PyBuffer_Release(&bL); PyBuffer_Release(&bcnt); PyBuffer_Release(&btot);
    PyBuffer_Release(&bnblo); PyBuffer_Release(&bnbhi); PyBuffer_Release(&bV);
    PyBuffer_Release(&bdp); PyBuffer_Release(&barg);
    Py_RETURN_NONE;
}

/* -------------------------------------------------------------------------
 * 7. low_centres_min: O(ny * nx) separable 1D sliding-window min filter
 * ------------------------------------------------------------------------- */
static PyObject *py_low_centres_min(PyObject *self, PyObject *args) {
    PyObject *q_obj, *out_obj;
    Py_ssize_t ny, nx, r;
    if (!PyArg_ParseTuple(args, "OnnnO", &q_obj, &ny, &nx, &r, &out_obj))
        return NULL;

    Py_buffer bq, bout;
    if (get_buf(q_obj, &bq, 0) < 0) return NULL;
    if (get_buf(out_obj, &bout, 1) < 0) { PyBuffer_Release(&bq); return NULL; }

    const double *q = (const double *)bq.buf;
    uint8_t *out = (uint8_t *)bout.buf;

    double *rowmin = (double *)malloc((size_t)ny * (size_t)nx * sizeof(double));
    Py_ssize_t maxd = ny > nx ? ny : nx;
    Py_ssize_t *deq = (Py_ssize_t *)malloc((size_t)(maxd + 1) * sizeof(Py_ssize_t));
    if (!rowmin || !deq) {
        free(rowmin); free(deq);
        PyBuffer_Release(&bq); PyBuffer_Release(&bout);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    /* Horizontal pass: min over [x-r, x+r] */
    for (Py_ssize_t y = 0; y < ny; y++) {
        const double *qr = q + y * nx;
        double *rr = rowmin + y * nx;
        Py_ssize_t head = 0, tail = 0;
        Py_ssize_t right = r < nx - 1 ? r : nx - 1;
        for (Py_ssize_t k = 0; k <= right; k++) {
            while (tail > head && qr[deq[tail - 1]] >= qr[k]) tail--;
            deq[tail++] = k;
        }
        for (Py_ssize_t x = 0; x < nx; x++) {
            while (head < tail && deq[head] < x - r) head++;
            rr[x] = qr[deq[head]];
            Py_ssize_t add = x + r + 1;
            if (add < nx) {
                while (tail > head && qr[deq[tail - 1]] >= qr[add]) tail--;
                deq[tail++] = add;
            }
        }
    }
    /* Vertical pass: min over [y-r, y+r], compare against q[y, x] */
    memset(out, 0, (size_t)ny * (size_t)nx);
    for (Py_ssize_t x = 0; x < nx; x++) {
        Py_ssize_t head = 0, tail = 0;
        Py_ssize_t bot = r < ny - 1 ? r : ny - 1;
        for (Py_ssize_t k = 0; k <= bot; k++) {
            double v = rowmin[k * nx + x];
            while (tail > head && rowmin[deq[tail - 1] * nx + x] >= v) tail--;
            deq[tail++] = k;
        }
        for (Py_ssize_t y = 0; y < ny; y++) {
            while (head < tail && deq[head] < y - r) head++;
            if (y > 0 && y < ny - 1 && x > 0 && x < nx - 1) {
                double m = rowmin[deq[head] * nx + x];
                if (q[y * nx + x] <= m) out[y * nx + x] = 1;
            }
            Py_ssize_t add = y + r + 1;
            if (add < ny) {
                double v = rowmin[add * nx + x];
                while (tail > head && rowmin[deq[tail - 1] * nx + x] >= v) tail--;
                deq[tail++] = add;
            }
        }
    }
    Py_END_ALLOW_THREADS

    free(rowmin); free(deq);
    PyBuffer_Release(&bq); PyBuffer_Release(&bout);
    Py_RETURN_NONE;
}

/* -------------------------------------------------------------------------
 * 8. tuned_centres_score: batch score candidate centres in C99 + OpenMP
 * ------------------------------------------------------------------------- */
static PyObject *py_tuned_centres_score(PyObject *self, PyObject *args) {
    PyObject *cx_obj, *cy_obj, *x_obj, *y_obj, *hi_obj, *lo_obj;
    PyObject *over_obj, *strips_obj, *span_obj;
    Py_ssize_t n_cand, n_pts;
    double tol, ring_km;
    if (!PyArg_ParseTuple(args, "OOOOOOnnddOOO",
                          &cx_obj, &cy_obj, &x_obj, &y_obj, &hi_obj, &lo_obj,
                          &n_cand, &n_pts, &tol, &ring_km,
                          &over_obj, &strips_obj, &span_obj))
        return NULL;

    Py_buffer bcx, bcy, bx, by, bhi, blo, bover, bstr, bsp;
    if (get_buf(cx_obj, &bcx, 0) < 0 || get_buf(cy_obj, &bcy, 0) < 0 ||
        get_buf(x_obj, &bx, 0) < 0 || get_buf(y_obj, &by, 0) < 0 ||
        get_buf(hi_obj, &bhi, 0) < 0 || get_buf(lo_obj, &blo, 0) < 0 ||
        get_buf(over_obj, &bover, 1) < 0 || get_buf(strips_obj, &bstr, 1) < 0 ||
        get_buf(span_obj, &bsp, 1) < 0) {
        return NULL;
    }

    const double *cxs = (const double *)bcx.buf;
    const double *cys = (const double *)bcy.buf;
    const double *xs = (const double *)bx.buf;
    const double *ys = (const double *)by.buf;
    const double *his = (const double *)bhi.buf;
    const double *los = (const double *)blo.buf;
    int64_t *out_over = (int64_t *)bover.buf;
    int64_t *out_strips = (int64_t *)bstr.buf;
    double *out_span = (double *)bsp.buf;

    Py_BEGIN_ALLOW_THREADS
    double lim = 2.0 * tol - 1.0;
    double dlat = 1.0 / 111.195;
    double inv_ring = 1.0 / ring_km;

    #pragma omp parallel for schedule(dynamic) if(n_cand >= 16)
    for (Py_ssize_t c = 0; c < n_cand; c++) {
        double cx = cxs[c], cy = cys[c];
        double coslat = cos(cy * (3.14159265358979323846 / 180.0));
        if (coslat < 0.05) coslat = 0.05;
        double inv_dx = (1.0 / (dlat / coslat)) * inv_ring;
        double inv_dy = (1.0 / dlat) * inv_ring;

        int max_k = 0;
        for (Py_ssize_t i = 0; i < n_pts; i++) {
            double dx = (xs[i] - cx) * inv_dx;
            double dy = (ys[i] - cy) * inv_dy;
            int k = (int)hypot(dx, dy);
            if (k > max_k) max_k = k;
        }
        int n = max_k + 1;
        double *H = (double *)malloc((size_t)n * sizeof(double));
        double *L = (double *)malloc((size_t)n * sizeof(double));
        if (!H || !L) {
            free(H); free(L);
            out_over[c] = 1000000; out_strips[c] = 1000000; out_span[c] = INFINITY;
            continue;
        }
        for (int k = 0; k < n; k++) { H[k] = -INFINITY; L[k] = INFINITY; }
        for (Py_ssize_t i = 0; i < n_pts; i++) {
            double dx = (xs[i] - cx) * inv_dx;
            double dy = (ys[i] - cy) * inv_dy;
            int k = (int)hypot(dx, dy);
            if (his[i] > H[k]) H[k] = his[i];
            if (los[i] < L[k]) L[k] = los[i];
        }
        int64_t over = 0, strips = 1;
        double top = -INFINITY, bottom = INFINITY, max_span = -INFINITY;
        for (int k = 0; k < n; k++) {
            double h = H[k], low = L[k];
            if (isfinite(h)) {
                double sp = h - low;
                if (sp > lim) over++;
                if (sp > max_span) max_span = sp;
            }
            double nt = h > top ? h : top;
            double nb = low < bottom ? low : bottom;
            if (nt - nb > lim) {
                strips++;
                top = h;
                bottom = low;
            } else {
                top = nt;
                bottom = nb;
            }
        }
        out_over[c] = over;
        out_strips[c] = strips;
        out_span[c] = max_span;
        free(H); free(L);
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bcx); PyBuffer_Release(&bcy);
    PyBuffer_Release(&bx); PyBuffer_Release(&by);
    PyBuffer_Release(&bhi); PyBuffer_Release(&blo);
    PyBuffer_Release(&bover); PyBuffer_Release(&bstr); PyBuffer_Release(&bsp);
    Py_RETURN_NONE;
}

/* -------------------------------------------------------------------------
 * 9. poly_inside_rows: C99 scanline point-in-polygon over _CellRows
 *    Returns (inside_indices_bytes_i64, doubt_indices_bytes_i64)
 * ------------------------------------------------------------------------- */
typedef struct {
    int64_t *data;
    size_t len;
    size_t cap;
} I64Vec;

static int vec_push(I64Vec *v, int64_t val) {
    if (v->len == v->cap) {
        size_t nc = v->cap ? v->cap * 2 : 64;
        int64_t *nd = (int64_t *)realloc(v->data, nc * sizeof(int64_t));
        if (!nd) return -1;
        v->data = nd;
        v->cap = nc;
    }
    v->data[v->len++] = val;
    return 0;
}

static inline Py_ssize_t lower_bound_d(const double *a, Py_ssize_t n, double val) {
    Py_ssize_t lo = 0, hi = n;
    while (lo < hi) {
        Py_ssize_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline Py_ssize_t upper_bound_d(const double *a, Py_ssize_t n, double val) {
    Py_ssize_t lo = 0, hi = n;
    while (lo < hi) {
        Py_ssize_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] <= val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static PyObject *py_poly_inside_rows(PyObject *self, PyObject *args) {
    PyObject *x0_obj, *y0_obj, *x1_obj, *y1_obj;
    PyObject *vx_obj, *vy_obj;
    PyObject *uy_obj, *ux_obj, *cum_obj, *start_obj, *claimed_obj;
    Py_ssize_t n_edges, n_verts, n_rows, n_cols;
    double miny, maxy, edge_deg;

    if (!PyArg_ParseTuple(args, "OOOOOOnnOOOOOnnddd",
                          &x0_obj, &y0_obj, &x1_obj, &y1_obj, &vx_obj, &vy_obj,
                          &n_edges, &n_verts,
                          &uy_obj, &ux_obj, &cum_obj, &start_obj, &claimed_obj,
                          &n_rows, &n_cols, &miny, &maxy, &edge_deg))
        return NULL;

    Py_buffer bx0, by0, bx1, by1, bvx, bvy, buy, bux, bcum, bstart, bcl;
    int has_claimed = (claimed_obj != Py_None);
    if (get_buf(x0_obj, &bx0, 0) < 0 || get_buf(y0_obj, &by0, 0) < 0 ||
        get_buf(x1_obj, &bx1, 0) < 0 || get_buf(y1_obj, &by1, 0) < 0 ||
        get_buf(vx_obj, &bvx, 0) < 0 || get_buf(vy_obj, &bvy, 0) < 0 ||
        get_buf(uy_obj, &buy, 0) < 0 || get_buf(ux_obj, &bux, 0) < 0 ||
        get_buf(cum_obj, &bcum, 0) < 0 || get_buf(start_obj, &bstart, 0) < 0)
        return NULL;
    const uint8_t *claimed = NULL;
    if (has_claimed) {
        if (get_buf(claimed_obj, &bcl, 0) < 0) {
            PyBuffer_Release(&bx0); PyBuffer_Release(&by0); PyBuffer_Release(&bx1); PyBuffer_Release(&by1);
            PyBuffer_Release(&bvx); PyBuffer_Release(&bvy); PyBuffer_Release(&buy); PyBuffer_Release(&bux);
            PyBuffer_Release(&bcum); PyBuffer_Release(&bstart);
            return NULL;
        }
        claimed = (const uint8_t *)bcl.buf;
    }

    const double *x0 = (const double *)bx0.buf;
    const double *y0 = (const double *)by0.buf;
    const double *x1 = (const double *)bx1.buf;
    const double *y1 = (const double *)by1.buf;
    const double *vx = (const double *)bvx.buf;
    const double *vy = (const double *)bvy.buf;
    const double *uy = (const double *)buy.buf;
    const double *ux = (const double *)bux.buf;
    const int64_t *cum = (const int64_t *)bcum.buf;
    const int64_t *start = (const int64_t *)bstart.buf;

    Py_ssize_t r_lo = lower_bound_d(uy, n_rows, miny);
    Py_ssize_t r_hi = upper_bound_d(uy, n_rows, maxy);
    int64_t base = start[r_lo];
    int64_t top = start[r_hi];
    Py_ssize_t span = (Py_ssize_t)(top - base);

    if (span <= 0) {
        if (has_claimed) PyBuffer_Release(&bcl);
        PyBuffer_Release(&bx0); PyBuffer_Release(&by0); PyBuffer_Release(&bx1); PyBuffer_Release(&by1);
        PyBuffer_Release(&bvx); PyBuffer_Release(&bvy); PyBuffer_Release(&buy); PyBuffer_Release(&bux);
        PyBuffer_Release(&bcum); PyBuffer_Release(&bstart);
        return Py_BuildValue("(y#y#)", "", (Py_ssize_t)0, "", (Py_ssize_t)0);
    }

    uint8_t *flips = (uint8_t *)calloc((size_t)(span + 1), 1);
    I64Vec doubt = {NULL, 0, 0};
    I64Vec inside = {NULL, 0, 0};
    int oom = (!flips);
    Py_ssize_t stride = n_cols + 1;

    Py_BEGIN_ALLOW_THREADS
    if (!oom) {
        /* Edge crossings */
        for (Py_ssize_t e = 0; e < n_edges && !oom; e++) {
            double ay = y0[e], by = y1[e];
            if (ay == by) continue;
            double lo_y = ay < by ? ay : by;
            double hi_y = ay < by ? by : ay;
            Py_ssize_t ra = lower_bound_d(uy, n_rows, lo_y);
            Py_ssize_t rb = lower_bound_d(uy, n_rows, hi_y);
            if (rb <= ra) continue;
            double ax = x0[e], bx = x1[e];
            double slope = (bx - ax) / (by - ay);
            for (Py_ssize_t r = ra; r < rb; r++) {
                double xc = ax + (uy[r] - ay) * slope;
                Py_ssize_t cl = upper_bound_d(ux, n_cols, xc - edge_deg);
                Py_ssize_t cr = lower_bound_d(ux, n_cols, xc + edge_deg);
                int64_t pos = start[r] + cum[r * stride + cr] - base;
                flips[pos] ^= 1;
                if (cr > cl) {
                    int64_t lo_i = start[r] + cum[r * stride + cl];
                    int64_t hi_i = start[r] + cum[r * stride + cr];
                    for (int64_t idx = lo_i; idx < hi_i; idx++) {
                        if (vec_push(&doubt, idx) < 0) { oom = 1; break; }
                    }
                }
            }
        }
        /* Corners on a row */
        int any_on = 0;
        for (Py_ssize_t i = 0; i < n_verts && !oom; i++) {
            Py_ssize_t r = lower_bound_d(uy, n_rows, vy[i]);
            if (r < n_rows && uy[r] == vy[i]) {
                any_on = 1;
                Py_ssize_t c0 = lower_bound_d(ux, n_cols, vx[i] - edge_deg);
                Py_ssize_t c1 = upper_bound_d(ux, n_cols, vx[i] + edge_deg);
                if (c1 > c0) {
                    int64_t lo_i = start[r] + cum[r * stride + c0];
                    int64_t hi_i = start[r] + cum[r * stride + c1];
                    for (int64_t idx = lo_i; idx < hi_i; idx++) {
                        if (vec_push(&doubt, idx) < 0) { oom = 1; break; }
                    }
                }
            }
        }
        /* Horizontal edges on a row */
        if (any_on && !oom) {
            for (Py_ssize_t e = 0; e < n_edges && !oom; e++) {
                if (y0[e] != y1[e]) continue;
                Py_ssize_t r = lower_bound_d(uy, n_rows, y0[e]);
                if (r < n_rows && uy[r] == y0[e]) {
                    double lx = x0[e] < x1[e] ? x0[e] : x1[e];
                    double rx = x0[e] < x1[e] ? x1[e] : x0[e];
                    Py_ssize_t c0 = lower_bound_d(ux, n_cols, lx - edge_deg);
                    Py_ssize_t c1 = upper_bound_d(ux, n_cols, rx + edge_deg);
                    if (c1 > c0) {
                        int64_t lo_i = start[r] + cum[r * stride + c0];
                        int64_t hi_i = start[r] + cum[r * stride + c1];
                        for (int64_t idx = lo_i; idx < hi_i; idx++) {
                            if (vec_push(&doubt, idx) < 0) { oom = 1; break; }
                        }
                    }
                }
            }
        }
        /* Mark doubt indices in flips bit 1 so inside excludes them (caller tests with GEOS) */
        if (!oom) {
            uint8_t parity = 0;
            for (Py_ssize_t i = 0; i < span; i++) {
                parity ^= flips[i];
                flips[i] = parity;
            }
            for (size_t k = 0; k < doubt.len; k++) {
                Py_ssize_t off = (Py_ssize_t)(doubt.data[k] - base);
                if (off >= 0 && off < span) flips[off] = 0;
            }
            for (Py_ssize_t i = 0; i < span; i++) {
                if (flips[i] && (!claimed || !claimed[base + i])) {
                    if (vec_push(&inside, base + i) < 0) { oom = 1; break; }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyObject *ret = NULL;
    if (oom) {
        PyErr_NoMemory();
    } else {
        PyObject *in_b = PyBytes_FromStringAndSize(
            (const char *)inside.data, (Py_ssize_t)(inside.len * sizeof(int64_t)));
        PyObject *db_b = PyBytes_FromStringAndSize(
            (const char *)doubt.data, (Py_ssize_t)(doubt.len * sizeof(int64_t)));
        if (in_b && db_b) {
            ret = PyTuple_Pack(2, in_b, db_b);
        }
        Py_XDECREF(in_b);
        Py_XDECREF(db_b);
    }

    free(flips);
    free(doubt.data);
    free(inside.data);
    if (has_claimed) PyBuffer_Release(&bcl);
    PyBuffer_Release(&bx0); PyBuffer_Release(&by0); PyBuffer_Release(&bx1); PyBuffer_Release(&by1);
    PyBuffer_Release(&bvx); PyBuffer_Release(&bvy); PyBuffer_Release(&buy); PyBuffer_Release(&bux);
    PyBuffer_Release(&bcum); PyBuffer_Release(&bstart);
    return ret;
}

/* -------------------------------------------------------------------------
 * 10. snap_grid_prefilter: 100% sound C99 feasibility pre-filter before GEOS
 *
 * Every 4-neighbour grid edge inside the cell grid not crossed by any
 * split-line segment (and whose endpoints are > near_deg from all segments)
 * connects two cells guaranteed to lie in the SAME topological face of
 * _cut_faces. If any connected component of uncrossed grid edges has no
 * value v in `values` satisfying hmax - v <= limit and v - lmin <= limit,
 * then the face containing that component CANNOT be feasible -> return 0!
 * ------------------------------------------------------------------------- */
static inline int seg_dist2_le(double px, double py, double ax, double ay, double bx, double by, double d2) {
    double dx = bx - ax, dy = by - ay;
    double l2 = dx * dx + dy * dy;
    double t = 0.0;
    if (l2 > 0.0) {
        t = ((px - ax) * dx + (py - ay) * dy) / l2;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
    }
    double ex = px - (ax + t * dx);
    double ey = py - (ay + t * dy);
    return (ex * ex + ey * ey) <= d2;
}

static inline double cross2d(double ax, double ay, double bx, double by, double cx, double cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

static inline int segs_intersect(double ax, double ay, double bx, double by,
                                 double cx, double cy, double dx, double dy) {
    if ((ax < bx ? bx : ax) < (cx < dx ? cx : dx) ||
        (cx < dx ? dx : cx) < (ax < bx ? ax : bx) ||
        (ay < by ? by : ay) < (cy < dy ? cy : dy) ||
        (cy < dy ? dy : cy) < (ay < by ? ay : by))
        return 0;
    double d1 = cross2d(cx, cy, dx, dy, ax, ay);
    double d2 = cross2d(cx, cy, dx, dy, bx, by);
    double d3 = cross2d(ax, ay, bx, by, cx, cy);
    double d4 = cross2d(ax, ay, bx, by, dx, dy);
    if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) &&
        ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0)))
        return 1;
    if (d1 == 0.0 || d2 == 0.0 || d3 == 0.0 || d4 == 0.0) return 1;
    return 0;
}

static PyObject *py_snap_grid_prefilter(PyObject *self, PyObject *args) {
    PyObject *ux_obj, *uy_obj, *cell_map_obj;
    PyObject *hi_obj, *lo_obj, *vals_obj;
    PyObject *sx0_obj, *sy0_obj, *sx1_obj, *sy1_obj;
    Py_ssize_t ny, nx, n_vals, n_segs;
    double limit, near_deg, max_edge_dx, max_edge_dy;

    if (!PyArg_ParseTuple(args, "OOOnnOOOnOOOOndddd",
                          &ux_obj, &uy_obj, &cell_map_obj, &ny, &nx,
                          &hi_obj, &lo_obj, &vals_obj, &n_vals,
                          &sx0_obj, &sy0_obj, &sx1_obj, &sy1_obj, &n_segs,
                          &limit, &near_deg, &max_edge_dx, &max_edge_dy))
        return NULL;

    Py_buffer bux, buy, bmap, bhi, blo, bval, bsx0, bsy0, bsx1, bsy1;
    if (get_buf(ux_obj, &bux, 0) < 0 || get_buf(uy_obj, &buy, 0) < 0 ||
        get_buf(cell_map_obj, &bmap, 0) < 0 || get_buf(hi_obj, &bhi, 0) < 0 ||
        get_buf(lo_obj, &blo, 0) < 0 || get_buf(vals_obj, &bval, 0) < 0 ||
        get_buf(sx0_obj, &bsx0, 0) < 0 || get_buf(sy0_obj, &bsy0, 0) < 0 ||
        get_buf(sx1_obj, &bsx1, 0) < 0 || get_buf(sy1_obj, &bsy1, 0) < 0)
        return NULL;

    const double *ux = (const double *)bux.buf;
    const double *uy = (const double *)buy.buf;
    const int64_t *cmap = (const int64_t *)bmap.buf; /* -1 if not a low cell, else cell index */
    const double *hi = (const double *)bhi.buf;
    const double *lo = (const double *)blo.buf;
    const int64_t *vals = (const int64_t *)bval.buf;
    const double *sx0 = (const double *)bsx0.buf;
    const double *sy0 = (const double *)bsy0.buf;
    const double *sx1 = (const double *)bsx1.buf;
    const double *sy1 = (const double *)bsy1.buf;

    Py_ssize_t n = ny * nx;
    /* cut_flags: bit 0 = node near line (isolated), bit 1 = right edge cut, bit 2 = down edge cut */
    uint8_t *cut = (uint8_t *)calloc((size_t)(n > 0 ? n : 1), 1);
    int64_t *par = (int64_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
    double *ch = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *cl = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!cut || !par || !ch || !cl) {
        free(cut); free(par); free(ch); free(cl);
        PyBuffer_Release(&bux); PyBuffer_Release(&buy); PyBuffer_Release(&bmap);
        PyBuffer_Release(&bhi); PyBuffer_Release(&blo); PyBuffer_Release(&bval);
        PyBuffer_Release(&bsx0); PyBuffer_Release(&bsy0); PyBuffer_Release(&bsx1); PyBuffer_Release(&bsy1);
        return PyErr_NoMemory();
    }

    int feasible = 1;
    Py_BEGIN_ALLOW_THREADS
    double d2 = near_deg * near_deg;
    double pad = near_deg + 1e-7;
    double max_step_x = max_edge_dx;
    double max_step_y = max_edge_dy;

    /* Rasterize each split segment onto grid edges */
    for (Py_ssize_t s = 0; s < n_segs; s++) {
        double ax = sx0[s], ay = sy0[s], bx = sx1[s], by = sy1[s];
        double minx = (ax < bx ? ax : bx) - pad - max_step_x;
        double maxx = (ax < bx ? bx : ax) + pad + max_step_x;
        double miny = (ay < by ? ay : by) - pad - max_step_y;
        double maxy = (ay < by ? by : ay) + pad + max_step_y;

        Py_ssize_t r0 = lower_bound_d(uy, ny, miny);
        if (r0 > 0) r0--;
        Py_ssize_t r1 = upper_bound_d(uy, ny, maxy);
        if (r1 >= ny) r1 = ny - 1;

        Py_ssize_t c0 = lower_bound_d(ux, nx, minx);
        if (c0 > 0) c0--;
        Py_ssize_t c1 = upper_bound_d(ux, nx, maxx);
        if (c1 >= nx) c1 = nx - 1;

        double dy_seg = by - ay;
        double dx_seg = bx - ax;
        double seg_len = hypot(dx_seg, dy_seg);
        double band_x = fabs(dy_seg) > 1e-12
            ? (max_step_y * fabs(dx_seg) + (pad + max_step_x) * seg_len) / fabs(dy_seg) + 2.0 * max_step_x
            : (maxx - minx) + 2.0 * max_step_x;

        for (Py_ssize_t r = r0; r <= r1; r++) {
            double ry = uy[r];
            Py_ssize_t rc0 = c0, rc1 = c1;
            if (fabs(dy_seg) > 1e-12) {
                double xc = ax + (ry - ay) * (dx_seg / dy_seg);
                Py_ssize_t tc0 = lower_bound_d(ux, nx, xc - band_x);
                if (tc0 > rc0) rc0 = tc0;
                Py_ssize_t tc1 = upper_bound_d(ux, nx, xc + band_x);
                if (tc1 < rc1) rc1 = tc1;
            }
            Py_ssize_t row = r * nx;
            for (Py_ssize_t c = rc0; c <= rc1; c++) {
                double cx = ux[c];
                Py_ssize_t idx = row + c;
                if (seg_dist2_le(cx, ry, ax, ay, bx, by, d2)) {
                    cut[idx] |= 1;
                }
                if (c + 1 < nx && (ux[c + 1] - cx) <= max_edge_dx &&
                    segs_intersect(cx, ry, ux[c + 1], ry, ax, ay, bx, by)) {
                    cut[idx] |= 2;
                }
                if (r + 1 < ny && (uy[r + 1] - ry) <= max_edge_dy &&
                    segs_intersect(cx, ry, cx, uy[r + 1], ax, ay, bx, by)) {
                    cut[idx] |= 4;
                }
            }
        }
    }

    /* Union-find over uncrossed adjacent grid edges among low cells */
    for (Py_ssize_t i = 0; i < n; i++) {
        int64_t ci = cmap[i];
        if (ci < 0 || (cut[i] & 1)) {
            par[i] = -1;
        } else {
            par[i] = (int64_t)i;
            ch[i] = hi[ci];
            cl[i] = lo[ci];
        }
    }

    for (Py_ssize_t r = 0; r < ny; r++) {
        Py_ssize_t row = r * nx;
        int can_up = (r > 0 && (uy[r] - uy[r - 1]) <= max_edge_dy);
        for (Py_ssize_t c = 0; c < nx; c++) {
            Py_ssize_t idx = row + c;
            if (par[idx] < 0) continue;
            if (c > 0 && par[idx - 1] >= 0 && (ux[c] - ux[c - 1]) <= max_edge_dx && !(cut[idx - 1] & 2)) {
                int64_t ra = uf_find(par, idx - 1);
                int64_t rb = uf_find(par, idx);
                if (ra != rb) {
                    if (ra < rb) {
                        par[rb] = ra;
                        if (ch[rb] > ch[ra]) ch[ra] = ch[rb];
                        if (cl[rb] < cl[ra]) cl[ra] = cl[rb];
                    } else {
                        par[ra] = rb;
                        if (ch[ra] > ch[rb]) ch[rb] = ch[ra];
                        if (cl[ra] < cl[rb]) cl[rb] = cl[ra];
                    }
                }
            }
            if (can_up && par[idx - nx] >= 0 && !(cut[idx - nx] & 4)) {
                int64_t ra = uf_find(par, idx - nx);
                int64_t rb = uf_find(par, idx);
                if (ra != rb) {
                    if (ra < rb) {
                        par[rb] = ra;
                        if (ch[rb] > ch[ra]) ch[ra] = ch[rb];
                        if (cl[rb] < cl[ra]) cl[ra] = cl[rb];
                    } else {
                        par[ra] = rb;
                        if (ch[ra] > ch[rb]) ch[rb] = ch[ra];
                        if (cl[ra] < cl[rb]) cl[rb] = cl[ra];
                    }
                }
            }
        }
    }

    /* Verify every root component admits at least one value in vals */
    for (Py_ssize_t i = 0; i < n; i++) {
        if (par[i] == (int64_t)i) {
            double hmax = ch[i], lmin = cl[i];
            int ok = 0;
            for (Py_ssize_t k = 0; k < n_vals; k++) {
                double v = (double)vals[k];
                if (hmax - v <= limit && v - lmin <= limit) {
                    ok = 1;
                    break;
                }
            }
            if (!ok) {
                feasible = 0;
                break;
            }
        }
    }
    Py_END_ALLOW_THREADS

    free(cut); free(par); free(ch); free(cl);
    PyBuffer_Release(&bux); PyBuffer_Release(&buy); PyBuffer_Release(&bmap);
    PyBuffer_Release(&bhi); PyBuffer_Release(&blo); PyBuffer_Release(&bval);
    PyBuffer_Release(&bsx0); PyBuffer_Release(&bsy0); PyBuffer_Release(&bsx1); PyBuffer_Release(&bsy1);
    return PyBool_FromLong(feasible);
}

/* -------------------------------------------------------------------------
 * 11. fit_circles_chain: exact C99 DP for snapping.fit_circles chain_of()
 * ------------------------------------------------------------------------- */
static PyObject *py_fit_circles_chain(PyObject *self, PyObject *args) {
    PyObject *bhi_obj, *blo_obj, *rad_obj, *tgt_obj, *within_obj, *cross_obj;
    PyObject *vals_obj, *inner_obj, *thi_obj, *tlo_obj;
    Py_ssize_t n_r, m, n_vals;
    int extra, pad, j_out, max_diff;
    double tol, extra_cost;

    if (!PyArg_ParseTuple(args, "OOOOOOOOOOnnniiiidd",
                          &bhi_obj, &blo_obj, &rad_obj, &tgt_obj, &within_obj, &cross_obj,
                          &vals_obj, &inner_obj, &thi_obj, &tlo_obj,
                          &n_r, &m, &n_vals, &extra, &pad, &j_out, &max_diff, &tol, &extra_cost))
        return NULL;

    Py_buffer bbhi, bblo, brad, btgt, bwin, bcr, bval, binn, bthi, btlo;
    if (get_buf(bhi_obj, &bbhi, 0) < 0 || get_buf(blo_obj, &bblo, 0) < 0 ||
        get_buf(rad_obj, &brad, 0) < 0 || get_buf(tgt_obj, &btgt, 0) < 0 ||
        get_buf(within_obj, &bwin, 0) < 0 || get_buf(cross_obj, &bcr, 0) < 0 ||
        get_buf(vals_obj, &bval, 0) < 0 || get_buf(inner_obj, &binn, 0) < 0 ||
        get_buf(thi_obj, &bthi, 0) < 0 || get_buf(tlo_obj, &btlo, 0) < 0)
        return NULL;

    const double *b_hi = (const double *)bbhi.buf;
    const double *b_lo = (const double *)bblo.buf;
    const int64_t *radii_nm = (const int64_t *)brad.buf;
    const double *target = (const double *)btgt.buf;
    const uint8_t *within = (const uint8_t *)bwin.buf;
    const uint8_t *crosses = (const uint8_t *)bcr.buf;
    const int64_t *values = (const int64_t *)bval.buf;
    const int64_t *inner = (const int64_t *)binn.buf;
    const double *tail_hi = (const double *)bthi.buf;
    const double *tail_lo = (const double *)btlo.buf;

    Py_ssize_t total_i = m + extra;
    size_t tbl = (size_t)total_i * (size_t)n_r;
    double *cost_t = (double *)malloc((tbl > 0 ? tbl : 1) * sizeof(double));
    int *prev_a = (int *)malloc((tbl > 0 ? tbl : 1) * sizeof(int));
    int *iv_lo = (int *)malloc((tbl > 0 ? tbl : 1) * sizeof(int));
    int *iv_hi = (int *)malloc((tbl > 0 ? tbl : 1) * sizeof(int));
    if (!cost_t || !prev_a || !iv_lo || !iv_hi) {
        free(cost_t); free(prev_a); free(iv_lo); free(iv_hi);
        PyBuffer_Release(&bbhi); PyBuffer_Release(&bblo); PyBuffer_Release(&brad);
        PyBuffer_Release(&btgt); PyBuffer_Release(&bwin); PyBuffer_Release(&bcr);
        PyBuffer_Release(&bval); PyBuffer_Release(&binn); PyBuffer_Release(&bthi);
        PyBuffer_Release(&btlo);
        return PyErr_NoMemory();
    }

    int best_last = -1, best_b = -1;
    double best_end_cost = INFINITY;

    Py_BEGIN_ALLOW_THREADS
    const int BIG = 1000000;
    for (size_t i = 0; i < tbl; i++) {
        cost_t[i] = INFINITY;
        prev_a[i] = -1;
        iv_lo[i] = -BIG;
        iv_hi[i] = BIG;
    }

    for (Py_ssize_t i = 0; i < total_i; i++) {
        int j = (i < m) ? (int)inner[i] : -1;
        Py_ssize_t a_start = (i == 0) ? 0 : 1;
        Py_ssize_t a_end = (i == 0) ? 1 : n_r;
        int any_i = 0;
        for (Py_ssize_t a = a_start; a < a_end; a++) {
            double cost_a;
            int pv_lo, pv_hi;
            if (i == 0) {
                cost_a = 0.0;
                pv_lo = -BIG;
                pv_hi = BIG;
            } else {
                cost_a = cost_t[(size_t)(i - 1) * (size_t)n_r + (size_t)a];
                if (!isfinite(cost_a)) continue;
                pv_lo = iv_lo[(size_t)(i - 1) * (size_t)n_r + (size_t)a];
                pv_hi = iv_hi[(size_t)(i - 1) * (size_t)n_r + (size_t)a];
            }
            Py_ssize_t a0 = a - pad; if (a0 < 0) a0 = 0;
            double h = -INFINITY, low = INFINITY;
            for (Py_ssize_t k = a0; k < a; k++) {
                if (b_hi[k] > h) h = b_hi[k];
                if (b_lo[k] < low) low = b_lo[k];
            }
            Py_ssize_t cur_top = a - 1;
            for (Py_ssize_t b = a + 1; b < n_r; b++) {
                Py_ssize_t top = b - 1 + pad;
                if (top >= n_r) top = n_r - 1;
                Py_ssize_t scan_lo = cur_top + 1;
                if (scan_lo < b - 1) scan_lo = b - 1;
                for (Py_ssize_t k = scan_lo; k <= top; k++) {
                    if (b_hi[k] > h) h = b_hi[k];
                    if (b_lo[k] < low) low = b_lo[k];
                }
                cur_top = top;
                int lo_v = isfinite(h) ? (int)ceil(h - tol - 1e-9) : -BIG;
                int hi_v = isfinite(low) ? (int)floor(low + tol + 1e-9) : BIG;
                if (lo_v > hi_v) break;
                if (crosses[b]) break;
                if (!within[b]) {
                    if (j < 0) continue;
                    int vj = (int)values[j];
                    if (vj > lo_v) lo_v = vj;
                    if (vj < hi_v) hi_v = vj;
                }
                if (i > 0) {
                    if (pv_lo - max_diff > lo_v) lo_v = pv_lo - max_diff;
                    if (pv_hi + max_diff < hi_v) hi_v = pv_hi + max_diff;
                }
                if (lo_v > hi_v) continue;
                double step_cost = (i < m) ? fabs((double)radii_nm[b] - target[i]) : extra_cost;
                double cost = cost_a + step_cost;
                size_t idx = (size_t)i * (size_t)n_r + (size_t)b;
                if (cost < cost_t[idx]) {
                    cost_t[idx] = cost;
                    prev_a[idx] = (int)a;
                    iv_lo[idx] = lo_v;
                    iv_hi[idx] = hi_v;
                    any_i = 1;
                }
            }
        }
        if (!any_i) break;
    }

    int v_out = (int)values[j_out];
    for (Py_ssize_t i = 0; i < total_i; i++) {
        for (Py_ssize_t b = 1; b < n_r; b++) {
            size_t idx = (size_t)i * (size_t)n_r + (size_t)b;
            double c = cost_t[idx];
            if (!isfinite(c)) continue;
            int lo_v = iv_lo[idx], hi_v = iv_hi[idx];
            if (!(lo_v - max_diff <= v_out && v_out <= hi_v + max_diff)) continue;
            Py_ssize_t k = b - pad; if (k < 0) k = 0;
            if (!(tail_hi[k] - v_out <= tol + 1e-9 && v_out - tail_lo[k] <= tol + 1e-9)) continue;
            double ec = (i < m - 1) ? (c + (double)(m - 1 - i) * extra_cost) : c;
            if (ec < best_end_cost ||
                (ec == best_end_cost && (i < best_last || (i == best_last && b < best_b)))) {
                best_end_cost = ec;
                best_last = (int)i;
                best_b = (int)b;
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyObject *ret = NULL;
    if (best_last < 0) {
        Py_INCREF(Py_None);
        ret = Py_None;
    } else {
        PyObject *chain = PyList_New(best_last + 1);
        if (chain) {
            int b = best_b;
            for (int i = best_last; i >= 0; i--) {
                size_t idx = (size_t)i * (size_t)n_r + (size_t)b;
                PyObject *item = Py_BuildValue("(iiii)", i, b, iv_lo[idx], iv_hi[idx]);
                if (!item) { Py_DECREF(chain); chain = NULL; break; }
                PyList_SET_ITEM(chain, i, item);
                b = prev_a[idx];
            }
            ret = chain;
        }
    }

    free(cost_t); free(prev_a); free(iv_lo); free(iv_hi);
    PyBuffer_Release(&bbhi); PyBuffer_Release(&bblo); PyBuffer_Release(&brad);
    PyBuffer_Release(&btgt); PyBuffer_Release(&bwin); PyBuffer_Release(&bcr);
    PyBuffer_Release(&bval); PyBuffer_Release(&binn); PyBuffer_Release(&bthi);
    PyBuffer_Release(&btlo);
    return ret;
}

/* -------------------------------------------------------------------------
 * 12. cutter_edge_check: fast bilinear edge sampling along split-line cutters
 *     directly in C99 (no polygon.buffer(-1e-6), no line_interpolate_point,
 *     no shapely.dwithin).
 * ------------------------------------------------------------------------- */
static inline double bilinear_at(const double *arr, Py_ssize_t ny, Py_ssize_t nx,
                                 double x0, double inv_dx, double y0, double inv_dy,
                                 double x, double y) {
    double fx = (x - x0) * inv_dx;
    double fy = (y - y0) * inv_dy;
    Py_ssize_t i0 = (Py_ssize_t)floor(fx);
    Py_ssize_t j0 = (Py_ssize_t)floor(fy);
    if (i0 < 0) i0 = 0; else if (i0 > nx - 2) i0 = nx - 2;
    if (j0 < 0) j0 = 0; else if (j0 > ny - 2) j0 = ny - 2;
    double wx = fx - (double)i0;
    if (wx < 0.0) wx = 0.0; else if (wx > 1.0) wx = 1.0;
    double wy = fy - (double)j0;
    if (wy < 0.0) wy = 0.0; else if (wy > 1.0) wy = 1.0;
    const double *r0 = arr + j0 * nx;
    const double *r1 = r0 + nx;
    double top = r0[i0] * (1.0 - wx) + r0[i0 + 1] * wx;
    double bot = r1[i0] * (1.0 - wx) + r1[i0 + 1] * wx;
    return top * (1.0 - wy) + bot * wy;
}

static PyObject *py_bilinear_uniform(PyObject *self, PyObject *args) {
    PyObject *arr_obj, *px_obj, *py_obj, *out_obj;
    Py_ssize_t ny, nx, n_pts;
    double x0, inv_dx, y0, inv_dy;
    if (!PyArg_ParseTuple(args, "OnnddddOOnO",
                          &arr_obj, &ny, &nx, &x0, &inv_dx, &y0, &inv_dy,
                          &px_obj, &py_obj, &n_pts, &out_obj))
        return NULL;

    Py_buffer barr, bpx, bpy, bout;
    if (get_buf(arr_obj, &barr, 0) < 0 || get_buf(px_obj, &bpx, 0) < 0 ||
        get_buf(py_obj, &bpy, 0) < 0 || get_buf(out_obj, &bout, 1) < 0)
        return NULL;

    const double *arr = (const double *)barr.buf;
    const double *px = (const double *)bpx.buf;
    const double *py = (const double *)bpy.buf;
    double *out = (double *)bout.buf;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t k = 0; k < n_pts; k++) {
        out[k] = bilinear_at(arr, ny, nx, x0, inv_dx, y0, inv_dy, px[k], py[k]);
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&barr); PyBuffer_Release(&bpx); PyBuffer_Release(&bpy); PyBuffer_Release(&bout);
    Py_RETURN_NONE;
}

/* -------------------------------------------------------------------------
 * 13. points_in_poly: exact ray-casting PIP with boundary doubt flag
 *     out_state[k] = 1 (inside), 0 (outside), -1 (within eps of edge/vertex)
 * ------------------------------------------------------------------------- */
static PyObject *py_points_in_poly(PyObject *self, PyObject *args) {
    PyObject *x0_obj, *y0_obj, *x1_obj, *y1_obj, *px_obj, *py_obj, *out_obj;
    Py_ssize_t n_edges, n_pts;
    double eps;
    if (!PyArg_ParseTuple(args, "OOOOnOOnOd",
                          &x0_obj, &y0_obj, &x1_obj, &y1_obj, &n_edges,
                          &px_obj, &py_obj, &n_pts, &out_obj, &eps))
        return NULL;

    Py_buffer bx0, by0, bx1, by1, bpx, bpy, bout;
    if (get_buf(x0_obj, &bx0, 0) < 0 || get_buf(y0_obj, &by0, 0) < 0 ||
        get_buf(x1_obj, &bx1, 0) < 0 || get_buf(y1_obj, &by1, 0) < 0 ||
        get_buf(px_obj, &bpx, 0) < 0 || get_buf(py_obj, &bpy, 0) < 0 ||
        get_buf(out_obj, &bout, 1) < 0)
        return NULL;

    const double *x0 = (const double *)bx0.buf;
    const double *y0 = (const double *)by0.buf;
    const double *x1 = (const double *)bx1.buf;
    const double *y1 = (const double *)by1.buf;
    const double *px = (const double *)bpx.buf;
    const double *py = (const double *)bpy.buf;
    int8_t *out = (int8_t *)bout.buf;

    Py_BEGIN_ALLOW_THREADS
    double eps2 = eps * eps;
    for (Py_ssize_t k = 0; k < n_pts; k++) {
        double qx = px[k], qy = py[k];
        int inside = 0;
        int doubt = 0;
        for (Py_ssize_t e = 0; e < n_edges; e++) {
            double ax = x0[e], ay = y0[e], bx = x1[e], by = y1[e];
            double minx = ax < bx ? ax : bx;
            double maxx = ax < bx ? bx : ax;
            double miny = ay < by ? ay : by;
            double maxy = ay < by ? by : ay;
            if (qx >= minx - eps && qx <= maxx + eps &&
                qy >= miny - eps && qy <= maxy + eps) {
                if (seg_dist2_le(qx, qy, ax, ay, bx, by, eps2)) {
                    doubt = 1;
                    break;
                }
            }
            if (fabs(qy - ay) <= eps || fabs(qy - by) <= eps) {
                if (maxx >= qx - eps) {
                    doubt = 1;
                    break;
                }
            } else if ((ay > qy) != (by > qy)) {
                double xc = ax + (qy - ay) * (bx - ax) / (by - ay);
                if (fabs(xc - qx) <= eps) {
                    doubt = 1;
                    break;
                }
                if (xc > qx) inside ^= 1;
            }
        }
        out[k] = doubt ? (int8_t)-1 : (int8_t)inside;
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx0); PyBuffer_Release(&by0);
    PyBuffer_Release(&bx1); PyBuffer_Release(&by1);
    PyBuffer_Release(&bpx); PyBuffer_Release(&bpy);
    PyBuffer_Release(&bout);
    Py_RETURN_NONE;
}

/* -------------------------------------------------------------------------
 * 14. points_within_segments / any_point_within_segments: exact C99 dwithin
 * ------------------------------------------------------------------------- */
static PyObject *py_points_within_segments(PyObject *self, PyObject *args) {
    PyObject *px_obj, *py_obj, *sx0_obj, *sy0_obj, *sx1_obj, *sy1_obj, *out_obj;
    Py_ssize_t n_pts, n_segs;
    double dist;
    if (!PyArg_ParseTuple(args, "OOnOOOOnOd",
                          &px_obj, &py_obj, &n_pts,
                          &sx0_obj, &sy0_obj, &sx1_obj, &sy1_obj, &n_segs,
                          &out_obj, &dist))
        return NULL;

    Py_buffer bpx, bpy, bsx0, bsy0, bsx1, bsy1, bout;
    if (get_buf(px_obj, &bpx, 0) < 0 || get_buf(py_obj, &bpy, 0) < 0 ||
        get_buf(sx0_obj, &bsx0, 0) < 0 || get_buf(sy0_obj, &bsy0, 0) < 0 ||
        get_buf(sx1_obj, &bsx1, 0) < 0 || get_buf(sy1_obj, &bsy1, 0) < 0 ||
        get_buf(out_obj, &bout, 1) < 0)
        return NULL;

    const double *px = (const double *)bpx.buf;
    const double *py = (const double *)bpy.buf;
    const double *sx0 = (const double *)bsx0.buf;
    const double *sy0 = (const double *)bsy0.buf;
    const double *sx1 = (const double *)bsx1.buf;
    const double *sy1 = (const double *)bsy1.buf;
    uint8_t *out = (uint8_t *)bout.buf;

    double *sb = (double *)malloc((size_t)(n_segs > 0 ? n_segs : 1) * 4 * sizeof(double));
    if (!sb) {
        PyBuffer_Release(&bpx); PyBuffer_Release(&bpy);
        PyBuffer_Release(&bsx0); PyBuffer_Release(&bsy0);
        PyBuffer_Release(&bsx1); PyBuffer_Release(&bsy1);
        PyBuffer_Release(&bout);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    double d2 = dist * dist;
    for (Py_ssize_t s = 0; s < n_segs; s++) {
        double ax = sx0[s], ay = sy0[s], bx = sx1[s], by = sy1[s];
        sb[4 * s + 0] = (ax < bx ? ax : bx) - dist;
        sb[4 * s + 1] = (ax < bx ? bx : ax) + dist;
        sb[4 * s + 2] = (ay < by ? ay : by) - dist;
        sb[4 * s + 3] = (ay < by ? by : ay) + dist;
    }
    #pragma omp parallel for schedule(static) if(n_pts >= 4096 && n_segs >= 4)
    for (Py_ssize_t k = 0; k < n_pts; k++) {
        double qx = px[k], qy = py[k];
        uint8_t hit = 0;
        for (Py_ssize_t s = 0; s < n_segs; s++) {
            if (qx < sb[4 * s + 0] || qx > sb[4 * s + 1] ||
                qy < sb[4 * s + 2] || qy > sb[4 * s + 3])
                continue;
            if (seg_dist2_le(qx, qy, sx0[s], sy0[s], sx1[s], sy1[s], d2)) {
                hit = 1;
                break;
            }
        }
        out[k] = hit;
    }
    Py_END_ALLOW_THREADS

    free(sb);
    PyBuffer_Release(&bpx); PyBuffer_Release(&bpy);
    PyBuffer_Release(&bsx0); PyBuffer_Release(&bsy0);
    PyBuffer_Release(&bsx1); PyBuffer_Release(&bsy1);
    PyBuffer_Release(&bout);
    Py_RETURN_NONE;
}

static PyObject *py_any_point_within_segments(PyObject *self, PyObject *args) {
    PyObject *px_obj, *py_obj, *sx0_obj, *sy0_obj, *sx1_obj, *sy1_obj;
    Py_ssize_t n_pts, n_segs;
    double dist;
    if (!PyArg_ParseTuple(args, "OOnOOOOn" "d",
                          &px_obj, &py_obj, &n_pts,
                          &sx0_obj, &sy0_obj, &sx1_obj, &sy1_obj, &n_segs,
                          &dist))
        return NULL;

    Py_buffer bpx, bpy, bsx0, bsy0, bsx1, bsy1;
    if (get_buf(px_obj, &bpx, 0) < 0 || get_buf(py_obj, &bpy, 0) < 0 ||
        get_buf(sx0_obj, &bsx0, 0) < 0 || get_buf(sy0_obj, &bsy0, 0) < 0 ||
        get_buf(sx1_obj, &bsx1, 0) < 0 || get_buf(sy1_obj, &bsy1, 0) < 0)
        return NULL;

    const double *px = (const double *)bpx.buf;
    const double *py = (const double *)bpy.buf;
    const double *sx0 = (const double *)bsx0.buf;
    const double *sy0 = (const double *)bsy0.buf;
    const double *sx1 = (const double *)bsx1.buf;
    const double *sy1 = (const double *)bsy1.buf;

    double *sb = (double *)malloc((size_t)(n_segs > 0 ? n_segs : 1) * 4 * sizeof(double));
    if (!sb) {
        PyBuffer_Release(&bpx); PyBuffer_Release(&bpy);
        PyBuffer_Release(&bsx0); PyBuffer_Release(&bsy0);
        PyBuffer_Release(&bsx1); PyBuffer_Release(&bsy1);
        return PyErr_NoMemory();
    }

    int found = 0;
    Py_BEGIN_ALLOW_THREADS
    double d2 = dist * dist;
    for (Py_ssize_t s = 0; s < n_segs; s++) {
        double ax = sx0[s], ay = sy0[s], bx = sx1[s], by = sy1[s];
        sb[4 * s + 0] = (ax < bx ? ax : bx) - dist;
        sb[4 * s + 1] = (ax < bx ? bx : ax) + dist;
        sb[4 * s + 2] = (ay < by ? ay : by) - dist;
        sb[4 * s + 3] = (ay < by ? by : ay) + dist;
    }
    for (Py_ssize_t k = 0; k < n_pts && !found; k++) {
        double qx = px[k], qy = py[k];
        for (Py_ssize_t s = 0; s < n_segs; s++) {
            if (qx < sb[4 * s + 0] || qx > sb[4 * s + 1] ||
                qy < sb[4 * s + 2] || qy > sb[4 * s + 3])
                continue;
            if (seg_dist2_le(qx, qy, sx0[s], sy0[s], sx1[s], sy1[s], d2)) {
                found = 1;
                break;
            }
        }
    }
    Py_END_ALLOW_THREADS

    free(sb);
    PyBuffer_Release(&bpx); PyBuffer_Release(&bpy);
    PyBuffer_Release(&bsx0); PyBuffer_Release(&bsy0);
    PyBuffer_Release(&bsx1); PyBuffer_Release(&bsy1);
    return PyBool_FromLong(found);
}

/* -------------------------------------------------------------------------
 * 15. near_lines_rows: exact C99 replacement for _near_lines with _CellRows
 * ------------------------------------------------------------------------- */
static int cmp_i64(const void *a, const void *b) {
    int64_t va = *(const int64_t *)a;
    int64_t vb = *(const int64_t *)b;
    return (va > vb) - (va < vb);
}

static PyObject *py_near_lines_rows(PyObject *self, PyObject *args) {
    PyObject *sx0_obj, *sy0_obj, *sx1_obj, *sy1_obj;
    PyObject *uy_obj, *ux_obj, *cum_obj, *start_obj, *px_obj, *py_obj;
    Py_ssize_t n_segs, n_rows, n_cols, n_cells;
    double dist;
    if (!PyArg_ParseTuple(args, "OOOOnOOOOnnOOn" "d",
                          &sx0_obj, &sy0_obj, &sx1_obj, &sy1_obj, &n_segs,
                          &uy_obj, &ux_obj, &cum_obj, &start_obj, &n_rows, &n_cols,
                          &px_obj, &py_obj, &n_cells, &dist))
        return NULL;

    Py_buffer bsx0, bsy0, bsx1, bsy1, buy, bux, bcum, bstart, bpx, bpy;
    if (get_buf(sx0_obj, &bsx0, 0) < 0 || get_buf(sy0_obj, &bsy0, 0) < 0 ||
        get_buf(sx1_obj, &bsx1, 0) < 0 || get_buf(sy1_obj, &bsy1, 0) < 0 ||
        get_buf(uy_obj, &buy, 0) < 0 || get_buf(ux_obj, &bux, 0) < 0 ||
        get_buf(cum_obj, &bcum, 0) < 0 || get_buf(start_obj, &bstart, 0) < 0 ||
        get_buf(px_obj, &bpx, 0) < 0 || get_buf(py_obj, &bpy, 0) < 0)
        return NULL;

    const double *sx0 = (const double *)bsx0.buf;
    const double *sy0 = (const double *)bsy0.buf;
    const double *sx1 = (const double *)bsx1.buf;
    const double *sy1 = (const double *)bsy1.buf;
    const double *uy = (const double *)buy.buf;
    const double *ux = (const double *)bux.buf;
    const int64_t *cum = (const int64_t *)bcum.buf;
    const int64_t *start = (const int64_t *)bstart.buf;
    const double *px = (const double *)bpx.buf;
    const double *py = (const double *)bpy.buf;

    uint8_t *seen = (uint8_t *)calloc((size_t)(n_cells > 0 ? n_cells : 1), 1);
    I64Vec hits = {NULL, 0, 0};
    int oom = (!seen);

    Py_BEGIN_ALLOW_THREADS
    double d2 = dist * dist;
    Py_ssize_t stride = n_cols + 1;
    for (Py_ssize_t s = 0; s < n_segs && !oom; s++) {
        double ax = sx0[s], ay = sy0[s], bx = sx1[s], by = sy1[s];
        double miny = ay < by ? ay : by;
        double maxy = ay < by ? by : ay;
        Py_ssize_t r0 = lower_bound_d(uy, n_rows, miny - 2.0 * dist);
        Py_ssize_t r1 = upper_bound_d(uy, n_rows, maxy + 2.0 * dist);
        if (r1 <= r0) continue;
        double west = (ax < bx ? ax : bx) - 2.0 * dist;
        double east = (ax < bx ? bx : ax) + 2.0 * dist;
        double dx = bx - ax, dy = by - ay;
        if (dy != 0.0) {
            double half = 2.0 * dist * hypot(dx, dy) / fabs(dy) + 1e-9;
            double slope = dx / dy;
            for (Py_ssize_t r = r0; r < r1 && !oom; r++) {
                double xc = ax + (uy[r] - ay) * slope;
                double lo_x = xc - half;
                if (lo_x < west) lo_x = west;
                double hi_x = xc + half;
                if (hi_x > east) hi_x = east;
                Py_ssize_t c0 = lower_bound_d(ux, n_cols, lo_x);
                Py_ssize_t c1 = upper_bound_d(ux, n_cols, hi_x);
                if (c1 <= c0) continue;
                int64_t lo_i = start[r] + cum[r * stride + c0];
                int64_t hi_i = start[r] + cum[r * stride + c1];
                for (int64_t idx = lo_i; idx < hi_i; idx++) {
                    if (!seen[idx] && seg_dist2_le(px[idx], py[idx], ax, ay, bx, by, d2)) {
                        seen[idx] = 1;
                        if (vec_push(&hits, idx) < 0) { oom = 1; break; }
                    }
                }
            }
        } else {
            Py_ssize_t c0 = lower_bound_d(ux, n_cols, west);
            Py_ssize_t c1 = upper_bound_d(ux, n_cols, east);
            if (c1 > c0) {
                for (Py_ssize_t r = r0; r < r1 && !oom; r++) {
                    int64_t lo_i = start[r] + cum[r * stride + c0];
                    int64_t hi_i = start[r] + cum[r * stride + c1];
                    for (int64_t idx = lo_i; idx < hi_i; idx++) {
                        if (!seen[idx] && seg_dist2_le(px[idx], py[idx], ax, ay, bx, by, d2)) {
                            seen[idx] = 1;
                            if (vec_push(&hits, idx) < 0) { oom = 1; break; }
                        }
                    }
                }
            }
        }
    }
    if (!oom && hits.len > 1) {
        qsort(hits.data, hits.len, sizeof(int64_t), cmp_i64);
    }
    Py_END_ALLOW_THREADS

    PyObject *ret = NULL;
    if (oom) {
        PyErr_NoMemory();
    } else {
        ret = PyBytes_FromStringAndSize(
            (const char *)hits.data, (Py_ssize_t)(hits.len * sizeof(int64_t)));
    }
    free(seen);
    free(hits.data);
    PyBuffer_Release(&bsx0); PyBuffer_Release(&bsy0);
    PyBuffer_Release(&bsx1); PyBuffer_Release(&bsy1);
    PyBuffer_Release(&buy); PyBuffer_Release(&bux);
    PyBuffer_Release(&bcum); PyBuffer_Release(&bstart);
    PyBuffer_Release(&bpx); PyBuffer_Release(&bpy);
    return ret;
}

/* -------------------------------------------------------------------------
 * 16. piece_error_stats / band_error_stats: zero-alloc C99 ErrorStats
 * ------------------------------------------------------------------------- */
static PyObject *py_piece_error_stats(PyObject *self, PyObject *args) {
    PyObject *vals_obj, *cb_obj, *samp_obj;
    Py_ssize_t n_vals, n_cells, n_times;
    if (!PyArg_ParseTuple(args, "OnOOnn",
                          &vals_obj, &n_vals, &cb_obj, &samp_obj, &n_cells, &n_times))
        return NULL;

    Py_buffer bval, bcb, bsamp;
    if (get_buf(vals_obj, &bval, 0) < 0 || get_buf(cb_obj, &bcb, 0) < 0 ||
        get_buf(samp_obj, &bsamp, 0) < 0)
        return NULL;

    const int64_t *vals = (const int64_t *)bval.buf;
    const int64_t *cb = (const int64_t *)bcb.buf;
    const double *samp = (const double *)bsamp.buf;

    double abs_sum = 0.0, signed_sum = 0.0, worst = 0.0;
    Py_ssize_t count = 0;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n_cells; i++) {
        int64_t b = cb[i];
        if (b < 0 || b >= n_vals) continue;
        double v = (double)vals[b];
        const double *row = samp + i * n_times;
        for (Py_ssize_t t = 0; t < n_times; t++) {
            double e = v - row[t];
            double ae = fabs(e);
            abs_sum += ae;
            signed_sum += e;
            if (ae > worst) worst = ae;
        }
        count += n_times;
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bval); PyBuffer_Release(&bcb); PyBuffer_Release(&bsamp);
    return Py_BuildValue("(dddn)", abs_sum, signed_sum, worst, count);
}

static PyObject *py_band_error_stats(PyObject *self, PyObject *args) {
    PyObject *cb_obj, *samp_obj;
    Py_ssize_t target_band, n_cells, n_times;
    double val;
    if (!PyArg_ParseTuple(args, "dOnOnn",
                          &val, &cb_obj, &target_band, &samp_obj, &n_cells, &n_times))
        return NULL;

    Py_buffer bcb, bsamp;
    if (get_buf(cb_obj, &bcb, 0) < 0 || get_buf(samp_obj, &bsamp, 0) < 0)
        return NULL;

    const int64_t *cb = (const int64_t *)bcb.buf;
    const double *samp = (const double *)bsamp.buf;

    double abs_sum = 0.0, signed_sum = 0.0, worst = 0.0;
    Py_ssize_t count = 0;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n_cells; i++) {
        if (cb[i] != target_band) continue;
        const double *row = samp + i * n_times;
        for (Py_ssize_t t = 0; t < n_times; t++) {
            double e = val - row[t];
            double ae = fabs(e);
            abs_sum += ae;
            signed_sum += e;
            if (ae > worst) worst = ae;
        }
        count += n_times;
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bcb); PyBuffer_Release(&bsamp);
    return Py_BuildValue("(dddn)", abs_sum, signed_sum, worst, count);
}

/* -------------------------------------------------------------------------
 * 17. poly_mask_grid: exact scanline PIP over a dense increasing (ny, nx) grid
 *     out_mask[r * nx + c]: 0 = outside, 1 = inside, 2 = doubt (ask GEOS)
 * ------------------------------------------------------------------------- */
static PyObject *py_poly_mask_grid(PyObject *self, PyObject *args) {
    PyObject *x0_obj, *y0_obj, *x1_obj, *y1_obj, *vx_obj, *vy_obj;
    PyObject *ux_obj, *uy_obj, *out_obj;
    Py_ssize_t n_edges, n_verts, n_rows, n_cols;
    double edge_deg;

    if (!PyArg_ParseTuple(args, "OOOOOOnnOOnndO",
                          &x0_obj, &y0_obj, &x1_obj, &y1_obj, &vx_obj, &vy_obj,
                          &n_edges, &n_verts,
                          &ux_obj, &uy_obj, &n_rows, &n_cols, &edge_deg, &out_obj))
        return NULL;

    Py_buffer bx0, by0, bx1, by1, bvx, bvy, bux, buy, bout;
    if (get_buf(x0_obj, &bx0, 0) < 0 || get_buf(y0_obj, &by0, 0) < 0 ||
        get_buf(x1_obj, &bx1, 0) < 0 || get_buf(y1_obj, &by1, 0) < 0 ||
        get_buf(vx_obj, &bvx, 0) < 0 || get_buf(vy_obj, &bvy, 0) < 0 ||
        get_buf(ux_obj, &bux, 0) < 0 || get_buf(uy_obj, &buy, 0) < 0 ||
        get_buf(out_obj, &bout, 1) < 0)
        return NULL;

    const double *x0 = (const double *)bx0.buf;
    const double *y0 = (const double *)by0.buf;
    const double *x1 = (const double *)bx1.buf;
    const double *y1 = (const double *)by1.buf;
    const double *vx = (const double *)bvx.buf;
    const double *vy = (const double *)bvy.buf;
    const double *ux = (const double *)bux.buf;
    const double *uy = (const double *)buy.buf;
    uint8_t *out = (uint8_t *)bout.buf;

    Py_ssize_t total = n_rows * n_cols;
    uint8_t *flips = (uint8_t *)calloc((size_t)(total + 1), 1);
    if (!flips) {
        PyBuffer_Release(&bx0); PyBuffer_Release(&by0);
        PyBuffer_Release(&bx1); PyBuffer_Release(&by1);
        PyBuffer_Release(&bvx); PyBuffer_Release(&bvy);
        PyBuffer_Release(&bux); PyBuffer_Release(&buy);
        PyBuffer_Release(&bout);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    memset(out, 0, (size_t)total);

    for (Py_ssize_t e = 0; e < n_edges; e++) {
        double ay = y0[e], by = y1[e];
        if (ay == by) continue;
        double lo_y = ay < by ? ay : by;
        double hi_y = ay < by ? by : ay;
        Py_ssize_t ra = lower_bound_d(uy, n_rows, lo_y);
        Py_ssize_t rb = lower_bound_d(uy, n_rows, hi_y);
        if (rb <= ra) continue;
        double ax = x0[e], bx = x1[e];
        double slope = (bx - ax) / (by - ay);
        for (Py_ssize_t r = ra; r < rb; r++) {
            double xc = ax + (uy[r] - ay) * slope;
            Py_ssize_t cl = upper_bound_d(ux, n_cols, xc - edge_deg);
            Py_ssize_t cr = lower_bound_d(ux, n_cols, xc + edge_deg);
            if (cr < n_cols) {
                flips[r * n_cols + cr] ^= 1;
            }
            for (Py_ssize_t c = cl; c < cr; c++) {
                out[r * n_cols + c] = 2;
            }
        }
    }

    /* Corners on a row */
    int any_on = 0;
    for (Py_ssize_t i = 0; i < n_verts; i++) {
        Py_ssize_t r = lower_bound_d(uy, n_rows, vy[i]);
        if (r < n_rows && uy[r] == vy[i]) {
            any_on = 1;
            Py_ssize_t c0 = lower_bound_d(ux, n_cols, vx[i] - edge_deg);
            Py_ssize_t c1 = upper_bound_d(ux, n_cols, vx[i] + edge_deg);
            for (Py_ssize_t c = c0; c < c1; c++) {
                out[r * n_cols + c] = 2;
            }
        }
    }

    /* Horizontal edges on a row */
    if (any_on) {
        for (Py_ssize_t e = 0; e < n_edges; e++) {
            if (y0[e] != y1[e]) continue;
            Py_ssize_t r = lower_bound_d(uy, n_rows, y0[e]);
            if (r < n_rows && uy[r] == y0[e]) {
                double lx = x0[e] < x1[e] ? x0[e] : x1[e];
                double rx = x0[e] < x1[e] ? x1[e] : x0[e];
                Py_ssize_t c0 = lower_bound_d(ux, n_cols, lx - edge_deg);
                Py_ssize_t c1 = upper_bound_d(ux, n_cols, rx + edge_deg);
                for (Py_ssize_t c = c0; c < c1; c++) {
                    out[r * n_cols + c] = 2;
                }
            }
        }
    }

    for (Py_ssize_t r = 0; r < n_rows; r++) {
        uint8_t parity = 0;
        Py_ssize_t row = r * n_cols;
        for (Py_ssize_t c = 0; c < n_cols; c++) {
            parity ^= flips[row + c];
            if (out[row + c] != 2) {
                out[row + c] = parity;
            }
        }
    }
    Py_END_ALLOW_THREADS

    free(flips);
    PyBuffer_Release(&bx0); PyBuffer_Release(&by0);
    PyBuffer_Release(&bx1); PyBuffer_Release(&by1);
    PyBuffer_Release(&bvx); PyBuffer_Release(&bvy);
    PyBuffer_Release(&bux); PyBuffer_Release(&buy);
    PyBuffer_Release(&bout);
    Py_RETURN_NONE;
}

/* -------------------------------------------------------------------------
 * 18. bilinear_refine: single-pass C99 bilinear supersampling of (ny, nx)
 *     into ((ny-1)*factor+1, (nx-1)*factor+1) with zero temporaries
 * ------------------------------------------------------------------------- */
static PyObject *py_bilinear_refine(PyObject *self, PyObject *args) {
    PyObject *arr_obj, *out_obj;
    Py_ssize_t ny, nx, factor;
    if (!PyArg_ParseTuple(args, "OnnnO", &arr_obj, &ny, &nx, &factor, &out_obj))
        return NULL;

    Py_buffer barr, bout;
    if (get_buf(arr_obj, &barr, 0) < 0 || get_buf(out_obj, &bout, 1) < 0)
        return NULL;

    const double *arr = (const double *)barr.buf;
    double *out = (double *)bout.buf;

    Py_BEGIN_ALLOW_THREADS
    Py_ssize_t out_ny = (ny - 1) * factor + 1;
    Py_ssize_t out_nx = (nx - 1) * factor + 1;
    double inv_f = 1.0 / (double)factor;
    for (Py_ssize_t oy = 0; oy < out_ny; oy++) {
        Py_ssize_t y0 = oy / factor;
        Py_ssize_t ry = oy - y0 * factor;
        if (y0 >= ny - 1) {
            y0 = ny - 2;
            ry = factor;
        }
        double wy = (double)ry * inv_f;
        double omy = 1.0 - wy;
        const double *r0 = arr + y0 * nx;
        const double *r1 = r0 + nx;
        double *dst = out + oy * out_nx;
        for (Py_ssize_t ox = 0; ox < out_nx; ox++) {
            Py_ssize_t x0 = ox / factor;
            Py_ssize_t rx = ox - x0 * factor;
            if (x0 >= nx - 1) {
                x0 = nx - 2;
                rx = factor;
            }
            double wx = (double)rx * inv_f;
            double omx = 1.0 - wx;
            double h0 = r0[x0] * omx + r0[x0 + 1] * wx;
            double h1 = r1[x0] * omx + r1[x0 + 1] * wx;
            dst[ox] = h0 * omy + h1 * wy;
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&barr);
    PyBuffer_Release(&bout);
    Py_RETURN_NONE;
}

/* Module registration */
static PyMethodDef FastMethods[] = {
    {"chamfer_distance", py_chamfer_distance, METH_VARARGS, "Exact 8-neighbour chamfer distance."},
    {"connected_components", py_connected_components, METH_VARARGS, "4-neighbour connected components."},
    {"bin_value_costs", py_bin_value_costs, METH_VARARGS, "Per-bin MAE costs over integer values."},
    {"banding_dp", py_banding_dp, METH_VARARGS, "Exact banding dynamic programme."},
    {"slab_stats", py_slab_stats, METH_VARARGS, "Per-slab extrema and sums with margin dilation."},
    {"strip_table", py_strip_table, METH_VARARGS, "Exact strip dynamic programme."},
    {"low_centres_min", py_low_centres_min, METH_VARARGS, "Separable 2D sliding-window min test."},
    {"tuned_centres_score", py_tuned_centres_score, METH_VARARGS, "Batch score circle centres."},
    {"poly_inside_rows", py_poly_inside_rows, METH_VARARGS, "Scanline point-in-polygon over _CellRows."},
    {"snap_grid_prefilter", py_snap_grid_prefilter, METH_VARARGS, "Sound grid feasibility pre-filter."},
    {"fit_circles_chain", py_fit_circles_chain, METH_VARARGS, "Exact DP for fit_circles."},
    {"bilinear_uniform", py_bilinear_uniform, METH_VARARGS, "Fast uniform-grid bilinear interpolation."},
    {"points_in_poly", py_points_in_poly, METH_VARARGS, "Exact ray-casting PIP with boundary doubt flag."},
    {"points_within_segments", py_points_within_segments, METH_VARARGS, "Exact point-to-segment distance mask."},
    {"any_point_within_segments", py_any_point_within_segments, METH_VARARGS, "Early-exit point-to-segment distance test."},
    {"near_lines_rows", py_near_lines_rows, METH_VARARGS, "Cells near line segments using _CellRows."},
    {"piece_error_stats", py_piece_error_stats, METH_VARARGS, "Zero-alloc piece error statistics."},
    {"band_error_stats", py_band_error_stats, METH_VARARGS, "Zero-alloc single-band error statistics."},
    {"poly_mask_grid", py_poly_mask_grid, METH_VARARGS, "Exact scanline PIP over a dense rectangular grid."},
    {"bilinear_refine", py_bilinear_refine, METH_VARARGS, "Single-pass bilinear grid supersampling."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef fastmodule = {
    PyModuleDef_HEAD_INIT,
    "_fast",
    "C99 + OpenMP hot kernels for areaqnh.",
    -1,
    FastMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__fast(void) {
    return PyModule_Create(&fastmodule);
}
