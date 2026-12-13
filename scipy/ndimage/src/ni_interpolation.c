/* Copyright (C) 2003-2005 Peter J. Verveer
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above
 *    copyright notice, this list of conditions and the following
 *    disclaimer in the documentation and/or other materials provided
 *    with the distribution.
 *
 * 3. The name of the author may not be used to endorse or promote
 *    products derived from this software without specific prior
 *    written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS
 * OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
 * GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "ni_support.h"
#include "ni_interpolation.h"
#include "ni_splines.h"
#include <stdlib.h>
#include <math.h>


/* map a coordinate outside the borders, according to the requested
     boundary condition: */
static double
map_coordinate(double in, npy_intp len, int mode)
{
    if (in < 0) {
        switch (mode) {
        case NI_EXTEND_MIRROR:
            if (len <= 1) {
                in = 0;
            } else {
                double sz2 = 2.0 * len - 2;
                in = fmod(in, sz2);
                in = in <= 1 - len ? in + sz2 : -in;
            }
            break;
        case NI_EXTEND_REFLECT:
            if (len <= 1) {
                in = 0;
            } else {
                double sz2 = 2.0 * len;
                if (in < -sz2)
                    in = fmod(in, sz2);
                // -1e-15 check to avoid possibility that: (-in - 1) == -1
                in = in < -len ? in + sz2 : (in > -1e-15 ? 1e-15 : -in) - 1;
            }
            break;
        case NI_EXTEND_WRAP:
            if (len <= 1) {
                in = 0;
            } else {
                npy_intp sz = len - 1;
                // Negative multiples map to the overlapping last endpoint.
                in = fmod(in, sz) + sz;
            }
            break;
        case NI_EXTEND_GRID_WRAP:
            if (len <= 1) {
                in = 0;
            } else {
                in = fmod(in, len);
                if (in < 0)
                    in += len;
            }
            break;
        case NI_EXTEND_NEAREST:
            in = 0;
            break;
        case NI_EXTEND_CONSTANT:
            in = -1;
            break;
        }
    } else if (in > len-1) {
        switch (mode) {
        case NI_EXTEND_MIRROR:
            if (len <= 1) {
                in = 0;
            } else {
                double sz2 = 2.0 * len - 2;
                in = fmod(in, sz2);
                if (in >= len)
                    in = sz2 - in;
            }
            break;
        case NI_EXTEND_REFLECT:
            if (len <= 1) {
                in = 0;
            } else {
                double sz2 = 2.0 * len;
                in = fmod(in, sz2);
                if (in >= len)
                    in = sz2 - in - 1;
            }
            break;
        case NI_EXTEND_WRAP:
            if (len <= 1) {
                in = 0;
            } else {
                npy_intp sz = len - 1;
                in = fmod(in, sz);
            }
            break;
        case NI_EXTEND_GRID_WRAP:
            if (len <= 1) {
                in = 0;
            } else {
                in = fmod(in, len);
            }
            break;
        case NI_EXTEND_NEAREST:
            in = len - 1;
            break;
        case NI_EXTEND_CONSTANT:
            in = -1;
            break;
        }
    }

    return in;
}

#define BUFFER_SIZE 256000
#define TOLERANCE 1e-15


/* one-dimensional spline filter: */
int NI_SplineFilter1D(PyArrayObject *input, int order, int axis,
                      NI_ExtendMode mode, PyArrayObject *output)
{
    int npoles = 0, more;
    npy_intp kk, lines, len;
    double *buffer = NULL, poles[MAX_SPLINE_FILTER_POLES];
    NI_LineBuffer iline_buffer, oline_buffer;
    NPY_BEGIN_THREADS_DEF;

    len = PyArray_NDIM(input) > 0 ? PyArray_DIM(input, axis) : 1;
    if (len < 1)
        goto exit;

    /* these are used in the spline filter calculation below: */
    if (get_filter_poles(order, &npoles, poles)) {
        goto exit;
    }

    /* allocate an initialize the line buffer, only a single one is used,
         because the calculation is in-place: */
    lines = -1;
    if (!NI_AllocateLineBuffer(input, axis, 0, 0, &lines, BUFFER_SIZE,
                               &buffer)) {
        goto exit;
    }
    if (!NI_InitLineBuffer(input, axis, 0, 0, lines, buffer,
                           NI_EXTEND_DEFAULT, 0.0, &iline_buffer)) {
        goto exit;
    }
    if (!NI_InitLineBuffer(output, axis, 0, 0, lines, buffer,
                           NI_EXTEND_DEFAULT, 0.0, &oline_buffer)) {
        goto exit;
    }
    NPY_BEGIN_THREADS;

    /* iterate over all the array lines: */
    do {
        /* copy lines from array to buffer: */
        if (!NI_ArrayToLineBuffer(&iline_buffer, &lines, &more)) {
            goto exit;
        }
        /* iterate over the lines in the buffer: */
        for(kk = 0; kk < lines; kk++) {
            /* get line: */
            double *ln = NI_GET_LINE(iline_buffer, kk);
            /* spline filter: */
            if (len > 1) {
                apply_filter(ln, len, poles, npoles, mode);
            }
        }

        /* copy lines from buffer to array: */
        if (!NI_LineBufferToArray(&oline_buffer)) {
            goto exit;
        }
    } while(more);

 exit:
    NPY_END_THREADS;
    PyMem_RawFree(buffer);
    return PyErr_Occurred() ? 0 : 1;
}

/* copy row of coordinate array from location at _p to _coor */
#define CASE_MAP_COORDINATES(_TYPE, _type, _p, _coor, _rank, _stride) \
case _TYPE:                                                           \
{                                                                     \
    npy_intp _hh;                                                     \
    for (_hh = 0; _hh < _rank; ++_hh) {                               \
        _coor[_hh] = *(_type *)_p;                                    \
        _p += _stride;                                                \
    }                                                                 \
}                                                                     \
break

#define CASE_INTERP_COEFF(_TYPE, _type, _coeff, _pi, _idx) \
case _TYPE:                                                \
    _coeff = *(_type *)(_pi + _idx);                       \
    break

#define CASE_INTERP_OUT(_TYPE, _type, _po, _t) \
case _TYPE:                                    \
    *(_type *)_po = (_type)_t;                 \
    break

#define CASE_INTERP_OUT_UINT(_TYPE, _type, _po, _t)  \
case NPY_##_TYPE:                                    \
    _t = _t > 0 ? _t + 0.5 : 0;                      \
    _t = _t > NPY_MAX_##_TYPE ? NPY_MAX_##_TYPE : t; \
    _t = _t < 0 ? 0 : t;                             \
    *(_type *)_po = (_type)_t;                       \
    break

#define CASE_INTERP_OUT_INT(_TYPE, _type, _po, _t)   \
case NPY_##_TYPE:                                    \
    _t = _t > 0 ? _t + 0.5 : _t - 0.5;               \
    _t = _t > NPY_MAX_##_TYPE ? NPY_MAX_##_TYPE : t; \
    _t = _t < NPY_MIN_##_TYPE ? NPY_MIN_##_TYPE : t; \
    *(_type *)_po = (_type)_t;                       \
    break

int _get_spline_boundary_mode(int mode);

/*
 * Fast path for 2-D affine transforms (the `rotate` case, gh-19369).
 *
 * The generic loop in NI_GeometricTransform is written for arbitrary
 * rank, arbitrary mapping and arbitrary strides: per output pixel it
 * recomputes the input coordinate from the output iterator, calls
 * map_coordinate() per axis, calls get_spline_interpolation_weights()
 * per axis, then walks a heap-allocated (order+1)^rank footprint table
 * (fcoordinates/foffsets) with a runtime switch on the input and output
 * dtypes.  For the common 2-D affine case -- contiguous input and
 * output, orders 0, 1 and 3 -- all of that can be specialised:
 *
 *   - input coordinates are evaluated directly per pixel (no output
 *     iterator state to maintain);
 *   - spline weights are computed inline (same formulas as
 *     get_spline_interpolation_weights, including the
 *     "last weight = 1 - sum(others)" convention, so results are
 *     bit-identical to the generic path);
 *   - the footprint is unrolled (1, 2x2 or 4x4 taps) with direct
 *     pointer arithmetic instead of table lookups;
 *   - pixels whose footprint lies fully inside the input take an
 *     interior path with no boundary mapping at all; pixels near the
 *     border fall back to per-tap map_coordinate() with the same
 *     spline_mode the generic code uses, so every boundary mode
 *     (constant, nearest, reflect, mirror, wrap, grid-wrap) keeps its
 *     exact current semantics.
 *
 * NI_EXTEND_GRID_CONSTANT is deliberately not handled here: its
 * per-tap cval substitution does not fit the interior/edge split, and
 * the generic loop remains correct for it.  Any case this function
 * does not handle returns 0 and the caller falls through to the
 * generic loop, so correctness never depends on this path.
 *
 * Coordinates are evaluated directly (not accumulated) so that
 * exact-.5 ties round identically to the generic loop; see the
 * comment at the coordinate computation in NI_GeometricTransform2D.
 */

/* Spline weights for one axis, identical formulas to
 * get_spline_interpolation_weights() in ni_splines.c.  `cc` is the
 * (already boundary-mapped) coordinate. */
static void
_ni_weights_1d(double cc, int order, double *w)
{
    double x, y, z;
    if (order == 1) {
        x = cc - floor(cc);
        w[0] = 1.0 - x;
        w[1] = x;
        return;
    }
    /* order == 3 */
    x = cc - floor(cc);
    y = x;
    z = 1.0 - x;
    w[1] = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0;
    w[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
    w[0] = z * z * z / 6.0;
    w[3] = 1.0 - w[0] - w[1] - w[2];
}

/* Map one footprint index along one axis, mirroring map_coordinate()
 * for integer-valued inputs.  Only called for taps near the border. */
static npy_intp
_ni_map_index(npy_intp idx, npy_intp len, int spline_mode)
{
    return (npy_intp)map_coordinate((double)idx, len, spline_mode);
}

/* Load one input sample as double.  The switch is on the input type
 * enum, resolved once per call (not per pixel). */
static double
_ni_load(const char *pi, npy_intp idx, int type_num)
{
    switch (type_num) {
    case NPY_BOOL:     return (double)*(const npy_bool *)(pi + idx);
    case NPY_UBYTE:    return (double)*(const npy_ubyte *)(pi + idx);
    case NPY_USHORT:   return (double)*(const npy_ushort *)(pi + idx);
    case NPY_UINT:     return (double)*(const npy_uint *)(pi + idx);
    case NPY_ULONG:    return (double)*(const npy_ulong *)(pi + idx);
    case NPY_ULONGLONG:return (double)*(const npy_ulonglong *)(pi + idx);
    case NPY_BYTE:     return (double)*(const npy_byte *)(pi + idx);
    case NPY_SHORT:    return (double)*(const npy_short *)(pi + idx);
    case NPY_INT:      return (double)*(const npy_int *)(pi + idx);
    case NPY_LONG:     return (double)*(const npy_long *)(pi + idx);
    case NPY_LONGLONG: return (double)*(const npy_longlong *)(pi + idx);
    case NPY_FLOAT:    return (double)*(const npy_float *)(pi + idx);
    case NPY_DOUBLE:   return *(const npy_double *)(pi + idx);
    default:           return 0.0; /* unreachable: checked by caller */
    }
}

/* Store one output sample, replicating CASE_INTERP_OUT* rounding:
 * unsigned types round half up and clamp to [0, MAX]; signed types
 * round half away from zero and clamp to [MIN, MAX]; float types are
 * a plain cast.  The switch is on the output type enum, resolved
 * once per call. */
static void
_ni_store(char *po, double t, int type_num)
{
    switch (type_num) {
    case NPY_BOOL:  *(npy_bool *)po = (npy_bool)t; break;
    case NPY_UBYTE: {
        double v = t > 0 ? t + 0.5 : 0;
        v = v > NPY_MAX_UBYTE ? NPY_MAX_UBYTE : v;
        v = v < 0 ? 0 : v;
        *(npy_ubyte *)po = (npy_ubyte)v;
        break;
    }
    case NPY_USHORT: {
        double v = t > 0 ? t + 0.5 : 0;
        v = v > NPY_MAX_USHORT ? NPY_MAX_USHORT : v;
        v = v < 0 ? 0 : v;
        *(npy_ushort *)po = (npy_ushort)v;
        break;
    }
    case NPY_UINT: {
        double v = t > 0 ? t + 0.5 : 0;
        v = v > NPY_MAX_UINT ? NPY_MAX_UINT : v;
        v = v < 0 ? 0 : v;
        *(npy_uint *)po = (npy_uint)v;
        break;
    }
    case NPY_ULONG: {
        double v = t > 0 ? t + 0.5 : 0;
        v = v > NPY_MAX_ULONG ? NPY_MAX_ULONG : v;
        v = v < 0 ? 0 : v;
        *(npy_ulong *)po = (npy_ulong)v;
        break;
    }
    case NPY_ULONGLONG: {
        double v = t > 0 ? t + 0.5 : 0;
        v = v > NPY_MAX_ULONGLONG ? NPY_MAX_ULONGLONG : v;
        v = v < 0 ? 0 : v;
        *(npy_ulonglong *)po = (npy_ulonglong)v;
        break;
    }
    case NPY_BYTE: {
        double v = t > 0 ? t + 0.5 : t - 0.5;
        v = v > NPY_MAX_BYTE ? NPY_MAX_BYTE : v;
        v = v < NPY_MIN_BYTE ? NPY_MIN_BYTE : v;
        *(npy_byte *)po = (npy_byte)v;
        break;
    }
    case NPY_SHORT: {
        double v = t > 0 ? t + 0.5 : t - 0.5;
        v = v > NPY_MAX_SHORT ? NPY_MAX_SHORT : v;
        v = v < NPY_MIN_SHORT ? NPY_MIN_SHORT : v;
        *(npy_short *)po = (npy_short)v;
        break;
    }
    case NPY_INT: {
        double v = t > 0 ? t + 0.5 : t - 0.5;
        v = v > NPY_MAX_INT ? NPY_MAX_INT : v;
        v = v < NPY_MIN_INT ? NPY_MIN_INT : v;
        *(npy_int *)po = (npy_int)v;
        break;
    }
    case NPY_LONG: {
        double v = t > 0 ? t + 0.5 : t - 0.5;
        v = v > NPY_MAX_LONG ? NPY_MAX_LONG : v;
        v = v < NPY_MIN_LONG ? NPY_MIN_LONG : v;
        *(npy_long *)po = (npy_long)v;
        break;
    }
    case NPY_LONGLONG: {
        double v = t > 0 ? t + 0.5 : t - 0.5;
        v = v > NPY_MAX_LONGLONG ? NPY_MAX_LONGLONG : v;
        v = v < NPY_MIN_LONGLONG ? NPY_MIN_LONGLONG : v;
        *(npy_longlong *)po = (npy_longlong)v;
        break;
    }
    case NPY_FLOAT:  *(npy_float *)po = (npy_float)t; break;
    case NPY_DOUBLE: *(npy_double *)po = t; break;
    default: break; /* unreachable: checked by caller */
    }
}

static int
_ni_type_supported(int type_num)
{
    switch (type_num) {
    case NPY_BOOL: case NPY_UBYTE: case NPY_USHORT: case NPY_UINT:
    case NPY_ULONG: case NPY_ULONGLONG: case NPY_BYTE: case NPY_SHORT:
    case NPY_INT: case NPY_LONG: case NPY_LONGLONG: case NPY_FLOAT:
    case NPY_DOUBLE:
        return 1;
    default:
        return 0;
    }
}

/*
 * 2-D affine fast path.  Returns 1 if the transform was completed,
 * 0 if the caller should fall through to the generic loop (unsupported
 * configuration).  Assumes the GIL is released (NPY_BEGIN_THREADS
 * active), like the generic loop.  On a non-finite input coordinate
 * it sets the same ValueError as the generic loop and returns 1 with
 * PyErr set (the caller checks PyErr_Occurred()).
 */
/* The generic loop accumulates coeff * wy * wx with separate
 * multiply and add operations.  Compilers may contract those into
 * fused multiply-adds (FMA), which keeps the product unrounded and
 * can differ by 1 ulp -- enough to flip integer rounding when the
 * exact value lands on .5 (common for order 3 at integer
 * coordinates, where the weights are sixths).  Disable contraction
 * for this function so results match the generic loop bit for bit.
 * (SciPy's meson build does not enable -ffast-math, so this pragma
 * only needs to counter the default -ffp-contract=fast.) */
#if defined(__clang__)
#pragma clang fp contract=off
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
static int
NI_GeometricTransform2D(PyArrayObject *input, PyArrayObject *matrix_ar,
                        PyArrayObject *shift_ar, PyArrayObject *output,
                        int order, int mode, double cval, int nprepad)
{
    const char *pi = (const char *)PyArray_DATA(input);
    char *po = (char *)PyArray_DATA(output);
    const npy_double *matrix = (const npy_double *)PyArray_DATA(matrix_ar);
    const npy_double *shift = (const npy_double *)PyArray_DATA(shift_ar);
    const npy_intp H = PyArray_DIM(input, 0);
    const npy_intp W = PyArray_DIM(input, 1);
    const npy_intp OH = PyArray_DIM(output, 0);
    const npy_intp OW = PyArray_DIM(output, 1);
    const npy_intp istride0 = PyArray_STRIDE(input, 0);
    const npy_intp istride1 = PyArray_STRIDE(input, 1);
    const npy_intp ostride0 = PyArray_STRIDE(output, 0);
    const npy_intp ostride1 = PyArray_STRIDE(output, 1);
    const int itype = PyArray_TYPE(input);
    const int otype = PyArray_TYPE(output);
    const int spline_mode = _get_spline_boundary_mode(mode);
    const double m00 = matrix[0], m01 = matrix[1];
    const double m10 = matrix[2], m11 = matrix[3];
    const double s0 = shift[0] + nprepad;
    const double s1 = shift[1] + nprepad;
    const npy_intp ntaps = order + 1;
    npy_intp oy, ox;

    if (order != 0 && order != 1 && order != 3)
        return 0;
    if (mode == NI_EXTEND_GRID_CONSTANT)
        return 0;
    if (!_ni_type_supported(itype) || !_ni_type_supported(otype))
        return 0;
    /* The generic loop rejects non-finite coordinates; the fast path
     * checks the same condition per pixel below. */

    for (oy = 0; oy < OH; oy++) {
        char *orow = po + oy * ostride0;
        for (ox = 0; ox < OW; ox++) {
            /* Direct (non-incremental) coordinate evaluation, in the
             * same order as the generic loop (shift + sum over output
             * coordinates), so that ties at exact .5 coordinates --
             * where floor(cc + 0.5) decides the nearest tap for
             * order 0 and the weights for order 1 -- round identically.
             * Incremental accumulation drifts by ~1 ulp and flips
             * those ties. */
            double cy = s0 + m00 * (double)oy + m01 * (double)ox;
            double cx = s1 + m10 * (double)oy + m11 * (double)ox;
            double my, mx, t = 0.0;
            char *po_px = orow + ox * ostride1;
            if (!isfinite(cy) || !isfinite(cx)) {
                /* Non-finite coordinates: the generic loop raises
                 * ValueError("coordinates must be finite").  Rather
                 * than duplicating its GIL/error dance here (the
                 * caller released the GIL and will release it again
                 * at its exit label), bail out and let the generic
                 * loop handle it.  Pixels already written are
                 * overwritten identically by the generic loop, and
                 * the error is raised before any output is returned,
                 * so this is unobservable. */
                return 0;
            }
            /* Replicate the generic coordinate handling exactly:
             * for most modes the coordinate is first mapped with the
             * *user* mode (constant maps out-of-range to -1, which
             * short-circuits below); for NI_EXTEND_NEAREST (and
             * grid-constant, excluded above) the generic code instead
             * clamps the coordinate into [-order-1, len+order+1]
             * before computing weights and footprint, and only then
             * maps individual taps with spline_mode.  The clamp bound
             * (len + order + 1) is reproduced exactly: it determines
             * the weights for far-outside pixels. */
            if (mode == NI_EXTEND_NEAREST) {
                my = fmax(cy, -order - 1.0);
                my = fmin(my, (double)H + order + 1.0);
                mx = fmax(cx, -order - 1.0);
                mx = fmin(mx, (double)W + order + 1.0);
            } else {
                my = map_coordinate(cy, H, mode);
                mx = map_coordinate(cx, W, mode);
            }
            if (mode != NI_EXTEND_NEAREST &&
                (!(my > -1.0) || !(mx > -1.0))) {
                _ni_store(po_px, cval, otype);
                continue;
            }
            if (order == 0) {
                npy_intp iy = (npy_intp)floor(my + 0.5);
                npy_intp ix = (npy_intp)floor(mx + 0.5);
                if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                    t = _ni_load(pi, iy * istride0 + ix * istride1, itype);
                } else {
                    iy = _ni_map_index(iy, H, spline_mode);
                    ix = _ni_map_index(ix, W, spline_mode);
                    t = _ni_load(pi, iy * istride0 + ix * istride1, itype);
                }
                _ni_store(po_px, t, otype);
                continue;
            }
            {
                double wy[4], wx[4];
                npy_intp y0, x0, j, i;
                _ni_weights_1d(my, order, wy);
                _ni_weights_1d(mx, order, wx);
                if (order & 1) {
                    y0 = (npy_intp)floor(my) - order / 2;
                    x0 = (npy_intp)floor(mx) - order / 2;
                } else {
                    y0 = (npy_intp)floor(my + 0.5) - order / 2;
                    x0 = (npy_intp)floor(mx + 0.5) - order / 2;
                }
                if (y0 >= 0 && y0 + order < H && x0 >= 0 && x0 + order < W) {
                    /* Interior: footprint fully inside, no mapping.
                     * Accumulation order matches the generic loop:
                     * taps are visited in row-major order (last axis
                     * fastest) and each term is coeff * weight_y *
                     * weight_x, summed left to right.  A separable
                     * (row-then-column) reduction reassociates the
                     * products and can differ by 1 ulp, which flips
                     * integer rounding at exact .5 values. */
                    if (order == 1) {
                        t = _ni_load(pi, y0 * istride0 + x0 * istride1, itype) * wy[0] * wx[0]
                          + _ni_load(pi, y0 * istride0 + (x0 + 1) * istride1, itype) * wy[0] * wx[1]
                          + _ni_load(pi, (y0 + 1) * istride0 + x0 * istride1, itype) * wy[1] * wx[0]
                          + _ni_load(pi, (y0 + 1) * istride0 + (x0 + 1) * istride1, itype) * wy[1] * wx[1];
                    } else { /* order == 3 */
                        for (j = 0; j < ntaps; j++) {
                            const npy_intp base = (y0 + j) * istride0 + x0 * istride1;
                            /* One tap at a time, in the generic loop's
                             * order: t += ((coeff * wy) * wx).  Writing
                             * the four taps of a row as a single
                             * a+b+c+d expression lets the compiler
                             * reassociate the additions, which differs
                             * by 1 ulp at exact-.5 values. */
                            t += _ni_load(pi, base, itype) * wy[j] * wx[0];
                            t += _ni_load(pi, base + istride1, itype) * wy[j] * wx[1];
                            t += _ni_load(pi, base + 2 * istride1, itype) * wy[j] * wx[2];
                            t += _ni_load(pi, base + 3 * istride1, itype) * wy[j] * wx[3];
                        }
                    }
                } else {
                    /* Edge: map each tap with spline_mode, exactly as
                     * the generic loop does via edge_offsets. */
                    for (j = 0; j < ntaps; j++) {
                        const npy_intp yy = _ni_map_index(y0 + j, H, spline_mode);
                        for (i = 0; i < ntaps; i++) {
                            const npy_intp xx = _ni_map_index(x0 + i, W, spline_mode);
                            t += _ni_load(pi, yy * istride0 + xx * istride1, itype) * wy[j] * wx[i];
                        }
                    }
                }
                _ni_store(po_px, t, otype);
            }
        }
    }
    return 1;
}

int _get_spline_boundary_mode(int mode)
{
    if ((mode == NI_EXTEND_CONSTANT) || (mode == NI_EXTEND_WRAP))
        // Modes without an analytic prefilter or explicit prepadding use
        // mirror extension.
        return NI_EXTEND_MIRROR;
    return mode;
}

int
NI_GeometricTransform(PyArrayObject *input, int (*map)(npy_intp*, double*,
                int, int, void*), void* map_data, PyArrayObject* matrix_ar,
                PyArrayObject* shift_ar, PyArrayObject *coordinates,
                PyArrayObject *output, int order, int mode, double cval,
                int nprepad)
{
    char *po, *pi, *pc = NULL;
    npy_intp **edge_offsets = NULL, **data_offsets = NULL, filter_size;
    char **edge_grid_const = NULL;
    npy_intp ftmp[NPY_MAXDIMS], *fcoordinates = NULL, *foffsets = NULL;
    npy_intp cstride = 0, kk, hh, ll, jj;
    npy_intp size;
    double **splvals = NULL, icoor[NPY_MAXDIMS] = {0}, tmp;
    npy_intp idimensions[NPY_MAXDIMS], istrides[NPY_MAXDIMS];
    NI_Iterator io, ic;
    npy_double *matrix = matrix_ar ? (npy_double*)PyArray_DATA(matrix_ar) : NULL;
    npy_double *shift = shift_ar ? (npy_double*)PyArray_DATA(shift_ar) : NULL;
    int irank = 0, orank, spline_mode;
    NPY_BEGIN_THREADS_DEF;

    NPY_BEGIN_THREADS;

    for(kk = 0; kk < PyArray_NDIM(input); kk++) {
        idimensions[kk] = PyArray_DIM(input, kk);
        istrides[kk] = PyArray_STRIDE(input, kk);
    }
    irank = PyArray_NDIM(input);
    orank = PyArray_NDIM(output);

    /* if the mapping is from array coordinates: */
    if (coordinates) {
        /* initialize a line iterator along the first axis: */
        if (!NI_InitPointIterator(coordinates, &ic))
            goto exit;
        cstride = ic.strides[0];
        if (!NI_LineIterator(&ic, 0))
            goto exit;
        pc = (void *)(PyArray_DATA(coordinates));
    }

    /* offsets used at the borders: */
    edge_offsets = PyMem_RawMalloc(irank * sizeof(npy_intp*));
    if (NPY_UNLIKELY(!edge_offsets)) {
        NPY_END_THREADS;
        PyErr_NoMemory();
        goto exit;
    }
    data_offsets = PyMem_RawMalloc(irank * sizeof(npy_intp*));
    if (NPY_UNLIKELY(!data_offsets)) {
        NPY_END_THREADS;
        PyErr_NoMemory();
        goto exit;
    }
    for(jj = 0; jj < irank; jj++)
        data_offsets[jj] = NULL;

    if (mode == NI_EXTEND_GRID_CONSTANT) {
        // boolean indicating if the current point in the filter footprint is
        // outside the bounds
        edge_grid_const = PyMem_RawMalloc(irank * sizeof(char*));
        if (NPY_UNLIKELY(!edge_grid_const)) {
            NPY_END_THREADS;
            PyErr_NoMemory();
            goto exit;
        }
        for(jj = 0; jj < irank; jj++)
            edge_grid_const[jj] = NULL;
        for(jj = 0; jj < irank; jj++) {
            edge_grid_const[jj] = PyMem_RawMalloc((order + 1) * sizeof(char));
            if (NPY_UNLIKELY(!edge_grid_const[jj])) {
                NPY_END_THREADS;
                PyErr_NoMemory();
                goto exit;
            }
        }
    }

    for(jj = 0; jj < irank; jj++) {
        data_offsets[jj] = PyMem_RawMalloc((order + 1) * sizeof(npy_intp));
        if (NPY_UNLIKELY(!data_offsets[jj])) {
            NPY_END_THREADS;
            PyErr_NoMemory();
            goto exit;
        }
    }
    /* will hold the spline coefficients: */
    splvals = PyMem_RawMalloc(irank * sizeof(double*));
    if (NPY_UNLIKELY(!splvals)) {
        NPY_END_THREADS;
        PyErr_NoMemory();
        goto exit;
    }
    for(jj = 0; jj < irank; jj++)
        splvals[jj] = NULL;
    for(jj = 0; jj < irank; jj++) {
        splvals[jj] = PyMem_RawMalloc((order + 1) * sizeof(double));
        if (NPY_UNLIKELY(!splvals[jj])) {
            NPY_END_THREADS;
            PyErr_NoMemory();
            goto exit;
        }
    }

    filter_size = 1;
    for(jj = 0; jj < irank; jj++)
        filter_size *= order + 1;

    /* initialize output iterator: */
    if (!NI_InitPointIterator(output, &io))
        goto exit;

    /* get data pointers: */
    pi = (void *)PyArray_DATA(input);
    po = (void *)PyArray_DATA(output);

    /* make a table of all possible coordinates within the spline filter: */
    fcoordinates = PyMem_RawMalloc(irank * filter_size * sizeof(npy_intp));
    /* make a table of all offsets within the spline filter: */
    foffsets = PyMem_RawMalloc(filter_size * sizeof(npy_intp));
    if (NPY_UNLIKELY(!fcoordinates || !foffsets)) {
        NPY_END_THREADS;
        PyErr_NoMemory();
        goto exit;
    }
    for(jj = 0; jj < irank; jj++)
        ftmp[jj] = 0;
    kk = 0;
    for(hh = 0; hh < filter_size; hh++) {
        for(jj = 0; jj < irank; jj++)
            fcoordinates[jj + hh * irank] = ftmp[jj];
        foffsets[hh] = kk;
        for(jj = irank - 1; jj >= 0; jj--) {
            if (ftmp[jj] < order) {
                ftmp[jj]++;
                kk += istrides[jj];
                break;
            } else {
                ftmp[jj] = 0;
                kk -= istrides[jj] * order;
            }
        }
    }

    spline_mode = _get_spline_boundary_mode(mode);

    /* Fast path for the common 2-D affine case (gh-19369): contiguous
     * 2-D input/output with a matrix mapping.  Falls through to the
     * generic loop below for every other configuration. */
    if (!map && !coordinates && matrix && shift && irank == 2 && orank == 2 &&
        PyArray_ISCONTIGUOUS(input) && PyArray_ISCONTIGUOUS(output)) {
        if (NI_GeometricTransform2D(input, matrix_ar, shift_ar, output,
                                    order, mode, cval, nprepad)) {
            goto exit;
        }
    }

    size = PyArray_SIZE(output);
    for(kk = 0; kk < size; kk++) {
        double t = 0.0;
        int constant = 0, edge = 0;
        npy_intp offset = 0;
        if (mode == NI_EXTEND_GRID_CONSTANT) {
            // reset edge flags for each location in the filter footprint
            for (hh = 0; hh < irank; hh++) {
                for(ll = 0; ll <= order; ll++) {
                    edge_grid_const[hh][ll] = 0;
                }
            }
        }
        if (map) {
            NPY_END_THREADS;
            /* call mappint functions: */
            if (!map(io.coordinates, icoor, orank, irank, map_data)) {
                if (!PyErr_Occurred())
                    PyErr_SetString(PyExc_RuntimeError,
                                    "unknown error in mapping function");
                goto exit;
            }
            NPY_BEGIN_THREADS;
        } else if (matrix) {
            /* do an affine transformation: */
            npy_double *p = matrix;
            for(hh = 0; hh < irank; hh++) {
                tmp = shift[hh];
                ll = 0;
                for (; ll + 1 < orank; ll += 2) {
                    tmp += io.coordinates[ll] * *p++;
                    tmp += io.coordinates[ll + 1] * *p++;
                }
                if (ll < orank) {
                    tmp += io.coordinates[ll] * *p++;
                }
                icoor[hh] = tmp;
            }
        } else if (coordinates) {
            /* mapping is from a coordinates array: */
            char *p = pc;
            switch (PyArray_TYPE(coordinates)) {
                CASE_MAP_COORDINATES(NPY_BOOL, npy_bool,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_UBYTE, npy_ubyte,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_USHORT, npy_ushort,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_UINT, npy_uint,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_ULONG, npy_ulong,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_ULONGLONG, npy_ulonglong,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_BYTE, npy_byte,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_SHORT, npy_short,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_INT, npy_int,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_LONG, npy_long,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_LONGLONG, npy_longlong,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_FLOAT, npy_float,
                                     p, icoor, irank, cstride);
                CASE_MAP_COORDINATES(NPY_DOUBLE, npy_double,
                                     p, icoor, irank, cstride);
            default:
                NPY_END_THREADS;
                PyErr_SetString(PyExc_RuntimeError,
                                "coordinate array data type not supported");
                goto exit;
            }
        } else {
            NPY_END_THREADS;
            PyErr_SetString(PyExc_RuntimeError,
                            "One of `map`, `matrix` or `coordinates` must be provided");
            goto exit;
        }

        /* Check every axis before a constant boundary can short-circuit. */
        for(hh = 0; hh < irank; hh++) {
            if (!isfinite(icoor[hh])) {
                NPY_END_THREADS;
                PyErr_SetString(PyExc_ValueError, "coordinates must be finite");
                goto exit;
            }
        }

        /* iterate over axes: */
        for(hh = 0; hh < irank; hh++) {
            double cc = icoor[hh] + nprepad;
            if ((mode != NI_EXTEND_GRID_CONSTANT) && (mode != NI_EXTEND_NEAREST)) {
                /* if the input coordinate is outside the borders, map it: */
                cc = map_coordinate(cc, idimensions[hh], mode);
            } else {
                /* Beyond this interval the entire spline footprint is outside
                   the input. Bound the coordinate before converting to an
                   integer, preserving fractional coordinates near the edge. */
                cc = fmax(cc, -order - 1.0);
                cc = fmin(cc, (double)idimensions[hh] + order + 1.0);
            }
            if (cc > -1.0 || mode == NI_EXTEND_GRID_CONSTANT || mode == NI_EXTEND_NEAREST) {
                /* find the filter location along this axis: */
                npy_intp start;
                if (order & 1) {
                    start = (npy_intp)floor(cc) - order / 2;
                } else {
                    start = (npy_intp)floor(cc + 0.5) - order / 2;
                }
                /* get the offset to the start of the filter: */
                offset += istrides[hh] * start;
                npy_intp idx = 0;

                if (mode == NI_EXTEND_GRID_CONSTANT) {
                    // Determine locations in the filter footprint that are
                    // outside the range.
                    for(ll = 0; ll <= order; ll++) {
                        idx = start + ll;
                        edge_grid_const[hh][ll] = (idx < 0 || idx >= idimensions[hh]);
                    }
                } else {

                    if (start < 0 || start + order >= idimensions[hh]) {
                        /* implement border mapping, if outside border: */
                        edge = 1;
                        edge_offsets[hh] = data_offsets[hh];

                        for(ll = 0; ll <= order; ll++) {
                            idx = start + ll;
                            idx = (npy_intp)map_coordinate(idx, idimensions[hh], spline_mode);

                            /* calculate and store the offsets at this edge: */
                            edge_offsets[hh][ll] = istrides[hh] * (idx - start);
                        }
                    } else {
                        /* we are not at the border, use precalculated offsets: */
                        edge_offsets[hh] = NULL;
                    }
                }
                if(order!=0){
                    get_spline_interpolation_weights(cc, order, splvals[hh]);
                }
            } else {
                /* we use the constant border condition: */
                constant = 1;
                break;
            }
        }

        if (!constant) {
            npy_intp *ff = fcoordinates;
            const int type_num = PyArray_TYPE(input);
            t = 0.0;
            for(hh = 0; hh < filter_size; hh++) {
                double coeff = 0.0;
                npy_intp idx = 0;
                char is_cval = 0;
                if (mode == NI_EXTEND_GRID_CONSTANT) {
                    for(ll = 0; ll < irank; ll++) {
                        if (edge_grid_const[ll][ff[ll]]) {
                            is_cval = 1;
                        }
                    }
                }
                if (is_cval) {
                    coeff = cval;
                } else {
                    if (NPY_UNLIKELY(edge)) {
                        for(ll = 0; ll < irank; ll++) {
                            if (edge_offsets[ll])
                                idx += edge_offsets[ll][ff[ll]];
                            else
                                idx += ff[ll] * istrides[ll];
                        }
                    } else {
                        idx = foffsets[hh];
                    }
                    idx += offset;
                    switch (type_num) {
                        CASE_INTERP_COEFF(NPY_BOOL, npy_bool,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_UBYTE, npy_ubyte,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_USHORT, npy_ushort,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_UINT, npy_uint,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_ULONG, npy_ulong,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_ULONGLONG, npy_ulonglong,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_BYTE, npy_byte,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_SHORT, npy_short,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_INT, npy_int,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_LONG, npy_long,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_LONGLONG, npy_longlong,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_FLOAT, npy_float,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_DOUBLE, npy_double,
                                          coeff, pi, idx);
                    default:
                        NPY_END_THREADS;
                        PyErr_SetString(PyExc_RuntimeError,
                                        "data type not supported");
                        goto exit;
                    }
                }
                /* calculate the interpolated value: */
                for(ll = 0; ll < irank; ll++)
                    if (order > 0)
                        coeff *= splvals[ll][ff[ll]];
                t += coeff;
                ff += irank;
            }
        } else {
            t = cval;
        }
        /* store output value: */
        switch (PyArray_TYPE(output)) {
            CASE_INTERP_OUT(NPY_BOOL, npy_bool, po, t);
            CASE_INTERP_OUT_UINT(UBYTE, npy_ubyte, po, t);
            CASE_INTERP_OUT_UINT(USHORT, npy_ushort, po, t);
            CASE_INTERP_OUT_UINT(UINT, npy_uint, po, t);
            CASE_INTERP_OUT_UINT(ULONG, npy_ulong, po, t);
            CASE_INTERP_OUT_UINT(ULONGLONG, npy_ulonglong, po, t);
            CASE_INTERP_OUT_INT(BYTE, npy_byte, po, t);
            CASE_INTERP_OUT_INT(SHORT, npy_short, po, t);
            CASE_INTERP_OUT_INT(INT, npy_int, po, t);
            CASE_INTERP_OUT_INT(LONG, npy_long, po, t);
            CASE_INTERP_OUT_INT(LONGLONG, npy_longlong, po, t);
            CASE_INTERP_OUT(NPY_FLOAT, npy_float, po, t);
            CASE_INTERP_OUT(NPY_DOUBLE, npy_double, po, t);
        default:
            NPY_END_THREADS;
            PyErr_SetString(PyExc_RuntimeError, "data type not supported");
            goto exit;
        }
        if (coordinates) {
            NI_ITERATOR_NEXT2(io, ic, po, pc);
        } else {
            NI_ITERATOR_NEXT(io, po);
        }
    }

 exit:
    NPY_END_THREADS;
    PyMem_RawFree(edge_offsets);
    if (edge_grid_const) {
        for(jj = 0; jj < irank; jj++)
            PyMem_RawFree(edge_grid_const[jj]);
        PyMem_RawFree(edge_grid_const);
    }
    if (data_offsets) {
        for(jj = 0; jj < irank; jj++)
            PyMem_RawFree(data_offsets[jj]);
        PyMem_RawFree(data_offsets);
    }
    if (splvals) {
        for(jj = 0; jj < irank; jj++)
            PyMem_RawFree(splvals[jj]);
        PyMem_RawFree(splvals);
    }
    PyMem_RawFree(foffsets);
    PyMem_RawFree(fcoordinates);
    return PyErr_Occurred() ? 0 : 1;
}

int NI_ZoomShift(PyArrayObject *input, PyArrayObject* zoom_ar,
                 PyArrayObject* shift_ar, PyArrayObject *output,
                 int order, int mode, double cval, int nprepad, int grid_mode)
{
    char *po, *pi;
    npy_intp **zeros = NULL, **offsets = NULL, ***edge_offsets = NULL;
    npy_intp ftmp[NPY_MAXDIMS], *fcoordinates = NULL, *foffsets = NULL;
    npy_intp jj, hh, kk, filter_size, odimensions[NPY_MAXDIMS];
    npy_intp idimensions[NPY_MAXDIMS], istrides[NPY_MAXDIMS];
    npy_intp size;
    char ***edge_grid_const = NULL;
    double ***splvals = NULL;
    NI_Iterator io;
    npy_double *zooms = zoom_ar ? (npy_double*)PyArray_DATA(zoom_ar) : NULL;
    npy_double *shifts = shift_ar ? (npy_double*)PyArray_DATA(shift_ar) : NULL;
    int rank = 0;
    NPY_BEGIN_THREADS_DEF;

    NPY_BEGIN_THREADS;

    for (kk = 0; kk < PyArray_NDIM(input); kk++) {
        idimensions[kk] = PyArray_DIM(input, kk);
        istrides[kk] = PyArray_STRIDE(input, kk);
        odimensions[kk] = PyArray_DIM(output, kk);
    }
    rank = PyArray_NDIM(input);

    /* if the mode is 'constant' we need some temps later: */
    if (mode == NI_EXTEND_CONSTANT) {
        zeros = PyMem_RawMalloc(rank * sizeof(npy_intp*));
        if (NPY_UNLIKELY(!zeros)) {
            NPY_END_THREADS;
            PyErr_NoMemory();
            goto exit;
        }
        for(jj = 0; jj < rank; jj++)
            zeros[jj] = NULL;
        for(jj = 0; jj < rank; jj++) {
            zeros[jj] = PyMem_RawMalloc(odimensions[jj] * sizeof(npy_intp));
            if (NPY_UNLIKELY(!zeros[jj])) {
                NPY_END_THREADS;
                PyErr_NoMemory();
                goto exit;
            }
        }
    } else if (mode == NI_EXTEND_GRID_CONSTANT) {
        // boolean indicating if the current point in the filter footprint is
        // outside the bounds
        edge_grid_const = PyMem_RawMalloc(rank * sizeof(char*));
        if (NPY_UNLIKELY(!edge_grid_const)) {
            NPY_END_THREADS;
            PyErr_NoMemory();
            goto exit;
        }
        for(jj = 0; jj < rank; jj++)
            edge_grid_const[jj] = NULL;
        for(jj = 0; jj < rank; jj++) {
            edge_grid_const[jj] = PyMem_RawMalloc(odimensions[jj] * sizeof(char*));
            if (NPY_UNLIKELY(!edge_grid_const[jj])) {
                NPY_END_THREADS;
                PyErr_NoMemory();
                goto exit;
            }
            for(hh = 0; hh < odimensions[jj]; hh++) {
                edge_grid_const[jj][hh] = NULL;
            }
        }
    }
    /* store offsets, along each axis: */
    offsets = PyMem_RawMalloc(rank * sizeof(npy_intp*));
    if (NPY_UNLIKELY(!offsets)) {
        NPY_END_THREADS;
        PyErr_NoMemory();
        goto exit;
    }
    for(jj = 0; jj < rank; jj++)
        offsets[jj] = NULL;

    /* store spline coefficients, along each axis: */
    splvals = PyMem_RawMalloc(rank * sizeof(double**));
    if (NPY_UNLIKELY(!splvals)) {
        NPY_END_THREADS;
        PyErr_NoMemory();
        goto exit;
    }
    for(jj = 0; jj < rank; jj++)
        splvals[jj] = NULL;

    /* store offsets at all edges: */
    for(jj = 0; jj < rank; jj++) {
        offsets[jj] = PyMem_RawMalloc(odimensions[jj] * sizeof(npy_intp));
        splvals[jj] = PyMem_RawMalloc(odimensions[jj] * sizeof(double*));
        if (NPY_UNLIKELY(!offsets[jj] || !splvals[jj])) {
            NPY_END_THREADS;
            PyErr_NoMemory();
            goto exit;
        }
        for(hh = 0; hh < odimensions[jj]; hh++) {
            splvals[jj][hh] = NULL;
        }
    }

    if (mode != NI_EXTEND_GRID_CONSTANT){
        edge_offsets = PyMem_RawMalloc(rank * sizeof(npy_intp**));
        if (NPY_UNLIKELY(!edge_offsets)) {
            NPY_END_THREADS;
            PyErr_NoMemory();
            goto exit;
        }
        for(jj = 0; jj < rank; jj++) {
            edge_offsets[jj] = NULL;
        }
        for(jj = 0; jj < rank; jj++) {
            edge_offsets[jj] = PyMem_RawMalloc(odimensions[jj] * sizeof(npy_intp*));
            if (NPY_UNLIKELY(!edge_offsets[jj])) {
                NPY_END_THREADS;
                PyErr_NoMemory();
                goto exit;
            }
            for(hh = 0; hh < odimensions[jj]; hh++) {
                edge_offsets[jj][hh] = NULL;
            }
        }
    }

    int spline_mode = _get_spline_boundary_mode(mode);

    for(jj = 0; jj < rank; jj++) {
        double shift = 0.0, zoom = 0.0;
        if (shifts)
            shift = shifts[jj];
        if (zooms)
            zoom = zooms[jj];
        for(kk = 0; kk < odimensions[jj]; kk++) {
            double cc = (double)kk;
            if (shifts)
                cc += shift;
            if (zooms)
            {
                if (grid_mode)
                {
                    cc += 0.5;
                    cc *= zoom;
                    cc -= 0.5;
                } else {
                    cc *= zoom;
                }
            }
            cc += (double)nprepad;
            if (!isfinite(cc)) {
                NPY_END_THREADS;
                PyErr_SetString(PyExc_ValueError, "coordinates must be finite");
                goto exit;
            }
            if ((mode != NI_EXTEND_GRID_CONSTANT) && (mode != NI_EXTEND_NEAREST)) {
                /* if the input coordinate is outside the borders, map it: */
                cc = map_coordinate(cc, idimensions[jj], mode);
            } else {
                /* Beyond this interval the entire spline footprint is outside
                   the input. Bound the coordinate before converting to an
                   integer, preserving fractional coordinates near the edge. */
                cc = fmax(cc, -order - 1.0);
                cc = fmin(cc, (double)idimensions[jj] + order + 1.0);
            }
            if (cc > -1.0 || mode == NI_EXTEND_GRID_CONSTANT || mode == NI_EXTEND_NEAREST) {
                npy_intp start;
                if (zeros && zeros[jj])
                    zeros[jj][kk] = 0;
                if (order & 1) {
                    start = (npy_intp)floor(cc) - order / 2;
                } else {
                    start = (npy_intp)floor(cc + 0.5) - order / 2;
                }
                offsets[jj][kk] = istrides[jj] * start;
                if (start < 0 || start + order >= idimensions[jj]) {
                    npy_intp idx = 0;

                    if (mode == NI_EXTEND_GRID_CONSTANT) {
                        edge_grid_const[jj][kk] = PyMem_RawMalloc((order + 1) * sizeof(char));
                        if (NPY_UNLIKELY(!edge_grid_const[jj][kk])) {
                            NPY_END_THREADS;
                            PyErr_NoMemory();
                            goto exit;
                        }
                        for(hh = 0; hh <= order; hh++) {
                            idx = start + hh;
                            edge_grid_const[jj][kk][hh] = (idx < 0 || idx >= idimensions[jj]);
                        }
                    } else {
                        edge_offsets[jj][kk] = PyMem_RawMalloc((order + 1) * sizeof(npy_intp));
                        if (NPY_UNLIKELY(!edge_offsets[jj][kk])) {
                            NPY_END_THREADS;
                            PyErr_NoMemory();
                            goto exit;
                        }
                        for(hh = 0; hh <= order; hh++) {
                            idx = start + hh;
                            idx = (npy_intp)map_coordinate(idx, idimensions[jj], spline_mode);
                            edge_offsets[jj][kk][hh] = istrides[jj] * (idx - start);
                        }
                    }

                }
                if (order > 0) {
                    splvals[jj][kk] = PyMem_RawMalloc((order + 1) * sizeof(double));
                    if (NPY_UNLIKELY(!splvals[jj][kk])) {
                        NPY_END_THREADS;
                        PyErr_NoMemory();
                        goto exit;
                    }
                    get_spline_interpolation_weights(cc, order, splvals[jj][kk]);
                }
            } else {
                zeros[jj][kk] = 1;
            }
        }
    }

    filter_size = 1;
    for(jj = 0; jj < rank; jj++)
        filter_size *= order + 1;

    if (!NI_InitPointIterator(output, &io))
        goto exit;

    pi = (void *)PyArray_DATA(input);
    po = (void *)PyArray_DATA(output);

    /* store all coordinates and offsets with filter: */
    fcoordinates = PyMem_RawMalloc(rank * filter_size * sizeof(npy_intp));
    foffsets = PyMem_RawMalloc(filter_size * sizeof(npy_intp));
    if (NPY_UNLIKELY(!fcoordinates || !foffsets)) {
        NPY_END_THREADS;
        PyErr_NoMemory();
        goto exit;
    }

    for(jj = 0; jj < rank; jj++)
        ftmp[jj] = 0;
    kk = 0;
    for(hh = 0; hh < filter_size; hh++) {
        for(jj = 0; jj < rank; jj++)
            fcoordinates[jj + hh * rank] = ftmp[jj];
        foffsets[hh] = kk;
        for(jj = rank - 1; jj >= 0; jj--) {
            if (ftmp[jj] < order) {
                ftmp[jj]++;
                kk += istrides[jj];
                break;
            } else {
                ftmp[jj] = 0;
                kk -= istrides[jj] * order;
            }
        }
    }
    size = PyArray_SIZE(output);
    for(kk = 0; kk < size; kk++) {
        double t = 0.0;
        npy_intp edge = 0, oo = 0, zero = 0;

        for(hh = 0; hh < rank; hh++) {
            if (zeros && zeros[hh][io.coordinates[hh]]) {
                /* we use constant border condition */
                zero = 1;
                break;
            }
            oo += offsets[hh][io.coordinates[hh]];
            if (mode != NI_EXTEND_GRID_CONSTANT) {
                if (edge_offsets[hh][io.coordinates[hh]])
                    edge = 1;
            }         }

        if (!zero) {
            npy_intp *ff = fcoordinates;
            const int type_num = PyArray_TYPE(input);
            t = 0.0;
            for(hh = 0; hh < filter_size; hh++) {
                npy_intp idx = 0;
                double coeff = 0.0;
                int is_cval = 0;
                if (mode == NI_EXTEND_GRID_CONSTANT)
                {
                    for(jj = 0; jj < rank; jj++) {
                        if (edge_grid_const[jj][io.coordinates[jj]])
                        {
                            if (edge_grid_const[jj][io.coordinates[jj]][ff[jj]])
                                is_cval = 1;
                        }
                    }
                }
                if (is_cval) {
                    coeff = cval;
                } else {
                    if (NPY_UNLIKELY(edge)) {
                        /* use precalculated edge offsets: */
                        for(jj = 0; jj < rank; jj++) {
                            if (edge_offsets[jj][io.coordinates[jj]])
                                idx += edge_offsets[jj][io.coordinates[jj]][ff[jj]];
                            else
                                idx += ff[jj] * istrides[jj];
                        }
                        idx += oo;
                    } else {
                        /* use normal offsets: */
                        idx += oo + foffsets[hh];
                    }
                    switch (type_num) {
                        CASE_INTERP_COEFF(NPY_BOOL, npy_bool,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_UBYTE, npy_ubyte,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_USHORT, npy_ushort,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_UINT, npy_uint,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_ULONG, npy_ulong,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_ULONGLONG, npy_ulonglong,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_BYTE, npy_byte,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_SHORT, npy_short,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_INT, npy_int,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_LONG, npy_long,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_LONGLONG, npy_longlong,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_FLOAT, npy_float,
                                          coeff, pi, idx);
                        CASE_INTERP_COEFF(NPY_DOUBLE, npy_double,
                                          coeff, pi, idx);
                    default:
                        NPY_END_THREADS;
                        PyErr_SetString(PyExc_RuntimeError,
                                        "data type not supported");
                        goto exit;
                    }
                }
                /* calculate interpolated value: */
                for(jj = 0; jj < rank; jj++)
                    if (order > 0)
                        coeff *= splvals[jj][io.coordinates[jj]][ff[jj]];
                t += coeff;
                ff += rank;
            }
        } else {
            t = cval;
        }
        /* store output: */
        switch (PyArray_TYPE(output)) {
            CASE_INTERP_OUT(NPY_BOOL, npy_bool, po, t);
            CASE_INTERP_OUT_UINT(UBYTE, npy_ubyte, po, t);
            CASE_INTERP_OUT_UINT(USHORT, npy_ushort, po, t);
            CASE_INTERP_OUT_UINT(UINT, npy_uint, po, t);
            CASE_INTERP_OUT_UINT(ULONG, npy_ulong, po, t);
            CASE_INTERP_OUT_UINT(ULONGLONG, npy_ulonglong, po, t);
            CASE_INTERP_OUT_INT(BYTE, npy_byte, po, t);
            CASE_INTERP_OUT_INT(SHORT, npy_short, po, t);
            CASE_INTERP_OUT_INT(INT, npy_int, po, t);
            CASE_INTERP_OUT_INT(LONG, npy_long, po, t);
            CASE_INTERP_OUT_INT(LONGLONG, npy_longlong, po, t);
            CASE_INTERP_OUT(NPY_FLOAT, npy_float, po, t);
            CASE_INTERP_OUT(NPY_DOUBLE, npy_double, po, t);
        default:
            NPY_END_THREADS;
            PyErr_SetString(PyExc_RuntimeError, "data type not supported");
            goto exit;
        }
        NI_ITERATOR_NEXT(io, po);
    }

 exit:
    NPY_END_THREADS;
    if (zeros) {
        for(jj = 0; jj < rank; jj++)
            PyMem_RawFree(zeros[jj]);
        PyMem_RawFree(zeros);
    }
    if (offsets) {
        for(jj = 0; jj < rank; jj++)
            PyMem_RawFree(offsets[jj]);
        PyMem_RawFree(offsets);
    }
    if (splvals) {
        for(jj = 0; jj < rank; jj++) {
            if (splvals[jj]) {
                for(hh = 0; hh < odimensions[jj]; hh++)
                    PyMem_RawFree(splvals[jj][hh]);
                PyMem_RawFree(splvals[jj]);
            }
        }
        PyMem_RawFree(splvals);
    }
    if (edge_offsets) {
        for(jj = 0; jj < rank; jj++) {
            if (edge_offsets[jj]) {
                for(hh = 0; hh < odimensions[jj]; hh++)
                    PyMem_RawFree(edge_offsets[jj][hh]);
                PyMem_RawFree(edge_offsets[jj]);
            }
        }
        PyMem_RawFree(edge_offsets);
    }
    if (edge_grid_const) {
        for(jj = 0; jj < rank; jj++) {
            if (edge_grid_const[jj]) {
                for(hh = 0; hh < odimensions[jj]; hh++)
                    PyMem_RawFree(edge_grid_const[jj][hh]);
                PyMem_RawFree(edge_grid_const[jj]);
            }
        }
        PyMem_RawFree(edge_grid_const);
    }
    PyMem_RawFree(foffsets);
    PyMem_RawFree(fcoordinates);
    return PyErr_Occurred() ? 0 : 1;
}
