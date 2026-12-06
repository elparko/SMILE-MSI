"""Spatial MALDI-MSI core — the imaging engine.

Designed for **large files**: spectra are never all held densely in RAM. An
:class:`MSIDataset` wraps a :class:`SpectrumStore` (lazy imzML, or in-memory for
the demo/tests) and works in streaming passes:

* **pass 1** (:meth:`prime`) streams every spectrum once to build the **mean
  spectrum** and per-pixel **normalization stats** (TIC / RMS / median) together;
* peaks are picked from the mean spectrum;
* **pass 2** (:meth:`build_features`) streams once more to extract a compact
  ``pixels x peaks`` feature matrix.

Everything interactive afterwards — ion images for picked peaks, segmentation,
co-localization, ROI statistics — is served from that small matrix (instant).
Arbitrary m/z falls back to a single streaming pass. No network, no database file.
"""
from __future__ import annotations

import contextlib
import hashlib
import itertools
import math
import threading
from dataclasses import dataclass

import numpy as np

from .constants import DEFAULT_TOL_PPM
from .cubestore import CubeStore, _cube_bin_range

try:
    from numba import njit as _njit
    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - optional acceleration
    _HAS_NUMBA = False

    def _njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

# --------------------------------------------------------------------------- #
# Spectrum stores — abstract the on-disk vs in-memory difference
# --------------------------------------------------------------------------- #


class SpectrumStore:
    """Read-only access to a set of (m/z, intensity) spectra over pixels.

    Subclasses provide ``coordinates`` (N x 2 int array of 1-indexed x,y),
    ``__len__``, ``get(i) -> (mz, intensity)`` and ``shared_axis()`` (the common
    m/z vector for continuous data, else ``None``)."""

    coordinates: np.ndarray
    supports_parallel: bool = False     # can open_reader()/read_with() run concurrently?
    in_memory: bool = False             # spectra already in RAM? (then masked ops need no cube)

    def __len__(self) -> int:  # pragma: no cover - trivial
        raise NotImplementedError

    def get(self, i):  # pragma: no cover - trivial
        raise NotImplementedError

    def open_reader(self):
        """Open a private reader (e.g. a fresh file handle) for one worker thread, or
        ``None`` if reads need no per-thread resource (in-RAM stores). Each parallel
        streaming pass owns the readers it opens and closes them when it finishes, so
        concurrent passes never share — or close — each other's handles."""
        return None

    def read_with(self, reader, i):
        """Read spectrum ``i`` using a ``reader`` from :meth:`open_reader` (``None`` for
        in-RAM stores). Default ignores the reader and falls back to :meth:`get`."""
        return self.get(i)

    def shared_axis(self):
        return None

    # Memoized (min, max) m/z once known — without a shared axis the bounds cost a full
    # pass over every spectrum, and they are asked for by every log-axis build, the cube
    # size estimate, the cube build and the dataset fingerprint.
    _mz_bounds_cache = None

    def remember_mz_bounds(self, lo, hi):
        self._mz_bounds_cache = (float(lo), float(hi))

    def mz_bounds(self):
        """(min m/z, max m/z) across the dataset — cheap when a shared axis exists, one
        serial pass otherwise (memoized; :meth:`MSIDataset.mz_range` computes it with the
        parallel reader first and hands the result back via :meth:`remember_mz_bounds`).

        Non-finite entries (a corrupt / misread spectrum) are dropped so one bad read can't
        poison the bounds — and, downstream, the dataset fingerprint that keys the managed
        session (a garbage range used to mint a duplicate cohort sample on every load)."""
        if self._mz_bounds_cache is not None:
            return self._mz_bounds_cache
        ax = self.shared_axis()
        if ax is not None:
            a = np.asarray(ax, dtype=np.float64)
            a = a[np.isfinite(a)]
            if a.size:
                return float(a.min()), float(a.max())
        lo, hi = np.inf, -np.inf
        for i in range(len(self)):
            mz, _ = self.get(i)
            mz = np.asarray(mz, dtype=np.float64)
            mz = mz[np.isfinite(mz)]
            if mz.size:
                lo = min(lo, float(mz.min()))
                hi = max(hi, float(mz.max()))
        self._mz_bounds_cache = (lo, hi)
        return lo, hi


class MemoryStore(SpectrumStore):
    """All spectra in RAM (used by the synthetic demo and tests)."""

    in_memory = True                    # masked means are already instant; no cube needed

    def __init__(self, coordinates, mzs, intensities):
        self.coordinates = np.asarray(coordinates, dtype=int)
        self._mzs = [np.asarray(m, dtype=np.float64) for m in mzs]
        self._ints = [np.asarray(v, dtype=np.float64) for v in intensities]
        self._shared = self._detect_shared()

    def _detect_shared(self):
        if not self._mzs:
            return None
        first = self._mzs[0]
        n = len(first)
        for m in self._mzs[1:]:
            if m is first:
                continue
            if len(m) != n:
                return None
            if n > 0 and (m[0] != first[0] or m[-1] != first[-1] or not np.array_equal(m, first)):
                return None
        return first

    def __len__(self):
        return len(self._mzs)

    def get(self, i):
        return self._mzs[i], self._ints[i]

    def shared_axis(self):
        return self._shared


class DenseMemoryStore(SpectrumStore):
    """All spectra held as one dense ``pixels × m/z`` float32 matrix in RAM, sharing a
    single m/z axis (continuous-mode data).

    Built by :meth:`MSIDataset.to_ram` on a machine with enough memory: it reads the
    whole acquisition off disk once and serves every subsequent pass from RAM. Because
    the axis is shared, the whole-dataset passes (mean spectrum, feature extraction)
    become single vectorized NumPy reductions over ``matrix`` instead of a per-pixel
    Python loop — the big win on a large-RAM box where disk I/O *and* loop overhead were
    the bottleneck. ``matrix`` holds **raw** intensities (preprocessing transforms are
    applied on read, exactly as for the lazy store), so changing preprocessing later
    stays correct."""

    in_memory = True

    def __init__(self, coordinates, axis, matrix, polarity="", spec_mode="",
                 pixel_size_um=None, pixel_size_y_um=None):
        self.coordinates = np.asarray(coordinates, dtype=int)
        self.axis = np.asarray(axis, dtype=np.float64)
        self.matrix = np.asarray(matrix, dtype=np.float32)   # (n_pixels, n_mz) raw intensities
        self.polarity = polarity
        self.spec_mode = spec_mode
        self.pixel_size_um = pixel_size_um
        self.pixel_size_y_um = pixel_size_y_um

    def __len__(self):
        # coordinates outlive the matrix: after MSIDataset.release() frees the dense block,
        # geometry (n_pixels / to_image) must still work for a slide whose label map is shown.
        return self.matrix.shape[0] if self.matrix is not None else self.coordinates.shape[0]

    def get(self, i):
        return self.axis, np.asarray(self.matrix[i], dtype=np.float64)

    def shared_axis(self):
        return self.axis


def _total_ram_bytes():
    """Total physical RAM in bytes, or ``None`` if it can't be determined."""
    import os
    try:                                       # POSIX (Linux / macOS)
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        pass
    try:                                       # Windows
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = _MS()
        ms.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return int(ms.ullTotalPhys)
    except Exception:  # noqa: BLE001 - best effort; fall through to unknown
        pass
    return None


def _ram_budget():
    """Byte budget for the dense in-RAM cache. ``$SMILE_MSI_RAM_BUDGET_GB`` overrides;
    otherwise half of physical RAM (leaving room for the OS, the app, and a working copy
    of the data), or a conservative 4 GiB when total RAM is unknown."""
    import os
    env = os.environ.get("SMILE_MSI_RAM_BUDGET_GB")
    if env:
        try:
            return float(env) * (1 << 30)
        except ValueError:
            pass
    total = _total_ram_bytes()
    return int(total * 0.5) if total else 4 * (1 << 30)


def _cube_build_budget():
    """RAM the out-of-core cube build may use for its transient sort buffers: an eighth of
    the dense-cache budget (a sixteenth of physical RAM), floored at 128 MB and capped at
    4 GB. ``$SMILE_MSI_RAM_BUDGET_GB`` scales it through :func:`_ram_budget`."""
    return int(min(max(_ram_budget() // 8, 128 << 20), 4 << 30))


# Pixels per batch for the processed-mode prime / skyline accumulators: one bincount (or
# maximum.at) per batch instead of one nbins-long scatter + accumulate per pixel.
_PRIME_BATCH = 64

# Bin cap the app passes to build_mz_cube. The library default (60,000) widens 15 ppm bins to
# ~38 ppm over a 200-2000 m/z range; this cap keeps them at 15 ppm (≈153k bins there) so
# cube-served ion images and ROI spectra honour a 10 ppm window instead of ±19-38 ppm. The
# extra bins cost 8 bytes each (indptr / column sums), nothing per pixel.
FULL_CUBE_MAX_BINS = 200_000


class _PrimeAccumulator:
    """:meth:`MSIDataset.prime`'s per-spectrum work, factored so a cube build can fold it into
    its own read (one pass over the file instead of two). Row ``k`` is pixel ``base + k``;
    chunk partials merge into the whole-slide accumulator in pixel order."""

    def __init__(self, axis, edges, n, base=0):
        self.axis = axis
        self.edges = edges                       # None for a shared axis
        self.n = int(n)
        self.base = int(base)
        self.acc = np.zeros(len(axis), dtype=np.float64)
        self.tic = np.zeros(self.n)
        self.rms = np.zeros(self.n)
        self.med = np.zeros(self.n)
        self._bi: list = []
        self._bw: list = []

    def add(self, k, mz, inten):
        inten = np.asarray(inten, dtype=np.float64)
        if self.edges is None:
            self.acc[: len(inten)] += inten
        else:
            idx = np.searchsorted(self.edges, mz, side="right") - 1
            ok = (idx >= 0) & (idx < len(self.axis))
            self._bi.append(idx[ok])
            self._bw.append(inten[ok])
            if len(self._bi) >= _PRIME_BATCH:
                self.flush()
        self.tic[k], self.rms[k], self.med[k] = _pixel_stats(inten)

    def flush(self):
        if self._bi:
            self.acc += np.bincount(np.concatenate(self._bi), weights=np.concatenate(self._bw),
                                    minlength=len(self.axis))
            self._bi, self._bw = [], []

    def merge(self, part):
        part.flush()
        self.acc += part.acc
        sl = slice(part.base, part.base + part.n)
        self.tic[sl], self.rms[sl], self.med[sl] = part.tic, part.rms, part.med

    def result(self, n_total):
        self.flush()
        return ((self.axis, self.acc / max(int(n_total), 1)),
                {"tic": self.tic, "rms": self.rms, "median": self.med})


class ImzMLStore(SpectrumStore):
    """Lazy imzML backend — reads each spectrum from the .ibd on demand.

    pyimzml stores byte offsets per spectrum, so ``get(i)`` is a seek+read, not a
    full-file load. Continuous-mode datasets (identical m/z block reused for every
    pixel) are detected from the m/z offsets and the shared axis is read just once.

    Parallel reads: pyimzml's ``PortableSpectrumReader`` holds only byte offsets and
    reads a spectrum from *any* file object, so each worker thread can use its own
    ``.ibd`` handle. That makes :meth:`read_threadsafe` safe to call concurrently and
    lets the streaming passes overlap disk I/O across cores (``supports_parallel``).
    """

    supports_parallel = True
    has_fast_mz_bounds = True

    def __init__(self, path: str, max_pixels: int | None = None, stride: int = 1):
        from pyimzml.ImzMLParser import ImzMLParser

        self._p = ImzMLParser(path)
        self.path = str(path)
        n_all = len(self._p.coordinates)
        sel = list(range(0, n_all, max(1, int(stride))))      # subsample every Nth pixel
        if max_pixels:
            sel = sel[:max_pixels]
        self._sel = sel                                       # parser index per logical pixel
        self._n = len(sel)
        self.coordinates = np.asarray(
            [(self._p.coordinates[i][0], self._p.coordinates[i][1]) for i in sel], dtype=int)
        # continuous mode -> every spectrum reuses one m/z block (same offset)
        self._shared = None
        try:
            if len({self._p.mzOffsets[i] for i in sel}) == 1:
                self._shared = np.asarray(self._p.getspectrum(sel[0])[0], dtype=np.float64)
        except Exception:  # noqa: BLE001
            self._shared = None
        self.polarity = _safe_meta(self._p, "polarity")
        self.spec_mode = _safe_meta(self._p, "spec_mode")
        self.pixel_size_um = None
        self.pixel_size_y_um = None
        try:
            self.pixel_size_um = float(self._p.imzmldict.get("pixel size x"))
        except Exception:  # noqa: BLE001
            pass
        # Read the vertical spacing too: non-square acquisition pixels are common, and
        # carrying y lets callers detect (and warn about) a distorted display / scale bar
        # instead of silently assuming square pixels. Fall back to x when y is absent.
        try:
            self.pixel_size_y_um = float(self._p.imzmldict.get("pixel size y"))
        except Exception:  # noqa: BLE001
            pass
        # Origin of the pixel size so a *derived* estimate is never presented as a measured
        # value (surfaced by pixel_size_warning / recorded in provenance): one of "imzml"
        # (an explicit cvParam), "derived" (recovered just below), or None (unknown).
        self.pixel_size_source = "imzml" if self.pixel_size_um else None
        # Many exporters (e.g. SCiLS) record the image *extent* ("max dimension x/y" +
        # "max count of pixels x/y") but omit an explicit "pixel size x"; without it every
        # renderer's scale bar silently never draws. Recover µm/pixel from extent ÷ pixel
        # count so a bar can still be shown — flagged "derived" so callers mark it an estimate.
        if self.pixel_size_um is None:
            try:
                d = self._p.imzmldict
                dim_x, nx = float(d.get("max dimension x")), float(d.get("max count of pixels x"))
                if dim_x > 0 and nx > 0:
                    self.pixel_size_um = dim_x / nx
                    self.pixel_size_source = "derived"
                    try:
                        dim_y = float(d.get("max dimension y"))
                        ny = float(d.get("max count of pixels y"))
                        self.pixel_size_y_um = (dim_y / ny) if (dim_y > 0 and ny > 0) \
                            else self.pixel_size_um
                    except Exception:  # noqa: BLE001
                        self.pixel_size_y_um = self.pixel_size_um
            except Exception:  # noqa: BLE001
                pass
        # parallel-read scaffolding: a shared (read-only) offset reader; each worker
        # thread opens its own .ibd handle via open_reader() so cursors never collide.
        try:
            self._portable = self._p.portable_spectrum_reader()
            self._ibd_path = self._p.m.name
        except Exception:  # noqa: BLE001 - fall back to serial get() if unavailable
            self._portable = None
            self._ibd_path = None
            self.supports_parallel = False
        # Cache the (immutable) parse result so the next open of this file skips the
        # single-threaded XML parse entirely (see from_cache). Only the full, unsubsampled
        # read is cacheable; previews (stride/max_pixels) parse fresh. Best-effort.
        self._full_read = int(stride) == 1 and max_pixels is None
        if self._full_read and self._portable is not None:
            self._save_parse_cache()

    def _save_parse_cache(self):
        try:
            from . import session
            p = self._p
            session.save_parse_cache(
                self.path,
                mz_offsets=p.mzOffsets, mz_lengths=p.mzLengths,
                int_offsets=p.intensityOffsets, int_lengths=p.intensityLengths,
                mz_precision=p.mzPrecision, int_precision=p.intensityPrecision,
                coordinates=[(c[0], c[1]) for c in p.coordinates],
                shared=self._shared, polarity=self.polarity, spec_mode=self.spec_mode,
                pixel_size_um=self.pixel_size_um, pixel_size_source=self.pixel_size_source)
        except Exception:  # noqa: BLE001 — caching must never break a load
            pass

    @classmethod
    def from_cache(cls, path: str, max_pixels: int | None = None, stride: int = 1):
        """Rebuild a store from the parse-offset sidecar (written on the previous open),
        skipping pyimzml's single-threaded XML parse. Returns ``None`` on a miss/stale cache
        (caller then parses fresh). Only the full read is cached — previews parse fresh."""
        if max_pixels is not None or int(stride) != 1:
            return None
        import os
        from . import session
        from pyimzml.ImzMLParser import PortableSpectrumReader
        cached = session.load_parse_cache(path)
        if cached is None:
            return None
        ibd = os.path.splitext(str(path))[0] + ".ibd"
        if not os.path.exists(ibd):
            return None
        self = cls.__new__(cls)
        self._p = None                                  # no live parser — reads go via portable
        self.path = str(path)
        coords = cached["coordinates"]
        self._sel = list(range(len(coords)))
        self._n = len(self._sel)
        self.coordinates = np.asarray([(int(c[0]), int(c[1])) for c in coords], dtype=int)
        self._shared = cached["shared"]
        self.polarity = cached["polarity"]
        self.spec_mode = cached["spec_mode"]
        self.pixel_size_um = cached["pixel_size_um"]
        # y isn't round-tripped through the sidecar yet (the drawn bar uses x); default it so
        # attribute access never fails on a cache-built store. Origin persists so a derived
        # value stays flagged as an estimate on reopen.
        self.pixel_size_y_um = None
        self.pixel_size_source = cached.get("pixel_size_source")
        if cached.get("mz_bounds") is not None:
            self._mz_bounds_cache = tuple(float(v) for v in cached["mz_bounds"])
        self._full_read = True
        self.supports_parallel = True
        self._ibd_path = ibd
        self._portable = PortableSpectrumReader(
            [tuple(int(v) for v in c) for c in coords],
            cached["mz_precision"], cached["mz_offsets"].tolist(),
            cached["mz_lengths"].tolist(), cached["int_precision"],
            cached["int_offsets"].tolist(), cached["int_lengths"].tolist())
        return self

    def __len__(self):
        return self._n

    def remember_mz_bounds(self, lo, hi):
        super().remember_mz_bounds(lo, hi)
        # Only a full, unsubsampled read has the slide's true bounds; write them into the
        # parse sidecar so the next open skips the pass entirely. Best-effort.
        if getattr(self, "_full_read", False):
            try:
                from . import session
                session.amend_parse_cache(self.path, mz_bounds=np.asarray([lo, hi], dtype=np.float64))
            except Exception:  # noqa: BLE001 — caching must never break a load
                pass

    def mz_bounds(self):
        """Fast (min, max) m/z for imzML: reads only the first and last m/z value of each
        spectrum directly from the ``.ibd`` (~30x faster than decoding full spectra).
        Falls back to reading a spectrum's full m/z array if an endpoint is non-finite or
        unsorted, or to the base implementation if the portable reader is unavailable."""
        if self._mz_bounds_cache is not None:
            return self._mz_bounds_cache
        ax = self.shared_axis()
        if ax is not None:
            a = np.asarray(ax, dtype=np.float64)
            a = a[np.isfinite(a)]
            if a.size:
                lo, hi = float(a.min()), float(a.max())
                self._mz_bounds_cache = (lo, hi)
                return lo, hi
        pr = getattr(self, "_portable", None)
        ibd = getattr(self, "_ibd_path", None)
        if pr is None or ibd is None:
            return super().mz_bounds()
        try:
            dtype = np.dtype(pr.mzPrecision)
        except TypeError:
            return super().mz_bounds()
        item = dtype.itemsize
        offs = pr.mzOffsets
        lens = pr.mzLengths
        lo, hi = np.inf, -np.inf
        with open(ibd, "rb") as f:
            for idx in self._sel:
                L = int(lens[idx])
                if L <= 0:
                    continue
                off = int(offs[idx])
                f.seek(off)
                first = float(np.frombuffer(f.read(item), dtype=dtype, count=1)[0])
                if L == 1:
                    last = first
                else:
                    f.seek(off + (L - 1) * item)
                    last = float(np.frombuffer(f.read(item), dtype=dtype, count=1)[0])
                if math.isfinite(first) and math.isfinite(last) and first <= last:
                    if first < lo:
                        lo = first
                    if last > hi:
                        hi = last
                else:
                    # Corrupt endpoint or unsorted spectrum — scan this spectrum's full m/z
                    f.seek(off)
                    arr = np.frombuffer(f.read(L * item), dtype=dtype, count=L).astype(np.float64)
                    arr = arr[np.isfinite(arr)]
                    if arr.size:
                        lo = min(lo, float(arr.min()))
                        hi = max(hi, float(arr.max()))
        self.remember_mz_bounds(lo, hi)
        return lo, hi

    def get(self, i):
        if self._p is not None:
            mz, inten = self._p.getspectrum(self._sel[i])
        else:
            # built from a parse-cache (no live ImzMLParser): read via the portable reader
            # on a one-shot handle. The parallel path (read_with) keeps persistent per-worker
            # handles, so this serial fallback is only the small/no-parallel case.
            with open(self._ibd_path, "rb") as f:
                mz, inten = self._portable.read_spectrum_from_file(f, self._sel[i])
        return np.asarray(mz, dtype=np.float64), np.asarray(inten, dtype=np.float64)

    def open_reader(self):
        """A fresh, private .ibd file handle for one worker thread (or None to fall back
        to the serial parser)."""
        if self._portable is None or self._ibd_path is None:
            return None
        return open(self._ibd_path, "rb")

    def read_with(self, reader, i):
        if reader is None:
            return self.get(i)
        mz, inten = self._portable.read_spectrum_from_file(reader, self._sel[i])
        return np.asarray(mz, dtype=np.float64), np.asarray(inten, dtype=np.float64)

    def read_intensity_block(self):
        """Bulk-read the whole intensity matrix in ONE sequential read → dense
        ``(n_pixels, n_bins)`` float32, replacing ``to_ram``'s per-pixel seeks (3-10x on
        NVMe). Strictly guarded: returns ``None`` — so the caller falls back to the proven
        per-pixel path — unless this is a full, in-order continuous read whose intensity
        arrays are all the shared length and physically contiguous in the .ibd (offset[i]
        == offset[0] + i·k·itemsize). The contiguity check makes a wrong bulk read
        impossible: any interleaving/padding/precision quirk fails it and we read per-pixel."""
        import os
        pr = self._portable
        if pr is None or self._ibd_path is None or self._shared is None:
            return None
        if self._sel != list(range(len(self._sel))):     # subsampled/preview reads aren't contiguous
            return None
        offs = np.asarray(pr.intensityOffsets, dtype=np.int64)
        lens = np.asarray(pr.intensityLengths, dtype=np.int64)
        n = len(self._sel)
        k = int(len(self._shared))
        if offs.size != n or lens.size != n or k <= 0 or not np.all(lens == k):
            return None
        try:
            dtype = np.dtype(pr.intensityPrecision)
        except TypeError:
            return None
        item = dtype.itemsize
        expected = offs[0] + np.arange(n, dtype=np.int64) * (k * item)
        if not np.array_equal(offs, expected):           # not one contiguous block → fall back
            return None
        nbytes = n * k * item
        if os.path.getsize(self._ibd_path) < int(offs[0]) + nbytes:
            return None
        # Read sequentially in bounded row-chunks straight into a preallocated writable
        # float32 matrix (== the RAM-budgeted size). Reading the whole block in one shot and
        # then casting would transiently hold raw+float32 at once — a ~3x spike for 64-bit
        # intensities that could MemoryError a near-budget slide the per-pixel path loads
        # fine; np.empty also makes the result writable (np.frombuffer alone is read-only).
        mat = np.empty((n, k), dtype=np.float32)
        rows_per = max(1, (16 << 20) // max(k * item, 1))    # ~16 MB per read
        with open(self._ibd_path, "rb") as f:
            f.seek(int(offs[0]))
            for a in range(0, n, rows_per):
                b = min(a + rows_per, n)
                chunk = np.frombuffer(f.read((b - a) * k * item), dtype=dtype)
                if chunk.size != (b - a) * k:
                    return None
                mat[a:b] = chunk.reshape(b - a, k)           # cast to float32 via assignment
        return mat

    def shared_axis(self):
        return self._shared


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@dataclass
class _Features:
    peaks: np.ndarray        # m/z of each feature column
    matrix: np.ndarray       # (n_pixels, n_peaks) raw integrated intensities
    tol_ppm: float
    reduce: str


def _subset_columns(have, want):
    """Indices into ``have`` that reproduce ``want`` in order, or ``None`` when any
    requested m/z isn't an exact column of ``have`` (i.e. ``want`` is not a subset).

    Used to serve a removed/sub-selected peak list by slicing the cached feature matrix
    rather than re-extracting. The m/z floats flow through unchanged on removal, so an
    exact match is the right test — anything else (an added or shifted peak) falls back
    to a full rebuild."""
    index = {}
    for j, m in enumerate(have):
        index.setdefault(float(m), j)        # first column wins if a m/z ever repeats
    cols = []
    for m in want:
        j = index.get(float(m))
        if j is None:
            return None
        cols.append(j)
    return np.asarray(cols, dtype=int)


class MSIDataset:
    """A MALDI-MSI acquisition backed by a :class:`SpectrumStore`.

    Construct with :meth:`from_imzml` (lazy by default) or :meth:`from_arrays`.
    """

    # Per-instance identity for derived-result caches: a process-monotonic id (so a freed
    # dataset's address can never be reused to serve a *different* slide's cached result)
    # paired with a generation counter bumped on every in-place mutation. See cache_token.
    _uid_counter = itertools.count(1)

    def __init__(self, store: SpectrumStore, polarity: str = "", spec_mode: str = "",
                 source: str = ""):
        self.store = store
        self.coordinates = store.coordinates
        self.polarity = polarity
        self.spec_mode = spec_mode
        self.source = source
        self.pixel_size_um = getattr(store, "pixel_size_um", None)
        self.pixel_size_y_um = getattr(store, "pixel_size_y_um", None)
        self.pixel_size_source = getattr(store, "pixel_size_source", None)
        self.orientation = 0         # display rotation, 90°-CW steps (0–3); see set_orientation
        self.transforms: list = []   # per-spectrum preprocessing callables (mz,inten)->(mz,inten)
        self._transform_wants_index: list = []   # per transform: takes the pixel index too
        self.preprocessing = None    # the config those transforms were built from (GUI/session)
        # caches built on demand
        self._mean = None          # (axis, mean_intensity)
        self._pix = None           # dict(tic=, rms=, median=)
        self._norm_cache: dict = {}  # per-method normalization factors (depend only on _pix)
        self._masked_mean_cache: dict = {}  # exact LRU of masked mean spectra (ROI/region signatures)
        self._feat: _Features | None = None
        self._ion_cache: dict = {}  # LRU of streamed arbitrary-m/z ion vectors
        self._mz_range = None      # (lo, hi) of the raw store — one pass on processed data
        # callable(label, seconds, n_spectra): set by the GUI so every bulk read of the
        # store lands in the perf log with its cost (see _pass)
        self.on_pass = None
        self._cube = None           # optional (axis, csc pixels×bins, edges) for fast ion images
        self._cube_mean_cache: dict = {}  # LRU of cube-served masked mean spectra (region re-select)
        self._cube_mean_lock = threading.Lock()  # guards _cube_mean_cache (GUI + worker threads hit it)
        self._max = None            # cached skyline (maximum-projection) spectrum
        self._bin_ppm = 10.0
        self._fingerprint = None    # memoised slide identity (library.dataset_fingerprint)
        self._cache_uid = next(MSIDataset._uid_counter)   # unique id for derived-result caches
        self._cache_gen = 0         # bumped on in-place mutation (preprocessing/orientation/release)
        self._ion_embedding: dict = {}  # learned ion embeddings, keyed by caller (ionembed.py)
        self._pp_dense = None       # cached preprocessed dense matrix (when to_ram + transforms)

    # ----- preprocessing hook --------------------------------------------- #
    @contextlib.contextmanager
    def _pass(self, label: str, n=None):
        """Time one bulk read over the store and report it through ``on_pass``. Every
        method that streams spectra runs under one of these, so a slow session shows which
        pass cost what — including passes that ran on the GUI thread."""
        import time
        t0 = time.perf_counter()
        try:
            yield
        finally:
            cb = getattr(self, "on_pass", None)
            if cb is not None:
                try:
                    cb(label, time.perf_counter() - t0, self.n_pixels if n is None else int(n))
                except Exception:  # noqa: BLE001 — diagnostics never break a pass
                    pass

    def _read(self, i):
        """Read spectrum i and apply the preprocessing pipeline (if any)."""
        mz, inten = self.store.get(int(i))
        for t, wants_i in zip(self.transforms, self._transform_wants_index):
            mz, inten = t(mz, inten, i) if wants_i else t(mz, inten)
        return mz, inten

    # ----- parallel streaming -------------------------------------------- #
    # User-tunable worker cap for the parallel streaming passes (prime / build_features
    # / build_mz_cube). Reads are disk- and numpy-bound (both release the GIL), so a
    # thread pool overlaps them across cores. Default: leave headroom for the GUI.
    n_stream_workers: int | None = None
    # Threads that bin pixel chunks during the out-of-core cube build (see
    # _build_mz_cube_streaming); default = min(4, cores - 2). Reads are unaffected.
    n_bin_workers: int | None = None

    def _stream_workers(self) -> int:
        if self.n_stream_workers:
            return max(1, int(self.n_stream_workers))
        import os
        # Use most cores (the passes run on a background thread, so the GUI stays live);
        # leave 2 free for responsiveness, and cap at 16 to avoid I/O oversubscription.
        return max(2, min(16, (os.cpu_count() or 4) - 2))

    def _read_many(self, indices, parallel=None, apply_transforms=True):
        """Yield ``(i, mz, inten)`` for each index — reads run concurrently on a thread
        pool when the store supports it, so the expensive disk-read+decode (+transforms)
        overlap across cores. Results are yielded **in order**; only a bounded window of
        spectra is ever in flight, so the streaming memory model is preserved. The serial
        fallback is identical to looping :meth:`_read`. ``apply_transforms=False`` reads
        the raw stored spectra (used by :meth:`to_ram`, which snapshots raw intensities so
        a later preprocessing change stays correct)."""
        indices = list(indices)
        if parallel is None:
            parallel = (getattr(self.store, "supports_parallel", False)
                        and len(indices) >= 1024)
        transforms = self.transforms if apply_transforms else ()
        # which transforms want the pixel index (per-region recalibration); see _read
        wants = self._transform_wants_index if apply_transforms else ()
        if not parallel:
            for i in indices:
                mz, inten = self.store.get(int(i))
                for t, wants_i in zip(transforms, wants):
                    mz, inten = t(mz, inten, i) if wants_i else t(mz, inten)
                yield i, mz, inten
            return

        import threading
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        nw = self._stream_workers()
        store = self.store
        # Readers are owned by THIS call (one per worker thread, opened lazily, closed at
        # the end), so a concurrent _read_many on the same store — e.g. the auto cube
        # build racing "Find peaks" — never shares or closes another pass's handles.
        tl = threading.local()
        readers = []
        rlock = threading.Lock()

        def task(i):
            r = getattr(tl, "r", None)
            if r is None:
                r = store.open_reader()
                tl.r = r
                with rlock:
                    readers.append(r)
            mz, inten = store.read_with(r, int(i))
            for t, wants_i in zip(transforms, wants):
                mz, inten = t(mz, inten, i) if wants_i else t(mz, inten)
            return i, mz, inten

        it = iter(indices)
        ex = ThreadPoolExecutor(max_workers=nw)
        try:
            inflight = deque()
            for _ in range(nw * 4):                  # bounded prefetch window
                try:
                    inflight.append(ex.submit(task, next(it)))
                except StopIteration:
                    break
            while inflight:
                rec = inflight.popleft().result()    # in-order; propagates worker errors
                yield rec
                try:
                    inflight.append(ex.submit(task, next(it)))
                except StopIteration:
                    pass
        finally:
            ex.shutdown(wait=True)
            for r in readers:                        # close only the handles we opened
                if r is not None:
                    try:
                        r.close()
                    except Exception:  # noqa: BLE001
                        pass

    def set_preprocessing(self, transforms, config=None):
        """Set the per-spectrum preprocessing pipeline (list of callables that take
        and return ``(mz, intensity)``, preserving the m/z axis). Clears caches.
        ``config`` is the :func:`preprocess.build_pipeline` dict the callables came from —
        kept on the dataset so sessions can persist it and cache keys can include it."""
        self.transforms = list(transforms or [])
        # per-region recalibration needs to know which pixel it is looking at; every other
        # transform keeps the two-argument form. Resolved once here, not per spectrum.
        self._transform_wants_index = [bool(getattr(t, "needs_index", False))
                                       for t in self.transforms]
        self.preprocessing = dict(config) if (config and self.transforms) else None
        # Cap how much per-pixel normalization may amplify a faint pixel. A low-TIC pixel
        # (tissue edge / incomplete baseline / electronic spike — the ones SCiLS excludes
        # from normalization) would otherwise be divided by a near-zero factor and explode
        # into a fake hotspot. 3× lets genuine tissue normalize while bounding background
        # runaway; raise it for gentler correction, set <=0 to disable. See norm_factors.
        self.tic_max_amp = 3.0
        self._cache_gen += 1        # preprocessing changes derived numbers — invalidate result caches
        self._mean = None
        self._pix = None
        self._norm_cache = {}
        self._masked_mean_cache = {}
        self._feat = None
        self._ion_cache = {}
        self._close_cube()          # release an on-disk cube handle before dropping it
        self._cube = None
        self._cube_mean_cache = {}
        self._max = None
        self._pp_dense = None

    def cache_token(self):
        """A hashable identity that changes whenever this dataset's derived numbers
        could change. It pairs a per-instance unique id with a generation counter that is
        bumped on every in-place mutation (:meth:`set_preprocessing`,
        :meth:`set_orientation`, :meth:`release`). Derived-result caches (the feature-list
        annotation/FDR bundle, region mean spectra) key on this so switching back to a
        prior input set is an instant cache hit, while a mutated — or different — slide
        never serves a stale result. ``to_ram`` is lossless (same numbers) and does NOT
        bump the generation."""
        return (self._cache_uid, self._cache_gen)

    # ----- in-RAM acceleration -------------------------------------------- #
    def _dense(self):
        """The dense ``pixels × m/z`` matrix when this dataset has been loaded into RAM
        (:meth:`to_ram`). When preprocessing transforms are active and preserve the shared
        m/z axis (the standard continuous-mode case), the preprocessed matrix is computed
        once and cached in ``self._pp_dense`` (invalidated by :meth:`set_preprocessing` /
        :meth:`release`) so every ion image request doesn't reprocess every pixel."""
        M = getattr(self.store, "matrix", None)
        if M is None:
            return None
        if not self.transforms:
            return M
        cached = getattr(self, "_pp_dense", None)
        if cached is False:
            return None
        if cached is not None:
            return cached
        axis = self.store.shared_axis()
        if axis is None or M.shape[0] == 0 or M.nbytes > _ram_budget():
            return None
        # Probe pixel 0 to verify the active transforms preserve the shared axis
        mz0, inten0 = self._read(0)
        if len(mz0) != len(axis) or len(inten0) != M.shape[1] or not np.array_equal(mz0, axis):
            self._pp_dense = False
            return None
        pp_mat = np.empty_like(M, dtype=np.float32)
        pp_mat[0] = np.asarray(inten0, dtype=np.float32)
        n = M.shape[0]
        if n > 1:
            with self._pass("preprocess in-RAM matrix", n=n):
                for i, _mz, inten in self._read_many(range(1, n), parallel=False,
                                                     apply_transforms=True):
                    pp_mat[i] = np.asarray(inten, dtype=np.float32)
        self._pp_dense = pp_mat
        return pp_mat

    def to_ram(self, max_bytes: float | None = None, progress=None,
               parallel=None) -> bool:
        """Read the whole acquisition into a dense in-RAM float32 matrix so every
        subsequent pass is vectorized and disk-free — the big lever on a large-RAM
        machine, where the load-time bottleneck is disk I/O + per-pixel Python overhead.

        Only continuous-mode data (a shared m/z axis) is supported; processed/ragged data
        returns ``False`` (left lazy). Also returns ``False`` — leaving the lazy store in
        place — when the dense matrix would exceed the RAM budget (:func:`_ram_budget`,
        overridable via ``max_bytes`` or ``$SMILE_MSI_RAM_BUDGET_GB``), so a file too big
        for memory degrades gracefully instead of thrashing. Idempotent."""
        store = self.store
        if getattr(store, "matrix", None) is not None:
            return True                                   # already dense
        shared = store.shared_axis()
        if shared is None:
            return False                                  # processed mode: no dense matrix
        axis = np.asarray(shared, dtype=np.float64)
        n, k = self.n_pixels, len(axis)
        budget = _ram_budget() if max_bytes is None else float(max_bytes)
        if n * k * 4 > budget:
            return False                                  # would blow the RAM budget
        # Fast path: a single bulk read of the contiguous .ibd intensity block (raw, which is
        # exactly what the per-pixel snapshot below stores). Strictly guarded inside
        # read_intensity_block — None here means the layout isn't safely contiguous, so we
        # take the proven per-pixel path. Identical numbers either way.
        block = None
        bulk = getattr(store, "read_intensity_block", None)
        if bulk is not None:
            with self._pass("read into RAM (bulk block)"):
                block = bulk()
        if block is not None and block.shape == (n, k):
            mat = block
            if progress:
                progress(n, n)
        else:
            mat = np.zeros((n, k), dtype=np.float32)
            done = 0
            # snapshot RAW spectra (apply_transforms=False) so a later set_preprocessing stays
            # correct; transforms are re-applied on read just as they are for the lazy store.
            with self._pass("read into RAM (per pixel)"):
                for i, _mz, inten in self._read_many(range(n), parallel=parallel,
                                                     apply_transforms=False):
                    row = np.asarray(inten, dtype=np.float32)
                    L = min(row.shape[0], k)
                    mat[i, :L] = row[:L]
                    done += 1
                    if progress and done % 256 == 0:
                        progress(done, n)
            if progress:
                progress(n, n)
        self.store = DenseMemoryStore(self.coordinates, axis, mat, polarity=self.polarity,
                                      spec_mode=self.spec_mode,
                                      pixel_size_um=self.pixel_size_um,
                                      pixel_size_y_um=self.pixel_size_y_um)
        self.coordinates = self.store.coordinates
        return True                                       # caches stay valid (same numbers)

    def release(self) -> None:
        """Free the in-RAM dense matrix (:meth:`to_ram`) and every derived cache
        (prime stats, feature matrix, ion cube, skyline) so a streaming/cohort loader can
        reclaim this cube's memory the moment its last section is consumed — **deterministically**,
        not on GC timing. The object is left inert (its heavy buffers gone); reload from
        source to use it again. Idempotent. This is the eviction primitive
        :class:`smile_msi.cohort.SectionLoader` relies on to bound resident RAM to one cube
        across a large cohort."""
        store = getattr(self, "store", None)
        if store is not None and getattr(store, "matrix", None) is not None:
            try:
                store.matrix = None        # drop the dense pixels×bins block — the big one
            except Exception:              # noqa: BLE001 — a read-only store still frees caches below
                pass
        # the same buffer list set_preprocessing clears, plus the feature/ion caches
        self._cache_gen += 1
        self._mean = None
        self._pix = None
        self._norm_cache = {}
        self._masked_mean_cache = {}
        self._feat = None
        self._ion_cache = {}
        self._close_cube()          # release an on-disk cube handle before dropping it
        self._cube = None
        self._cube_mean_cache = {}
        self._max = None
        self._pp_dense = None

    # ----- construction ---------------------------------------------------- #
    @classmethod
    def from_imzml(cls, path: str, lazy: bool = True, max_pixels: int | None = None,
                   stride: int = 1):
        """Load an imzML dataset. ``stride > 1`` subsamples every Nth pixel for a fast
        preview of very large files; ``max_pixels`` caps the pixel count."""
        # Reuse the parse-offset sidecar from a previous open (skips the XML parse); on a
        # miss/stale cache, parse fresh (which also (re)writes the sidecar).
        store = (ImzMLStore.from_cache(path, max_pixels=max_pixels, stride=stride)
                 or ImzMLStore(path, max_pixels=max_pixels, stride=stride))
        ds = cls(store, polarity=getattr(store, "polarity", ""),
                 spec_mode=getattr(store, "spec_mode", ""), source=str(path))
        return ds

    @classmethod
    def from_arrays(cls, coordinates, mzs, intensities, polarity="", spec_mode="",
                    source="arrays"):
        store = MemoryStore(coordinates, mzs, intensities)
        return cls(store, polarity=polarity, spec_mode=spec_mode, source=source)

    # ----- geometry -------------------------------------------------------- #
    @property
    def n_pixels(self) -> int:
        return len(self.store)

    @property
    def x_range(self):
        return int(self.coordinates[:, 0].min()), int(self.coordinates[:, 0].max())

    @property
    def y_range(self):
        return int(self.coordinates[:, 1].min()), int(self.coordinates[:, 1].max())

    @property
    def _base_hw(self):
        """Unrotated (height, width) from the raw acquisition coordinate extents."""
        x_lo, x_hi = self.x_range
        y_lo, y_hi = self.y_range
        return (y_hi - y_lo + 1, x_hi - x_lo + 1)

    @property
    def width(self) -> int:
        h0, w0 = self._base_hw
        return h0 if (self.orientation % 2) else w0      # 90°/270° swap the axes

    @property
    def height(self) -> int:
        h0, w0 = self._base_hw
        return w0 if (self.orientation % 2) else h0

    @property
    def mz_range(self):
        """(min, max) m/z of the raw store, computed once per dataset. Processed-mode data
        has no shared axis, so the bounds need a pass over every spectrum: it runs through
        the parallel reader (not the store's serial fallback) and the result is handed back
        to the store, which persists it beside the file when it can."""
        cached = getattr(self, "_mz_range", None)
        if cached is not None:
            return cached
        store = self.store
        if getattr(store, "_mz_bounds_cache", None) is None and store.shared_axis() is None:
            if getattr(store, "has_fast_mz_bounds", False):
                with self._pass("m/z bounds (endpoints)"):
                    store.mz_bounds()
            else:
                with self._pass("m/z bounds"):
                    if getattr(store, "supports_parallel", False) and self.n_pixels >= 1024:
                        lo, hi = np.inf, -np.inf
                        for _, mz, _ in self._read_many(range(self.n_pixels),
                                                        apply_transforms=False):
                            mz = np.asarray(mz, dtype=np.float64)
                            if (mz.size and math.isfinite(float(mz[0]))
                                    and math.isfinite(float(mz[-1]))
                                    and float(mz[0]) <= float(mz[-1])):
                                lo = min(lo, float(mz[0]))
                                hi = max(hi, float(mz[-1]))
                            else:
                                mz = mz[np.isfinite(mz)]
                                if mz.size:
                                    lo = min(lo, float(mz.min()))
                                    hi = max(hi, float(mz.max()))
                        remember = getattr(store, "remember_mz_bounds", None)
                        if remember is not None:
                            remember(lo, hi)
                    else:
                        store.mz_bounds()                  # serial fallback, memoised by the store
        self._mz_range = tuple(store.mz_bounds())
        return self._mz_range

    def set_orientation(self, k: int):
        """Display rotation in 90°-clockwise steps (0–3). Applied at the single
        pixel→grid mapping in :meth:`_pixel_rows_cols`, so every view (ion images,
        segmentation, ROIs, exports) rotates coherently. Regions/ROIs are stored as
        per-pixel masks, not image grids, so they stay valid across orientation changes."""
        new = int(k) % 4
        if new != self.orientation:
            self._cache_gen += 1    # rotation changes ion-image geometry — invalidate result caches
        self.orientation = new

    def rotate90(self, clockwise: bool = True):
        """Rotate the displayed image 90°; returns the new orientation (0–3)."""
        self.set_orientation(self.orientation + (1 if clockwise else -1))
        return self.orientation

    def _pixel_rows_cols(self):
        """Each acquired pixel's (row, col) on the *displayed* grid, after the
        orientation rotation. Every image↔pixel mapping flows through here."""
        x0, _ = self.x_range
        y0, _ = self.y_range
        r0 = self.coordinates[:, 1] - y0
        c0 = self.coordinates[:, 0] - x0
        k = self.orientation % 4
        if k == 0:
            return r0, c0
        h0, w0 = self._base_hw
        if k == 1:                                       # 90° clockwise
            return c0, (h0 - 1 - r0)
        if k == 2:                                       # 180°
            return (h0 - 1 - r0), (w0 - 1 - c0)
        return (w0 - 1 - c0), r0                         # 270° clockwise

    # ----- physical pixel size (scale bars) -------------------------------- #
    def set_pixel_size(self, x_um, y_um=None) -> None:
        """Override the physical pixel size (µm per pixel) used for scale bars and any
        physical-distance readout. ``x_um`` is the horizontal spacing (what a horizontal
        scale bar measures against); ``y_um`` defaults to ``x_um`` (square pixels). Pass a
        non-positive / ``None`` ``x_um`` to clear it (e.g. an imzML that never recorded one,
        or a wrong value the user wants to correct). The value also propagates to the dense
        in-RAM store so it survives :meth:`to_ram`."""
        x = float(x_um) if x_um and float(x_um) > 0 else None
        y = (float(y_um) if y_um and float(y_um) > 0 else x)
        self.pixel_size_um = x
        self.pixel_size_y_um = y
        # a user correction is authoritative (and survives session save/reload); clearing it
        # drops the origin back to unknown.
        self.pixel_size_source = "user" if x else None
        # keep the backing store in sync so to_ram() / from_arrays round-trips carry it
        if hasattr(self.store, "pixel_size_um"):
            self.store.pixel_size_um = x
        if hasattr(self.store, "pixel_size_y_um"):
            self.store.pixel_size_y_um = y

    def coordinate_grid_step(self):
        """The acquisition's coordinate spacing as ``(step_x, step_y)`` integer index steps,
        from the greatest common divisor of the gaps between occupied rows/columns. A normal
        dense raster returns ``(1, 1)``; a value > 1 means the stored coordinates skip indices
        (e.g. positions written in physical units, or a sub-sampled grid), so one *displayed*
        pixel is NOT one acquired pixel and a naive ``µm / pixel_size`` scale bar is off by
        that factor. Returns ``(1, 1)`` for a degenerate (single-row/column) grid."""
        def _gcd_step(vals):
            u = np.unique(np.asarray(vals, dtype=np.int64))
            if u.size < 2:
                return 1
            return int(np.gcd.reduce(np.diff(u)))
        return (_gcd_step(self.coordinates[:, 0]), _gcd_step(self.coordinates[:, 1]))

    def pixel_size_warning(self):
        """A human-readable caution string when the scale bar may be inaccurate, else
        ``None``. Flags two independent problems: **non-square pixels** (x≠y spacing, so the
        displayed image is geometrically distorted and a single bar can't describe both axes)
        and a **non-unit coordinate grid** (see :meth:`coordinate_grid_step`, where the
        drawn bar would be wrong by the step factor). Surfaced in the UI so a bar is never
        shown as authoritative when it isn't."""
        msgs = []
        px, py = self.pixel_size_um, self.pixel_size_y_um
        if getattr(self, "pixel_size_source", None) == "derived" and px:
            msgs.append(f"pixel size ({px:g} µm) was inferred from the image extent, not "
                        f"recorded in the file — the scale bar is an estimate")
        if px and py and not math.isclose(px, py, rel_tol=1e-3):
            msgs.append(f"non-square pixels ({px:g}×{py:g} µm); the horizontal bar uses the "
                        f"x spacing, but the image is vertically distorted")
        sx, sy = self.coordinate_grid_step()
        if max(sx, sy) > 1:
            msgs.append(f"coordinates step by ({sx}, {sy}), not 1 — the displayed grid is "
                        f"coarser than the acquired grid, so the bar may be off by that factor")
        return "; ".join(msgs) if msgs else None

    def auto_scale_bar_um(self):
        """A round '1-2-5 ×10ⁿ' scale-bar length (µm) ≈ 20% of the displayed slide width, or
        ``None`` when the pixel size is unknown. The single entry point every export path uses
        so its bar sizes (and labels) identically to the live overlay
        (:meth:`gui.ion.IonView._live_scale_bar_um`) and the crop studio."""
        from .annotations import nice_scalebar_um
        px = self.pixel_size_um
        if not px or not self.width:
            return None
        return nice_scalebar_um(self.width * float(px))

    def to_image(self, values, fill=np.nan) -> np.ndarray:
        """Scatter a per-pixel vector onto the (height, width) tissue grid."""
        values = np.asarray(values, dtype=float)
        img = np.full((self.height, self.width), fill, dtype=float)
        rows, cols = self._pixel_rows_cols()
        img[rows, cols] = values
        return img

    def get_spectrum(self, i):
        return self._read(i)

    # ----- pass 1: mean spectrum + per-pixel normalization stats ----------- #
    def prime(self, progress=None):
        """Stream every spectrum once to build the mean spectrum and per-pixel
        TIC / RMS / median stats together. Idempotent (cached)."""
        if self._mean is not None and self._pix is not None:
            return
        M = self._dense()
        if M is not None:
            self._mean, self._pix = self._prime_dense(M, progress)
            return
        shared = self.store.shared_axis()
        n = self.n_pixels
        tic = np.zeros(n)
        rms = np.zeros(n)
        med = np.zeros(n)

        done = 0
        timer = self._pass("prime (mean spectrum + pixel stats)")
        timer.__enter__()
        if shared is not None:
            axis = np.asarray(shared, dtype=np.float64)
            acc = np.zeros(len(axis), dtype=np.float64)
            for i, _, inten in self._read_many(range(n)):
                inten = np.asarray(inten, dtype=np.float64)
                acc[: len(inten)] += inten
                tic[i], rms[i], med[i] = _pixel_stats(inten)
                done += 1
                if progress and done % 256 == 0:
                    progress(done, n)
            mean = acc / n
        else:
            axis = self._log_axis(self._bin_ppm)
            edges = _bin_edges(axis)
            acc = np.zeros(len(axis), dtype=np.float64)
            # Batch the bin scatter: a per-pixel bincount allocates and zero-fills an
            # nbins-long (up to 200k) array per spectrum, which dominated the pass on a
            # 4k-peak centroid slide. Bin contributions still accumulate in pixel order.
            batch_idx: list = []
            batch_w: list = []
            for i, mz, inten in self._read_many(range(n)):
                idx = np.searchsorted(edges, mz, side="right") - 1
                ok = (idx >= 0) & (idx < len(axis))
                batch_idx.append(idx[ok])
                batch_w.append(inten[ok])
                tic[i], rms[i], med[i] = _pixel_stats(inten)
                done += 1
                if len(batch_idx) >= _PRIME_BATCH:
                    acc += np.bincount(np.concatenate(batch_idx),
                                       weights=np.concatenate(batch_w), minlength=len(axis))
                    batch_idx, batch_w = [], []
                if progress and done % 256 == 0:
                    progress(done, n)
            if batch_idx:
                acc += np.bincount(np.concatenate(batch_idx),
                                   weights=np.concatenate(batch_w), minlength=len(axis))
            mean = acc / n
        timer.__exit__(None, None, None)
        if progress:
            progress(n, n)
        self._mean = (axis, mean)
        self._pix = {"tic": tic, "rms": rms, "median": med}

    def _prime_accumulator(self, n, base=0):
        """A fresh :class:`_PrimeAccumulator` on this dataset's prime axis (the shared m/z axis,
        or the ``_bin_ppm`` log axis for processed data)."""
        shared = self.store.shared_axis()
        if shared is not None:
            return _PrimeAccumulator(np.asarray(shared, dtype=np.float64), None, n, base)
        axis = self._log_axis(self._bin_ppm)
        return _PrimeAccumulator(axis, _bin_edges(axis), n, base)

    def _prime_dense(self, M, progress=None):
        """Vectorized :meth:`prime` for an in-RAM dense matrix: the mean spectrum is one
        column reduction; the per-pixel TIC / RMS / positive-median stats are computed in
        row chunks (bounded float64 temporaries) so the result is numerically identical to
        the streaming path without materializing a float64 copy of the whole matrix."""
        import warnings

        axis = np.asarray(self.store.shared_axis(), dtype=np.float64)
        n = M.shape[0]
        mean = M.sum(axis=0, dtype=np.float64) / max(n, 1)   # no big temporary
        tic = np.zeros(n)
        rms = np.zeros(n)
        med = np.zeros(n)
        step = 8192
        for s in range(0, n, step):
            C = np.asarray(M[s:s + step], dtype=np.float64)  # one chunk upcast at a time
            e = s + C.shape[0]
            tic[s:e] = C.sum(axis=1)
            rms[s:e] = np.sqrt(np.mean(C ** 2, axis=1)) if C.shape[1] else 0.0
            with warnings.catch_warnings():                  # all-non-positive row -> nan
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmedian(np.where(C > 0, C, np.nan), axis=1)
            med[s:e] = np.where(np.isfinite(m), m, 0.0)
            if progress:
                progress(min(e, n), n)
        if progress:
            progress(n, n)
        return (axis, mean), {"tic": tic, "rms": rms, "median": med}

    def _log_axis(self, bin_ppm: float, max_bins: int = 200000) -> np.ndarray:
        lo, hi = self.mz_range
        lo = max(lo, 1e-6)                       # guard non-positive m/z (degenerate data)
        if hi <= lo:
            hi = lo * 1.001
        step = bin_ppm * 1e-6
        if not np.isfinite(step) or step <= 0:   # bin_ppm<=0 → log1p(step)=0 → inf bins (int(inf) crash)
            step = 15e-6                          # fall back to a sane default ppm
        max_bins = max(int(max_bins), 1)
        nb_raw = int(np.log(hi / lo) / np.log1p(step)) + 1
        if nb_raw > max_bins:
            # Widen the bin step so max_bins spans the full [lo, hi] range instead of
            # truncating the high-mass tail (e.g. stopping at ~1477.8 m/z on 200–2000).
            if max_bins == 1:
                return np.array([lo], dtype=np.float64)
            step = float(np.expm1(np.log(hi / lo) / (max_bins - 1)))
            nb = max_bins
        else:
            nb = max(nb_raw, 1)
        return lo * (1 + step) ** np.arange(nb)

    def mean_spectrum(self, mask=None):
        """Mean intensity per m/z over all pixels (streaming, cached).

        A boolean ``mask`` restricts to a subset of pixels via a streaming pass over
        just those pixels (used for ROI/cluster signatures). Masked results are kept in
        a small exact LRU keyed by the mask, so re-selecting a region or re-overlaying
        its spectrum is instant instead of re-reading every pixel from disk."""
        if mask is None:
            self.prime()
            axis, mean = self._mean
            if axis is not None and mean is not None and len(axis) != len(mean):
                # Guard a malformed cache (e.g. a dense store whose shared axis and matrix
                # width disagree): a mismatched (axis, intensity) breaks every downstream
                # plot/writer. Trim to the shorter so the spectrum is always well-formed.
                n = min(len(axis), len(mean))
                self._mean = (np.asarray(axis)[:n], np.asarray(mean)[:n])
            return self._mean
        mask = np.asarray(mask, dtype=bool)
        key = _mask_key(mask)
        hit = self._masked_mean_cache.get(key)
        if hit is not None:
            return hit
        shared = self.store.shared_axis()
        idxs = np.flatnonzero(mask)
        with self._pass("ROI mean spectrum (streamed)", n=len(idxs)):
            if shared is not None:
                axis = np.asarray(shared, dtype=np.float64)
                acc = np.zeros(len(axis))
                for i, _, inten in self._read_many(idxs):    # parallel, like prime()/max_spectrum
                    acc[: len(inten)] += inten
            else:
                axis = self._log_axis(self._bin_ppm)
                edges = _bin_edges(axis)
                acc = np.zeros(len(axis))
                for i, mz, inten in self._read_many(idxs):
                    bi = np.searchsorted(edges, mz, side="right") - 1
                    ok = (bi >= 0) & (bi < len(axis))
                    acc += np.bincount(bi[ok], weights=inten[ok], minlength=len(axis))
        result = (axis, acc / max(len(idxs), 1))
        if len(self._masked_mean_cache) >= 8:      # bounded LRU (masks can be large)
            self._masked_mean_cache.pop(next(iter(self._masked_mean_cache)))
        self._masked_mean_cache[key] = result
        return result

    def cube_mean_spectrum(self, mask=None):
        """Fast mean spectrum from the prebuilt m/z cube — an in-memory sparse
        weighted row-sum, no disk re-read. Returns ``None`` if no cube has been built
        (call :meth:`build_mz_cube` first, i.e. "Build fast ion cache").

        Result is at the cube's bin resolution, so it's the load-bearing path for
        *instant* ROI / region spectra and the matching fast-mode backdrop — not the
        exact full-resolution mean used for analysis and export.
        """
        if self._cube is None:
            return None
        # _cube may be the in-RAM (axis, csc, edges) tuple or a lazily-read on-disk
        # CubeStore. `cube` here is the object that owns the row-sum compute and the
        # shape/nnz cache fingerprint; the store quacks like the CSC for both.
        store = self._cube if isinstance(self._cube, CubeStore) else None
        if store is not None:
            axis, cube = store.axis, store
        else:
            axis, cube, _ = self._cube
        # Region selection recomputes this CSR.T@vec on every click; memoize per (cube,
        # mask) so re-selecting a region — the common interaction — is instant. The cube's
        # id+shape+nnz fingerprints *which* cube, so a rebuilt cube (or a mutated slide,
        # which drops _cube entirely) misses automatically — no stale spectrum.
        bmask = None if mask is None else np.asarray(mask, dtype=bool)
        ckey = (id(cube), cube.shape, getattr(cube, "nnz", None),
                None if bmask is None else _mask_key(bmask))
        # _cube_mean_cache is read on the GUI thread (region select) and written on worker
        # threads (e.g. Stats A/B), so every touch is under the lock — an unguarded
        # pop(next(iter()))/insert races into "dict changed size during iteration".
        with self._cube_mean_lock:
            hit = self._cube_mean_cache.get(ckey)
        if hit is not None:
            return hit
        w = np.ones(self.n_pixels) if bmask is None else bmask.astype(float)
        n = float(w.sum())
        axis = np.asarray(axis, dtype=float)
        if n <= 0:
            return axis, np.zeros(cube.shape[1])
        if store is not None:
            # mask=None is served from the stored cube.T@ones (no data chunk read).
            # When the region mask is small relative to the slide and the cube is large
            # on disk, reading only those rows from the raw store avoids decompressing the
            # entire Zarr cube; otherwise stream bin-chunks through store.colsum(bmask).
            n_sel = int(n)
            if (bmask is not None and not self.transforms
                    and store.min_intensity is not None
                    and n_sel <= max(64, int(0.05 * self.n_pixels))
                    and store.nnz > n_sel * 4096):
                s = self._small_mask_cube_colsum(store, np.flatnonzero(bmask))
            else:
                s = store.colsum(bmask)
        else:
            s = np.asarray(cube.T @ w).ravel()  # sum over selected rows (CSR.T @ vec is fast)
        result = (axis, s / n)
        with self._cube_mean_lock:
            cache = self._cube_mean_cache
            if len(cache) >= 16:                # bounded LRU (each entry ≈ one spectrum)
                cache.pop(next(iter(cache)))
            cache[ckey] = result
        return result

    def _small_mask_cube_colsum(self, store: CubeStore, idxs: np.ndarray) -> np.ndarray:
        """Compute ``cube.T @ bmask`` by reading only the selected rows from ``self.store``
        and binning them with the cube's exact edges/min_intensity (within-pixel collisions
        summed in float64 then cast to float32, then summed across rows in float64 —
        matching the CSC cube bit-for-bit without decompressing every Zarr chunk)."""
        edges = store.edges
        nbins = store.nbins
        min_int = float(store.min_intensity or 0.0)
        shared = self.store.shared_axis()
        bi0 = valid0 = None
        if shared is not None:
            bi0 = np.searchsorted(edges, shared, side="right") - 1
            valid0 = (bi0 >= 0) & (bi0 < nbins)
        acc = np.zeros(nbins, dtype=np.float64)
        for _i, mz, inten in self._read_many(idxs, apply_transforms=False):
            cols, vals = self._bin_pixel(mz, inten, edges, nbins, min_int, bi0, valid0)
            if not cols.size:
                continue
            if cols.size == 1:
                acc[int(cols[0])] += float(np.float32(vals[0]))
            else:
                ucols, inv = np.unique(cols, return_inverse=True)
                if ucols.size == cols.size:
                    acc[cols] += vals.astype(np.float32)
                else:
                    sums = np.bincount(inv, weights=vals).astype(np.float32)
                    acc[ucols] += sums
        return acc

    def cube_max_spectrum(self, mask=None):
        """Fast skyline (per-m/z maximum) from the prebuilt m/z cube — a sparse
        column-wise max, no disk re-read. Returns ``None`` if no cube has been built
        (call :meth:`build_mz_cube` first, i.e. "Build fast ion cache").

        Result is at the cube's bin resolution, so it's the *instant* fast-mode backdrop
        for the spectrum view — not the exact full-resolution skyline used for analysis.
        """
        if self._cube is None:
            return None
        # On-disk store: stream the per-bin column-max in bin-chunks (identical result
        # to the in-RAM sparse column max below).
        if isinstance(self._cube, CubeStore):
            return self._cube.max_spectrum(mask)
        axis, cube, _ = self._cube
        axis = np.asarray(axis, dtype=float)
        if mask is not None:
            idx = np.flatnonzero(np.asarray(mask, dtype=bool))
            if idx.size == 0:
                return axis, np.zeros(cube.shape[1])
            cube = cube[idx]
        if cube.shape[0] == 0:
            return axis, np.zeros(cube.shape[1])
        mx = cube.max(axis=0)                    # sparse 1×nbins (intensities ≥ 0 → 0 is the floor)
        mx = mx.toarray().ravel() if hasattr(mx, "toarray") else np.asarray(mx).ravel()
        return axis, mx.astype(float)

    def max_spectrum(self, mask=None):
        """Skyline (maximum-projection) spectrum: the per-m/z maximum across pixels.
        Surfaces ions confined to a few pixels that the mean spectrum dilutes. A
        boolean ``mask`` restricts to a region; the whole-dataset result is cached.

        Reads stream through the shared thread pool (:meth:`_read_many`) so the per-pixel
        disk-read+decode overlaps across cores — the exact path is still O(pixels) but no
        longer single-threaded. Prefer :meth:`cube_max_spectrum` for an instant backdrop."""
        if mask is None and self._max is not None:
            return self._max
        shared = self.store.shared_axis()
        idxs = np.flatnonzero(np.asarray(mask, dtype=bool)) if mask is not None \
            else range(self.n_pixels)
        timer = self._pass("skyline (max spectrum)" if mask is None else "ROI skyline (streamed)",
                           n=len(idxs))
        timer.__enter__()
        if shared is not None:
            axis = np.asarray(shared, dtype=np.float64)
            acc = np.zeros(len(axis))
            for _, _, inten in self._read_many(idxs):
                acc[: len(inten)] = np.maximum(acc[: len(inten)], inten)
        else:
            axis = self._log_axis(self._bin_ppm)
            edges = _bin_edges(axis)
            acc = np.zeros(len(axis))
            # One maximum.at per batch of pixels instead of an nbins-long temporary per
            # pixel — identical result (max is order-free and acc starts at 0 either way).
            batch_idx: list = []
            batch_w: list = []
            for _, mz, inten in self._read_many(idxs):
                bi = np.searchsorted(edges, mz, side="right") - 1
                ok = (bi >= 0) & (bi < len(axis))
                batch_idx.append(bi[ok])
                batch_w.append(inten[ok])
                if len(batch_idx) >= _PRIME_BATCH:
                    np.maximum.at(acc, np.concatenate(batch_idx), np.concatenate(batch_w))
                    batch_idx, batch_w = [], []
            if batch_idx:
                np.maximum.at(acc, np.concatenate(batch_idx), np.concatenate(batch_w))
        timer.__exit__(None, None, None)
        result = (axis, acc)
        if mask is None:
            self._max = result
        return result

    # ----- normalization --------------------------------------------------- #
    def norm_factors(self, method: str = "none", scope=None) -> np.ndarray:
        """Per-pixel normalization divisors for the **whole slide** (one entry per pixel).

        ``scope`` is an optional array of pixel rows defining the population the mean scale is
        taken over — typically the on-tissue pixels. The returned factors still cover every
        pixel; only the constant they are divided by changes. A cross-sample analysis wants
        this, because the whole-slide mean TIC (the default) drifts with how much background
        each section carries, injecting a per-slide multiplicative bias into between-sample
        contrasts. Scoped results are not cached — they are cheap and caller-specific.
        """
        if method in (None, "none", ""):
            return np.ones(self.n_pixels)
        if scope is not None:
            self.prime()
            raw = np.asarray(self._pix[method], dtype=float)
            rows = np.asarray(scope, dtype=int)
            return _finalize_norm(raw, float(getattr(self, "tic_max_amp", 3.0)),
                                  scale_from=raw[rows] if rows.size else None)
        cached = self._norm_cache.get(method)
        if cached is not None:                # depends only on _pix (cleared with caches)
            return cached
        self.prime()
        out = _finalize_norm(self._pix[method], float(getattr(self, "tic_max_amp", 3.0)))
        self._norm_cache[method] = out
        return out

    # ----- pass 2: compact feature matrix (pixels x peaks) ----------------- #
    def _half_windows(self, centers, tol_ppm):
        """Half-width (Da) of the extraction window around each of ``centers``: ``tol_ppm``,
        widened to half the local sampling step where a shared profile axis is sampled more
        coarsely than that. A narrower window can fall between two samples and extract
        nothing (on a 10 mDa grid a 10 ppm window at m/z 282 is 5.6 mDa wide), so a real
        peak reads as absent: an isotopologue at its theoretical m/z, or a centroid that sits
        between samples. Half a step is the narrowest window that always holds the nearest
        sample. A step more than twice its neighbours' is a gap in the axis, not sampling,
        and is not bridged."""
        centers = np.asarray(centers, dtype=float)
        win = centers * tol_ppm / 1e6
        axis = self.store.shared_axis()
        if axis is None or len(axis) < 4:
            return win
        j = np.clip(np.searchsorted(axis, centers) - 1, 1, len(axis) - 3)   # j, j+1 straddle it
        step = axis[j + 1] - axis[j]
        neighbour = np.minimum(axis[j] - axis[j - 1], axis[j + 2] - axis[j + 1])
        half = np.where(step <= 2.0 * neighbour, 0.5 * step * (1 + 1e-9), 0.0)
        return np.maximum(win, half)

    def build_features(self, peaks, tol_ppm: float = DEFAULT_TOL_PPM, reduce: str = "sum",
                       progress=None) -> np.ndarray:
        """Stream once to extract integrated intensity at each peak m/z for every
        pixel. Result is cached; ion images for these peaks are then instant."""
        peaks = np.asarray(peaks, dtype=float)
        n, p = self.n_pixels, len(peaks)
        mat = np.zeros((n, p), dtype=np.float32)
        win = self._half_windows(peaks, tol_ppm)
        lo = peaks - win
        hi = peaks + win
        # When peaks densely cover the spectrum a prefix-sum is cheaper; otherwise
        # summing each small window directly wins (the usual case: few wide peaks on
        # a long profile spectrum). Pick per spectrum.
        dense = p >= 256
        # Continuous mode: every pixel shares one m/z axis, so the window bounds are the
        # same for all pixels — compute them once instead of n redundant searchsorts.
        shared = self.store.shared_axis()
        a0 = np.searchsorted(shared, lo, side="left") if shared is not None else None
        b0 = np.searchsorted(shared, hi, side="right") if shared is not None else None
        # In-RAM dense path: each peak window is one vectorized reduction down all pixels
        # (p reductions over n rows, vs the n×p per-pixel streaming loop).
        M = self._dense()
        if M is not None and a0 is not None:
            for j in range(p):
                a, b = int(a0[j]), int(b0[j])
                if b <= a:
                    continue
                seg = M[:, a:b]
                if reduce == "max":
                    mat[:, j] = seg.max(axis=1)
                else:
                    s = seg.sum(axis=1, dtype=np.float64)
                    mat[:, j] = s / (b - a) if reduce == "mean" else s
            if progress:
                progress(n, n)
            self._feat = _Features(peaks=peaks, matrix=mat, tol_ppm=tol_ppm, reduce=reduce)
            return mat
        done = 0
        red_mode = 0 if reduce == "sum" else (1 if reduce == "max" else 2)
        use_nb_search = (_HAS_NUMBA and a0 is None and p > 0)
        lo_c = np.ascontiguousarray(lo, dtype=np.float64)
        hi_c = np.ascontiguousarray(hi, dtype=np.float64)
        a0_c = np.ascontiguousarray(a0, dtype=np.int64) if a0 is not None else None
        b0_c = np.ascontiguousarray(b0, dtype=np.int64) if b0 is not None else None
        with self._pass(f"extract {p} feature(s)"):
            for i, mz, inten in self._read_many(range(n)):
                if use_nb_search:
                    _search_and_reduce_nb(
                        np.ascontiguousarray(mz, dtype=np.float64),
                        np.ascontiguousarray(inten, dtype=np.float64),
                        lo_c, hi_c, red_mode, mat[i])
                elif a0_c is not None and _HAS_NUMBA:
                    _reduce_windows_nb(
                        np.ascontiguousarray(inten, dtype=np.float64),
                        a0_c, b0_c, red_mode, mat[i])
                else:
                    if a0 is not None:
                        a, b = a0, b0
                    else:
                        a = np.searchsorted(mz, lo, side="left")
                        b = np.searchsorted(mz, hi, side="right")
                    if reduce != "max" and dense:
                        csum = np.concatenate(([0.0], np.cumsum(inten)))
                        sums = csum[b] - csum[a]
                        mat[i] = sums / np.maximum(b - a, 1) if reduce == "mean" else sums
                    else:
                        _reduce_windows(inten, a, b, reduce, mat[i])
                done += 1
                if progress and done % 256 == 0:
                    progress(done, n)
        if progress:
            progress(n, n)
        self._feat = _Features(peaks=peaks, matrix=mat, tol_ppm=tol_ppm, reduce=reduce)
        return mat

    def ensure_features(self, peaks, tol_ppm: float = DEFAULT_TOL_PPM, reduce: str = "sum",
                        progress=None) -> np.ndarray:
        """Build the feature matrix for ``peaks`` only if not already cached with
        the same peaks/tolerance/reduce. Supports exact hits, subset slicing, and
        incremental column caching (reusing already-cached columns and extracting
        only the missing ones). Returns the raw (un-normalized) matrix."""
        peaks = np.asarray(peaks, dtype=float)
        f = self._feat
        if f is not None and f.tol_ppm == tol_ppm and f.reduce == reduce:
            if len(f.peaks) == len(peaks) and np.array_equal(f.peaks, peaks):
                return f.matrix                          # exact cache hit
            have_idx = {}
            for j, m in enumerate(f.peaks):
                have_idx.setdefault(float(m), j)
            present_dst, present_src = [], []
            missing_dst, missing_mzs = [], []
            missing_pos: dict[float, int] = {}
            missing_map = []
            for idx_dst, m in enumerate(peaks):
                mf = float(m)
                src_j = have_idx.get(mf)
                if src_j is not None:
                    present_dst.append(idx_dst)
                    present_src.append(src_j)
                else:
                    u = missing_pos.get(mf)
                    if u is None:
                        u = len(missing_mzs)
                        missing_pos[mf] = u
                        missing_mzs.append(mf)
                    missing_dst.append(idx_dst)
                    missing_map.append(u)
            if not missing_mzs:
                # Subset / reorder: slice matching columns out of the cached matrix.
                cols = np.asarray(present_src, dtype=int)
                self._feat = _Features(peaks=peaks.copy(), matrix=f.matrix[:, cols],
                                       tol_ppm=tol_ppm, reduce=reduce)
                if progress:
                    progress(self.n_pixels, self.n_pixels)
                return self._feat.matrix
            if present_dst:
                # Incremental extraction: extract ONLY the missing columns and merge with cache.
                old_mat = f.matrix
                miss_mat = self.build_features(np.asarray(missing_mzs, dtype=float),
                                               tol_ppm=tol_ppm, reduce=reduce,
                                               progress=progress)
                mat = np.empty((self.n_pixels, len(peaks)), dtype=np.float32)
                mat[:, present_dst] = old_mat[:, present_src]
                mat[:, missing_dst] = miss_mat[:, missing_map]
                self._feat = _Features(peaks=peaks.copy(), matrix=mat,
                                       tol_ppm=tol_ppm, reduce=reduce)
                return mat
        self.build_features(peaks, tol_ppm=tol_ppm, reduce=reduce, progress=progress)
        return self._feat.matrix

    @property
    def feature_peaks(self):
        return None if self._feat is None else self._feat.peaks

    # ----- learned ion embeddings (in-memory cache) ------------------------ #
    def get_ion_embedding(self, key):
        """Return a cached :class:`smile_msi.ionembed.IonEmbedding` for ``key`` (a hashable
        cache key, e.g. ``(peaks_hash, tol_ppm, norm, dim, random_state)``), or ``None``.

        A small in-memory store (like the feature-matrix cache) so re-running learned
        co-localization doesn't retrain; not part of the constructor or serialization."""
        return self._ion_embedding.get(key)

    def set_ion_embedding(self, key, emb) -> None:
        """Cache a trained :class:`smile_msi.ionembed.IonEmbedding` under ``key`` (see
        :meth:`get_ion_embedding`)."""
        self._ion_embedding[key] = emb

    def feature_matrix(self, norm: str = "none") -> np.ndarray:
        """Normalized copy of the cached feature matrix (pixels x peaks). TIC/RMS/median
        normalization for MSI: Deininger et al. (2011), doi:10.1007/s00216-011-4929-z."""
        if self._feat is None:
            raise RuntimeError("call build_features(peaks) first")
        return self._feat.matrix / self.norm_factors(norm)[:, None]

    def features_for_rows(self, peaks, rows, tol_ppm: float = DEFAULT_TOL_PPM, reduce: str = "sum",
                          norm: str = "none") -> np.ndarray:
        """The normalized ``(len(rows) × peaks)`` feature matrix for **only** the given pixel
        rows, extracted *without* building or caching the whole-slide matrix.

        For a cohort/embedding caller that keeps a capped random subsample (or one region) of a
        million-pixel slide, this avoids the ``O(n_pixels × peaks)`` extraction and the float64
        copy spike of :meth:`feature_matrix`. With a dense in-RAM cube it reduces only the
        selected rows (bounding the transient to ``len(rows) × bins``) and is **numerically
        identical** to ``feature_matrix(norm)[rows]``. Without a dense cube it **streams only
        those pixels** (no whole-slide ``ensure_features``/``prime`` pass) and computes the
        per-pixel normalization scale over the requested subset — a global constant that the
        downstream per-feature z-scoring removes. The whole-slide ``_feat`` cache is untouched."""
        rows = np.asarray(rows, dtype=int)
        peaks = np.asarray(peaks, dtype=float)
        M = self._dense()
        shared = self.store.shared_axis() if M is not None else None
        if M is None or shared is None:
            # No dense cube: **stream only the requested pixels** and build their features
            # inline — so a cohort region-mean run touches a fraction of a large slide instead
            # of the whole-slide ensure_features + prime passes (the big win for a single big
            # slide). Per-pixel TIC/RMS/median normalization is computed from the same streamed
            # spectra (scale over this subset; a global constant z-scoring later removes anyway).
            order = {int(r): k for k, r in enumerate(rows)}
            out = np.zeros((rows.size, peaks.size), dtype=np.float32)
            win = self._half_windows(peaks, tol_ppm)
            lo, hi = peaks - win, peaks + win
            facs = np.ones(rows.size)
            want_norm = norm not in (None, "none", "")
            for i, mz, inten in self._read_many(rows):
                k = order.get(int(i))
                if k is None:
                    continue
                a = np.searchsorted(mz, lo, side="left")
                b = np.searchsorted(mz, hi, side="right")
                _reduce_windows(inten, a, b, reduce, out[k])
                if want_norm:
                    facs[k] = (float(np.sqrt(np.mean(inten * inten))) if norm == "rms"
                               else _positive_median(inten) if norm == "median"
                               else float(inten.sum()))            # tic / sum
            if want_norm:
                g = _finalize_norm(facs, float(getattr(self, "tic_max_amp", 3.0)))
                out = out / g[:, None]
            return out
        win = self._half_windows(peaks, tol_ppm)          # norm_factors() primes lazily if norm!=none
        a0 = np.searchsorted(shared, peaks - win, side="left")
        b0 = np.searchsorted(shared, peaks + win, side="right")
        sub = M[rows]                                    # (len(rows) × bins) — bounded by the cap
        out = np.zeros((rows.size, peaks.size), dtype=np.float32)
        for j in range(peaks.size):
            a, b = int(a0[j]), int(b0[j])
            if b <= a:
                continue
            seg = sub[:, a:b]
            if reduce == "max":
                out[:, j] = seg.max(axis=1)
            else:
                s = seg.sum(axis=1, dtype=np.float64)
                out[:, j] = s / (b - a) if reduce == "mean" else s
        if norm not in (None, "none", ""):
            out = out / self.norm_factors(norm)[rows][:, None]
        return out

    def _feature_index(self, mz: float):
        if self._feat is None:
            return None
        d = np.abs(self._feat.peaks - mz)
        j = int(np.argmin(d))
        tol = mz * self._feat.tol_ppm / 1e6
        return j if d[j] <= tol else None

    # ----- fast ion-image cube (sparse pixels × m/z bins) ------------------ #
    def estimate_cube_bytes(self, bin_ppm: float = 15.0, max_bins: int = 60000,
                            min_intensity: float = 0.0, sample: int = 64) -> int:
        """Estimate the in-RAM cube size in bytes by sampling ``sample`` spectra and scaling
        the mean distinct-bins-per-pixel by the pixel count. Cheap (a handful of reads) — used
        to choose between the fast in-RAM build and the bounded-memory streaming build."""
        n = self.n_pixels
        if n == 0:
            return 0
        lo, hi = self.mz_range
        lo = max(lo, 1e-6)
        need_ppm = ((hi / lo) ** (1.0 / max_bins) - 1.0) * 1e6 if hi > lo else bin_ppm
        axis = self._log_axis(max(bin_ppm, need_ppm), max_bins)
        edges = _bin_edges(axis)
        nbins = len(axis)
        shared = self.store.shared_axis()
        bi0 = valid0 = None
        if shared is not None:
            bi0 = np.searchsorted(edges, shared, side="right") - 1
            valid0 = (bi0 >= 0) & (bi0 < nbins)
        idxs = np.unique(np.linspace(0, n - 1, min(sample, n)).astype(int))
        total = cnt = 0
        for i, mz, inten in self._read_many(idxs):
            cols, _ = self._bin_pixel(mz, inten, edges, nbins, min_intensity, bi0, valid0)
            total += int(np.unique(cols).size) if cols.size else 0
            cnt += 1
        if cnt == 0:
            return 0
        nnz_est = total / cnt * n
        return int(nnz_est * 8)              # data(4) + indices(4) per entry; indptr negligible

    def _bin_pixel(self, mz, inten, edges, nbins, min_intensity, bi0=None, valid0=None):
        """Bin one spectrum to ``(cols int32, vals float64)`` — the per-pixel work shared by
        the in-RAM and streaming cube builds, so both emit byte-identical entries. ``bi0``/
        ``valid0`` are the precomputed shared-axis bin indices (continuous mode); when absent
        the bins are searched per spectrum."""
        if bi0 is not None:
            mask = valid0 & (inten > min_intensity)
            cols = bi0[mask]
        else:
            bi = np.searchsorted(edges, mz, side="right") - 1
            mask = (bi >= 0) & (bi < nbins) & (inten > min_intensity)
            cols = bi[mask]
        return cols.astype(np.int32), np.asarray(inten[mask], dtype=np.float64)

    def build_mz_cube(self, bin_ppm: float = 15.0, max_bins: int = 60000,
                      min_intensity: float = 0.0, progress=None,
                      out_path=None, fingerprint: str = "", max_ram_bytes=None,
                      prime: bool = False):
        """Stream once to build a sparse ``pixels × m/z-bin`` matrix. Afterwards an
        ion image at ANY m/z is a fast column-range slice (no file re-read) — the
        load-bearing path for browsing large files. Bins are ``bin_ppm`` ppm wide,
        so the result is a fast *approximation* at that resolution; picked-peak
        images still come from the exact feature matrix.

        With ``out_path`` set, the cube is assembled **out-of-core** straight into a
        :class:`~smile_msi.cubestore.CubeStore` at that path (Phase-2 streaming build):
        the whole cube never sits in RAM, so peak build memory is bounded by
        ``max_ram_bytes`` (default 256 MB) instead of ~4× the cube. ``_cube`` then becomes
        the lazily-read store. Without ``out_path`` the legacy in-RAM build runs unchanged.

        ``prime=True`` folds :meth:`prime` into the same read when its results are not
        cached yet — the mean spectrum and per-pixel stats come out of this one pass, so a
        disk-backed slide is read once on open instead of twice."""
        from scipy import sparse

        fuse_prime = bool(prime) and (self._mean is None or self._pix is None)

        # widen bins if needed so the cube spans the full m/z range within max_bins
        lo, hi = self.mz_range
        lo = max(lo, 1e-6)
        need_ppm = ((hi / lo) ** (1.0 / max_bins) - 1.0) * 1e6 if hi > lo else bin_ppm
        axis = self._log_axis(max(bin_ppm, need_ppm), max_bins)
        edges = _bin_edges(axis)
        n = self.n_pixels
        nbins = len(axis)
        # Continuous mode: bin index is identical for every pixel, so compute it (and the
        # in-range validity) once instead of an n× searchsorted in the per-pixel loop.
        shared = self.store.shared_axis()
        bi0 = None
        valid0 = None
        if shared is not None:
            bi0 = np.searchsorted(edges, shared, side="right") - 1
            valid0 = (bi0 >= 0) & (bi0 < nbins)

        if out_path is not None:
            # The streaming build writes straight into a Zarr CubeStore. If zarr/numcodecs
            # aren't importable (a source install predating the cube store, or a frozen build
            # missing the hidden import) don't crash the whole cache build — drop to the in-RAM
            # path below, which needs neither. The on-disk sidecar just isn't written; the cube
            # cache is a best-effort optimisation (see cubestore.py and session.save_cube).
            try:
                import numcodecs  # noqa: F401 — preflight: streaming build needs the store
                import zarr  # noqa: F401
            except ImportError:
                out_path = None
            else:
                return self._build_mz_cube_streaming(
                    out_path, axis=axis, edges=edges, nbins=nbins, bi0=bi0, valid0=valid0,
                    min_intensity=min_intensity, bin_ppm=bin_ppm, fingerprint=fingerprint,
                    max_ram_bytes=max_ram_bytes, progress=progress, prime=fuse_prime)
        # Assemble the cube in pixel CHUNKS: each chunk becomes a compact float32 CSR block
        # and the blocks are vstacked at the end. This bounds the transient COO memory to
        # one chunk (int32 indices) instead of holding a list of arrays for EVERY pixel and
        # then concatenating them — the int64 list-of-arrays + concatenate + per-pixel
        # nbins-wide bincount were the ~3 MB/pixel blow-up that drove large profile slides
        # into swap (29 GB at 200×200). Duplicate (row, col) entries within a pixel are
        # summed by the CSR constructor (in float64, before the float32 cast), so the result
        # is numerically identical to the old per-point bincount — no per-pixel bincount and
        # no nbins-wide temporary needed.
        CHUNK = 8192
        parts: list = []
        buf_r: list = []
        buf_c: list = []
        buf_v: list = []
        base = 0
        in_chunk = 0
        done = 0

        def flush(end):
            nonlocal buf_r, buf_c, buf_v
            nrows = end - base
            if buf_r:
                r = (np.concatenate(buf_r) - base).astype(np.int32)
                c = np.concatenate(buf_c)
                v = np.concatenate(buf_v)                     # float64 → sums collisions exactly
            else:
                r = np.empty(0, np.int32)
                c = np.empty(0, np.int32)
                v = np.empty(0, np.float64)
            part = sparse.csr_matrix((v, (r, c)), shape=(nrows, nbins))
            parts.append(part.astype(np.float32))             # store compact; sums already done
            buf_r, buf_c, buf_v = [], [], []

        pa = self._prime_accumulator(n) if fuse_prime else None
        timer = self._pass("cube build (in RAM)" + (" + prime" if pa is not None else ""))
        timer.__enter__()
        for i, mz, inten in self._read_many(range(n)):
            if pa is not None:
                pa.add(i, mz, inten)
            cols, vals = self._bin_pixel(mz, inten, edges, nbins, min_intensity, bi0, valid0)
            if cols.size:
                buf_r.append(np.full(cols.size, i, dtype=np.int64))
                buf_c.append(cols)
                buf_v.append(vals)
            in_chunk += 1
            done += 1
            if progress and done % 256 == 0:
                progress(done, n)
            if in_chunk >= CHUNK:
                flush(base + in_chunk)
                base += in_chunk
                in_chunk = 0
        if in_chunk:
            flush(base + in_chunk)
        timer.__exit__(None, None, None)
        if pa is not None:
            self._mean, self._pix = pa.result(n)
        if progress:
            progress(n, n)
        cube = (sparse.vstack(parts, format="csc") if parts
                else sparse.csc_matrix((n, nbins), dtype=np.float32))
        self._close_cube()          # a rebuild over a reopened on-disk cube must free its handle
        self._cube = (axis, cube, edges)
        # Building (or rebuilding at a new bin_ppm/min_intensity) the cube changes which
        # ion-extraction path ion_vector takes for non-picked m/z — _cube_ion's binned
        # approximation vs the exact _cached_stream_ion — so isotope/ROI/FDR numbers in a
        # feature-list bundle differ before vs after the cube exists. Bump the generation so
        # cache_token() changes and the feature-list cache can't serve a pre-cube bundle.
        self._cache_gen += 1
        return self._cube

    def _build_mz_cube_streaming(self, out_path, *, axis, edges, nbins, bi0, valid0,
                                 min_intensity, bin_ppm, fingerprint, max_ram_bytes, progress,
                                 prime=False):
        """Out-of-core cube build (see :meth:`build_mz_cube`): the cube is written straight to
        a :class:`CubeStore` at ``out_path`` so it never sits in RAM whole.

        Two passes, both memory-bounded:

        * **Pass 1** streams the spectra in pixel chunks, bins each chunk into one block CSR
          (the same construction as the in-RAM build, so within-pixel bin collisions sum
          identically) and spills its ``(row, col, value)`` entries into a fixed number of
          **column-range bucket files**, each chunk's slice grouped by bucket. Only one chunk
          is resident; chunks are bounded by entry count, not pixel count.
        * **Pass 2** turns each bucket into canonical CSC: a bucket that fits the RAM budget
          is loaded once and stable-sorted by column (rows stay ascending because chunks
          were spilled in pixel order and the grouping was stable); an oversize bucket is
          split into column sub-bands, each selected by one scan of *that bucket only*. The
          sorted ``data``/``indices`` block streams to the store and the per-column sums (the
          mean-spectrum numerator) accumulate in float64 exactly as ``cube.T @ ones``.

        Spill I/O is a small constant multiple of the entry count regardless of the budget.
        The previous design re-scanned the whole spill once per column band, which on a
        600M-entry slide with the old 128 MB default meant ~200 full scans of a 7 GB spill.
        The result is byte-identical to building the CSC in RAM and calling
        :meth:`CubeStore.create`."""
        import os
        import tempfile

        from scipy import sparse

        n = self.n_pixels
        dest_dir = os.path.dirname(str(out_path)) or "."
        budget = int(max_ram_bytes) if max_ram_bytes else _cube_build_budget()
        entry_dt = np.dtype([("r", "<i4"), ("c", "<i4"), ("v", "<f4")])
        _PER_ENTRY = 44                           # spill + contiguous copy + argsort + sorted out
        # Chunks are binned on a small thread pool (COO→CSR, grouping, bincount all release
        # the GIL) while the consumer keeps draining the reader; commits — the bucket-file
        # appends and the column counts — happen on the consumer in submission order, so the
        # spill is byte-identical to a serial build. The transient budget (~96 B per entry:
        # the int32/int32/float64 buffers, their concatenation, the COO→CSR block and the
        # grouped copies) is split across the in-flight chunks; a chunk never drops below 64k
        # entries and never exceeds 16M.
        import os as _os
        nbin_workers = (max(1, int(self.n_bin_workers)) if self.n_bin_workers
                        else max(1, min(4, (_os.cpu_count() or 2) - 2)))
        chunk_entries = int(min(max(budget // (96 * nbin_workers), 1 << 16), 16 << 20))
        nbuckets = int(max(1, min(32, nbins)))
        bucket_edges = np.linspace(0, nbins, nbuckets + 1).astype(np.int64)
        bucket_paths = []
        for b in range(nbuckets):
            fd, p = tempfile.mkstemp(prefix=f".cube_spill_{b:02d}_", suffix=".bin", dir=dest_dir)
            os.close(fd)
            bucket_paths.append(p)
        col_counts = np.zeros(nbins, dtype=np.int64)
        nnz = 0
        writer = None
        try:
            # --- pass 1: stream → block CSR per chunk (pool) → bucketed spill, in pixel order ---
            from collections import deque
            from concurrent.futures import ThreadPoolExecutor

            def bin_chunk(buf_mz, buf_in, base, nrows):
                """Pure: one chunk of raw spectra (pixels base..base+nrows-1, in order) →
                (per-column counts, nnz, [(bucket, bytes)], prime partial). Binning each
                spectrum happens here too, so the consumer only hands spectra over."""
                pa = self._prime_accumulator(nrows, base) if prime else None
                rows_l, cols_l, vals_l = [], [], []
                use_fast_nb = (_HAS_NUMBA and min_intensity >= 0.0)
                if use_fast_nb:
                    all_sorted = True
                    fast_rows, fast_cols, fast_vals = [], [], []
                    for k in range(nrows):
                        mz_k = buf_mz[k]
                        in_k = buf_in[k]
                        if pa is not None:
                            pa.add(k, mz_k, in_k)
                        if bi0 is not None:
                            c_k, v_k, ok = _bin_pixel_shared_nb(
                                np.ascontiguousarray(in_k, dtype=np.float64),
                                bi0, valid0, float(min_intensity))
                        else:
                            c_k, v_k, ok = _bin_pixel_processed_nb(
                                np.ascontiguousarray(mz_k, dtype=np.float64),
                                np.ascontiguousarray(in_k, dtype=np.float64),
                                edges, int(nbins), float(min_intensity))
                        if not ok:
                            all_sorted = False
                            break
                        if c_k.size:
                            fast_rows.append(np.full(c_k.size, base + k, dtype=np.int32))
                            fast_cols.append(c_k)
                            fast_vals.append(v_k)
                    if all_sorted:
                        if not fast_rows:
                            return None, 0, [], pa
                        rows = np.concatenate(fast_rows)
                        cols = np.concatenate(fast_cols)
                        vals = np.concatenate(fast_vals)
                        bid = (np.searchsorted(bucket_edges, cols, side="right") - 1).astype(np.uint8)
                        order = np.argsort(bid, kind="stable")
                        rows, cols, vals, bid = rows[order], cols[order], vals[order], bid[order]
                        counts = np.bincount(cols, minlength=nbins)
                        bounds = np.searchsorted(bid, np.arange(nbuckets + 1, dtype=np.uint8))
                        blobs = []
                        for b in range(nbuckets):
                            lo, hi = int(bounds[b]), int(bounds[b + 1])
                            if hi <= lo:
                                continue
                            rec = np.empty(hi - lo, dtype=entry_dt)
                            rec["r"] = rows[lo:hi]
                            rec["c"] = cols[lo:hi]
                            rec["v"] = vals[lo:hi]
                            blobs.append((b, rec.tobytes()))
                        return counts, int(cols.size), blobs, pa
                    # Unsorted spectrum encountered: reset prime accumulator and use CSR path
                    pa = self._prime_accumulator(nrows, base) if prime else None

                for k in range(nrows):
                    if pa is not None:
                        pa.add(k, buf_mz[k], buf_in[k])
                    cols_i, vals_i = self._bin_pixel(buf_mz[k], buf_in[k], edges, nbins,
                                                     min_intensity, bi0, valid0)
                    if cols_i.size:
                        rows_l.append(np.full(cols_i.size, k, dtype=np.int32))
                        cols_l.append(cols_i)
                        vals_l.append(vals_i)
                if not rows_l:
                    return None, 0, [], pa
                r = np.concatenate(rows_l)
                c = np.concatenate(cols_l)
                v = np.concatenate(vals_l)                    # float64 → sums collisions exactly
                part = sparse.csr_matrix((v, (r, c)), shape=(nrows, nbins)).astype(np.float32)
                if part.nnz == 0:
                    return None, 0, [], pa
                rows = np.repeat(np.arange(nrows, dtype=np.int32) + np.int32(base),
                                 np.diff(part.indptr))
                cols = part.indices.astype(np.int32)
                vals = part.data
                # group by bucket only (a stable radix pass on uint8 keys); the per-column
                # sort happens once per bucket in pass 2.
                bid = (np.searchsorted(bucket_edges, cols, side="right") - 1).astype(np.uint8)
                order = np.argsort(bid, kind="stable")
                rows, cols, vals, bid = rows[order], cols[order], vals[order], bid[order]
                counts = np.bincount(cols, minlength=nbins)
                bounds = np.searchsorted(bid, np.arange(nbuckets + 1, dtype=np.uint8))
                blobs = []
                for b in range(nbuckets):
                    lo, hi = int(bounds[b]), int(bounds[b + 1])
                    if hi <= lo:
                        continue
                    rec = np.empty(hi - lo, dtype=entry_dt)
                    rec["r"] = rows[lo:hi]
                    rec["c"] = cols[lo:hi]
                    rec["v"] = vals[lo:hi]
                    blobs.append((b, rec.tobytes()))
                return counts, int(cols.size), blobs, pa

            prime_all = self._prime_accumulator(n) if prime else None

            def commit(fut):
                nonlocal nnz
                counts, k, blobs, pa = fut.result()    # propagates a worker error
                if pa is not None:
                    prime_all.merge(pa)
                if counts is None:
                    return
                col_counts[:] += counts
                nnz += k
                for b, blob in blobs:
                    with open(bucket_paths[b], "ab") as fh:
                        fh.write(blob)

            buf_mz: list = []
            buf_in: list = []
            base = 0
            in_chunk = 0
            in_entries = 0
            inflight: deque = deque()
            pool = ThreadPoolExecutor(max_workers=nbin_workers)
            pass1 = self._pass("cube build pass 1 (bin + spill)" + (" + prime" if prime else ""))
            pass1.__enter__()
            try:
                for i, mz, inten in self._read_many(range(n)):
                    buf_mz.append(mz)
                    buf_in.append(inten)
                    in_entries += len(mz)
                    in_chunk += 1
                    if progress and (i & 255) == 0:
                        progress(i, 2 * n)             # pass 1 is the first half of the bar
                    if in_entries >= chunk_entries:
                        inflight.append(pool.submit(bin_chunk, buf_mz, buf_in, base, in_chunk))
                        buf_mz, buf_in = [], []
                        base += in_chunk
                        in_chunk = 0
                        in_entries = 0
                        while len(inflight) > nbin_workers:   # bounded window, in-order commit
                            commit(inflight.popleft())
                if in_chunk:
                    inflight.append(pool.submit(bin_chunk, buf_mz, buf_in, base, in_chunk))
                while inflight:
                    commit(inflight.popleft())
            finally:
                pool.shutdown(wait=True)
                pass1.__exit__(None, None, None)
            if prime_all is not None:
                self._mean, self._pix = prime_all.result(n)   # stored into the sidecar below

            indptr = np.empty(nbins + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(col_counts, out=indptr[1:])

            # --- pass 2: each bucket → canonical CSC block(s), streamed to the store ---
            colsum = np.zeros(nbins, dtype=np.float64)
            colmax = np.zeros(nbins, dtype=np.float64)
            writer = CubeStore.create_streaming(
                out_path, axis=axis, edges=edges, indptr=indptr, nnz=nnz,
                fingerprint=fingerprint, n_pixels=n, bin_ppm=bin_ppm,
                min_intensity=min_intensity)

            def emit(cols, rows, vals, c0, c1):
                # uint16 radix sort when the band spans <= 65536 columns (~25x faster than
                # int32 mergesort/timsort), with uint32 fallback; stable sort preserves
                # ascending row order → canonical CSC.
                span = c1 - c0
                if span <= 65536:
                    keys = (cols - np.int32(c0)).astype(np.uint16)
                else:
                    keys = (cols - np.int32(c0)).astype(np.uint32)
                order = np.argsort(keys, kind="stable")
                data_block = vals[order]
                idx_block = rows[order]
                writer.write_block(data_block, idx_block)
                # per-column sums & maxes for this band, float64-accumulated == (cube.T @ ones)[c0:c1]
                local = indptr[c0:c1 + 1] - indptr[c0]
                nzc = np.where(np.diff(local) > 0)[0]
                if nzc.size:
                    d64 = data_block.astype(np.float64)
                    starts = local[nzc]
                    colsum[c0 + nzc] = np.add.reduceat(d64, starts)
                    colmax[c0 + nzc] = np.maximum.reduceat(d64, starts)

            scan = 1 << 22                            # entries per bucket-scan chunk (bounded RAM)
            pass2 = self._pass("cube build pass 2 (sort + write)", n=0)
            pass2.__enter__()
            for b in range(nbuckets):
                c0, c1 = int(bucket_edges[b]), int(bucket_edges[b + 1])
                m = os.path.getsize(bucket_paths[b]) // entry_dt.itemsize
                if c1 <= c0 or m == 0:
                    continue
                nsub = max(1, int(math.ceil(m * _PER_ENTRY / max(budget, 1))))
                if nsub == 1:
                    rec = np.fromfile(bucket_paths[b], dtype=entry_dt)
                    emit(np.ascontiguousarray(rec["c"]), np.ascontiguousarray(rec["r"]),
                         np.ascontiguousarray(rec["v"]), c0, c1)
                    rec = None
                else:
                    sub_edges = np.linspace(c0, c1, min(nsub, c1 - c0) + 1).astype(np.int64)
                    with open(bucket_paths[b], "rb") as rd:
                        for s in range(len(sub_edges) - 1):
                            s0, s1 = int(sub_edges[s]), int(sub_edges[s + 1])
                            if s1 <= s0:
                                continue
                            rd.seek(0)
                            sel_r, sel_c, sel_v = [], [], []
                            remaining = m
                            while remaining > 0:
                                k = min(scan, remaining)
                                remaining -= k
                                rec = np.fromfile(rd, dtype=entry_dt, count=k)
                                keep = (rec["c"] >= s0) & (rec["c"] < s1)
                                if keep.any():
                                    sel_r.append(rec["r"][keep])
                                    sel_c.append(rec["c"][keep])
                                    sel_v.append(rec["v"][keep])
                            if sel_c:
                                emit(np.concatenate(sel_c), np.concatenate(sel_r),
                                     np.concatenate(sel_v), s0, s1)
                            sel_r = sel_c = sel_v = None
                if progress:
                    progress(n + int((b + 1) / nbuckets * n), 2 * n)
            pass2.__exit__(None, None, None)
            mean = self._mean if getattr(self, "_mean", None) is not None else None
            pix = self._pix if getattr(self, "_pix", None) is not None else None
            # A rebuild over the store being replaced (preprocessing change, manual rebuild):
            # release its handle first so the atomic replace works on Windows too.
            cur = self._cube
            if isinstance(cur, CubeStore) and cur.path and \
                    os.path.abspath(cur.path) == os.path.abspath(str(out_path)):
                self._close_cube()
            store = writer.finalize(colsum, colmax=colmax, mean=mean, pix=pix)
            writer = None
        except BaseException:
            if writer is not None:
                writer.abort()
            raise
        finally:
            for p in bucket_paths:
                try:
                    os.remove(p)
                except OSError:
                    pass
        if progress:
            progress(2 * n, 2 * n)
        self._close_cube()
        self._cube = store
        self._cache_gen += 1
        return self._cube

    def _close_cube(self):
        """Release an on-disk :class:`CubeStore`'s file handle before ``_cube`` is dropped
        or replaced (rebuild / preprocessing change / release). A no-op for the in-RAM
        tuple. On Windows a lingering open handle would block the atomic replace of a
        rebuilt cube, so close deterministically rather than waiting on GC."""
        cube = getattr(self, "_cube", None)
        if isinstance(cube, CubeStore):
            cube.close()

    def _cube_ion(self, mz, tol_ppm, reduce):
        # A lazily-read on-disk store (reopened slide): stream only the chunks the ion
        # window touches. Identical math to the in-RAM branch below.
        if isinstance(self._cube, CubeStore):
            return self._cube.ion(mz, tol_ppm, reduce, self.n_pixels)
        _axis, cube, edges = self._cube
        a, b = _cube_bin_range(edges, cube.shape[1], mz, tol_ppm)
        if b <= a:
            return np.zeros(self.n_pixels)
        sub = cube[:, a:b]
        if reduce == "max":
            return np.asarray(sub.max(axis=1).todense()).ravel()
        s = np.asarray(sub.sum(axis=1)).ravel()
        return s / (b - a) if reduce == "mean" else s

    # ----- ion images ------------------------------------------------------ #
    def ion_vector(self, mz: float, tol_ppm: float = DEFAULT_TOL_PPM, reduce: str = "sum",
                   norm: str = "none") -> np.ndarray:
        """Per-pixel intensity at ``mz`` (+/- tol). Served from the cached feature
        matrix when the m/z is a picked peak; else the sparse cube (if built); else
        one streaming pass (LRU-cached)."""
        j = self._feature_index(mz)
        if j is not None and self._feat.reduce == reduce:
            vals = self._feat.matrix[:, j].astype(float)
        elif self._dense() is not None and self.store.shared_axis() is not None:
            # Resident in RAM (to_ram / demo / imaging-table) with no active transforms:
            # slice the arbitrary-m/z window straight out of the dense matrix in one
            # vectorized reduction. This is exact (full-resolution, not the binned cube)
            # and — crucially — replaces the per-pixel _stream_ion Python loop that would
            # otherwise run on the GUI thread and freeze the app ("not responding") on a
            # large slide. No cube is needed (and none is built for in-RAM stores).
            vals = self._dense_ion(mz, tol_ppm, reduce)
        elif self._cube is not None:
            vals = self._cube_ion(mz, tol_ppm, reduce)
        else:
            vals = self._cached_stream_ion(mz, tol_ppm, reduce)
        return vals / self.norm_factors(norm)

    def ion_needs_disk_pass(self, mz: float, tol_ppm: float = DEFAULT_TOL_PPM,
                            reduce: str = "sum") -> bool:
        """True when :meth:`ion_vector` for this m/z would stream every spectrum off disk:
        no extracted feature column, no in-RAM matrix, no cube, no cached streamed vector.
        The GUI checks this before rendering on the event thread while the cube is building."""
        j = self._feature_index(mz)
        if j is not None and self._feat.reduce == reduce:
            return False
        if self._dense() is not None and self.store.shared_axis() is not None:
            return False
        if self._cube is not None or getattr(self.store, "in_memory", False):
            return False
        return (round(float(mz), 5), float(tol_ppm), reduce) not in self._ion_cache

    def skyline_needs_disk_pass(self) -> bool:
        """True when :meth:`max_spectrum` would stream every spectrum off disk (no cached
        skyline, no in-RAM store, no cube to serve :meth:`cube_max_spectrum` instead)."""
        if self._max is not None or self._cube is not None:
            return False
        return not (getattr(self.store, "in_memory", False)
                    or getattr(self.store, "matrix", None) is not None)

    def _dense_ion(self, mz, tol_ppm, reduce):
        """Arbitrary-m/z ion vector as a vectorized column-range reduction of the in-RAM
        dense matrix — no per-pixel loop, no cube, no disk. Mathematically identical to
        :meth:`_stream_ion` for the same window/reduce, just vectorized."""
        M = self._dense()
        axis = self.store.shared_axis()
        win = float(self._half_windows(mz, tol_ppm))
        a = int(np.searchsorted(axis, mz - win, side="left"))
        b = int(np.searchsorted(axis, mz + win, side="right"))
        if b <= a:
            return np.zeros(self.n_pixels)
        sub = M[:, a:b]
        if reduce == "max":
            return np.asarray(sub.max(axis=1), dtype=float)
        s = np.asarray(sub.sum(axis=1, dtype=np.float64))
        return s / (b - a) if reduce == "mean" else s

    def _cached_stream_ion(self, mz, tol_ppm, reduce):
        """LRU cache (cap 256) for streamed arbitrary-m/z ion vectors, so revisiting
        an m/z is instant even when it's not a picked-peak feature."""
        key = (round(float(mz), 5), float(tol_ppm), reduce)
        cached = self._ion_cache.get(key)
        if cached is not None:
            return cached
        vals = self._stream_ion(mz, tol_ppm, reduce)
        if len(self._ion_cache) >= 256:
            self._ion_cache.pop(next(iter(self._ion_cache)))
        self._ion_cache[key] = vals
        return vals

    def _stream_ion(self, mz, tol_ppm, reduce):
        win = float(self._half_windows(mz, tol_ppm))
        lo, hi = mz - win, mz + win
        vals = np.zeros(self.n_pixels)
        # Read through the parallel _read_many pool (disk-read+decode overlap across cores)
        # instead of a serial per-pixel _read — this is the loop that froze the GUI on a
        # no-cube slide and that estimate_fdr's off-peak decoys hammer. Numerically identical
        # (same per-pixel window reduction, results yielded in pixel order).
        with self._pass(f"ion image m/z {mz:.4f} (streamed, no cube)"):
            for i, m, inten in self._read_many(range(self.n_pixels)):
                a = np.searchsorted(m, lo, side="left")
                b = np.searchsorted(m, hi, side="right")
                if b > a:
                    seg = inten[a:b]
                    vals[i] = seg.sum() if reduce == "sum" else (
                        seg.max() if reduce == "max" else seg.mean())
        return vals

    def ion_image(self, mz: float, tol_ppm: float = DEFAULT_TOL_PPM, reduce: str = "sum",
                  norm: str = "none") -> np.ndarray:
        # Non-acquired cells are NaN (no data), not 0 — otherwise the empty area of a
        # sparse acquisition (tissue a small fraction of the grid extent) renders as the
        # colormap floor, painting a solid colour 'box' behind the data instead of being
        # transparent. Acquired pixels that are genuinely 0 still read as 0.
        return self.to_image(self.ion_vector(mz, tol_ppm, reduce, norm), fill=np.nan)

    def composite_vector(self, mz_list, tol_ppm: float = DEFAULT_TOL_PPM, reduce: str = "sum",
                         norm: str = "none", weight: str = "raw") -> np.ndarray:
        """Sum the per-pixel ion vectors of several m/z (e.g. all ions of a lipid
        class) into one distribution.

        ``weight`` controls how member ions combine:

        * ``"raw"`` — sum raw intensities (a true total-abundance map). The most
          abundant member dominates, so faint members can be invisible.
        * ``"balanced"`` — scale each member to its own 99th-percentile before
          summing, so every ion contributes comparably. This maps *where the
          class is present* rather than its total abundance."""
        acc = np.zeros(self.n_pixels)
        for mz in mz_list:
            v = self.ion_vector(mz, tol_ppm=tol_ppm, reduce=reduce, norm=norm)
            if weight == "balanced":
                pos = v[v > 0]
                scale = float(np.percentile(pos, 99)) if pos.size else 0.0
                if scale > 0:
                    v = v / scale
            acc += v
        return acc

    def composite_image(self, mz_list, tol_ppm: float = DEFAULT_TOL_PPM, reduce: str = "sum",
                        norm: str = "none", weight: str = "raw") -> np.ndarray:
        """Composite ion image — e.g. a 'total sulfatide' or 'total ganglioside' map."""
        return self.to_image(self.composite_vector(mz_list, tol_ppm, reduce, norm, weight),
                             fill=np.nan)

    def ratio_image(self, num_mz: float, den_mz: float, tol_ppm: float = DEFAULT_TOL_PPM,
                    norm: str = "none", eps: float = 1.0) -> np.ndarray:
        """Ratio of two ion images, ``num/den`` (e.g. sulfatide/PC for myelin contrast).
        ``eps`` stabilizes pixels where the denominator is ~0."""
        num = self.ion_vector(float(num_mz), tol_ppm=tol_ppm, norm=norm)
        den = self.ion_vector(float(den_mz), tol_ppm=tol_ppm, norm=norm)
        return self.to_image(num / (den + eps), fill=np.nan)

    def tic(self) -> np.ndarray:
        """Per-pixel total ion current (computed during :meth:`prime`)."""
        self.prime()
        return self._pix["tic"]

    def tic_image(self) -> np.ndarray:
        self.prime()
        return self.to_image(self._pix["tic"])

    # ----- peak picking ---------------------------------------------------- #
    def is_centroided(self) -> bool:
        """Whether the data is centroided (vs profile). Delegates to the intake inspector
        (:func:`smile_msi.intake.detect_representation`), which reconciles the imzML
        spec_mode flag with a data heuristic and lets the data win on disagreement.
        Cached; defaults to profile (the safer general picker) when undetermined."""
        cached = getattr(self, "_is_centroided", None)
        if cached is not None:
            return cached
        try:
            from . import intake
            rep, _, _ = intake.detect_representation(self)
            val = (rep == "centroid")
        except Exception:  # noqa: BLE001 - never let detection break peak picking
            val = (self.spec_mode or "").strip().lower() == "centroid"
        self._is_centroided = val
        return val

    def pick_peaks(self, snr: float = 3.0, min_rel_intensity: float = 0.0,
                   max_peaks: int = 0, mask=None, projection: str = "mean",
                   prominence: float = 1.0, local_noise: bool = True,
                   centroided: bool | None = None):
        """Detect peaks in the mean (``projection='mean'``) or skyline/maximum
        (``projection='max'``) spectrum -> :class:`PeakList` of ``{mz, intensity,
        rel_intensity, snr}`` sorted by descending intensity.

        ``max_peaks`` keeps only the N most intense; set it to ``0`` for no limit. The
        result always reports how many peaks were detected before truncation as
        ``.n_detected``, so a capped list can say so instead of looking like a
        measurement — two regions that both stop at the cap have not been shown to
        contain the same number of ions.

        Two pipelines, chosen by data type (``centroided`` overrides auto-detection):

        * **Profile** (continuous trace) — local-maxima + signal-to-noise, the
          MALDIquant / Cardinal ``peakPick`` standard, reimplemented (not copied) from
          the papers on top of SciPy's ``find_peaks``. Noise (hence the S/N threshold) is
          estimated **per m/z window** by default (``local_noise=True``).

          Note this path applies **no baseline subtraction**, so the height test and the
          reported ``snr`` compare the **absolute** intensity to the noise *scale*
          (``intensity / noise``), not the baseline-relative ``(intensity − baseline) /
          noise`` of MALDIquant's / Cardinal's ``mad`` convention. On data with a strong
          continuum baseline the reported ``snr`` is therefore inflated by that baseline;
          ``prominence`` (in S/N units, requiring a peak to rise above its surrounding
          saddle; set ``0`` to disable) is the only genuinely baseline-relative gate. To
          match the cited S/N exactly, run a baseline step first (``preprocess`` baseline
          operators) so the trace is already baseline-corrected.
        * **Centroided** (already peak-picked) — there is no continuous baseline to run a
          profile finder against, so we **skip peak detection** and threshold the recorded
          centroids directly (Cardinal errors if you run ``peakPick`` on centroided input;
          the standard path goes straight to thresholding → alignment/binning). See
          :meth:`_pick_centroids`.

        Refs: peak finder — Virtanen et al. (2020, SciPy, BSD-3), doi:10.1038/s41592-019-0686-2;
        MAD × 1.4826 normal-consistency constant — Hampel (1974), doi:10.1080/01621459.1974.10482962;
        local-maxima+SNR convention — MALDIquant (Gibb & Strimmer 2012) / Cardinal
        (Bemis et al. 2015), reimplemented from publications, no GPL/Artistic source used.
        """
        from scipy.signal import find_peaks

        axis, spec = (self.max_spectrum(mask=mask) if projection == "max"
                      else self.mean_spectrum(mask=mask))
        if not len(spec) or spec.max() <= 0:
            return PeakList()
        if centroided is None:
            centroided = self.is_centroided()
        if centroided:
            return self._pick_centroids(axis, spec, snr, min_rel_intensity, max_peaks)
        noise = _local_noise(spec) if local_noise else np.full(len(spec), _mad(spec))
        height = np.maximum(snr * noise, min_rel_intensity * spec.max())
        # distance=3: a shallow one-bin dip at a strong peak's apex — detector
        # quantization/saturation ripple — otherwise reads as two adjacent local maxima
        # that both clear the height/prominence gate (the gate is a per-window noise
        # estimate, not a saddle-depth test), producing twin near-identical peaks that
        # then annotate to the same lipid and show up as duplicate feature-list rows.
        # Genuinely distinct ions are never this close on a profile-sampled axis.
        kw = {"height": np.where(height > 0, height, 1e-12), "distance": 3}
        if prominence and prominence > 0:
            prom = prominence * noise
            kw["prominence"] = np.where(prom > 0, prom, 1e-12)
        idx, _ = find_peaks(spec, **kw)
        base = spec.max()
        peaks = [{
            "mz": float(_centroid(axis, spec, i)),
            "intensity": float(spec[i]),
            "rel_intensity": float(spec[i] / base),
            "snr": float(spec[i] / noise[i]) if noise[i] > 0 else float("inf"),
        } for i in idx]
        peaks.sort(key=lambda d: d["intensity"], reverse=True)
        return PeakList(peaks[:max_peaks] if max_peaks and max_peaks > 0 else peaks, len(peaks))

    def _pick_centroids(self, axis, spec, snr, min_rel_intensity, max_peaks):
        """Peak 'picking' for already-centroided data: the recorded points **are** the
        peaks, so we don't run a profile peak-finder — we keep each centroid above an
        intensity / S-N floor. This is the centroided branch of the standard pipeline
        (Cardinal: ``peakPick`` is profile→centroid and refuses centroided input; you go
        straight to thresholding then ``peakAlign``/``peakFilter``, which here is the
        downstream tolerance-binning + frequency filter in
        :func:`spatial.find_spatial_features`).

        Unlike the profile path this keeps the **exact recorded m/z** of each centroid (no
        weighted ``_centroid`` re-estimate, which assumes a multi-sample hump). The noise
        floor is a single robust MAD over the centroid heights (MALDIquant-style, from
        Gibb & Strimmer 2012; reimplemented, no source copied)."""
        nz = np.flatnonzero(spec > 0)
        if nz.size == 0:
            return PeakList()
        base = float(spec[nz].max())
        noise = _mad(spec)                       # robust height floor over the centroids
        thresh = max(snr * noise, min_rel_intensity * base)
        keep = nz[spec[nz] >= thresh] if thresh > 0 else nz
        peaks = [{
            "mz": float(axis[i]),
            "intensity": float(spec[i]),
            "rel_intensity": float(spec[i] / base),
            "snr": float(spec[i] / noise) if noise > 0 else float("inf"),
        } for i in keep]
        peaks.sort(key=lambda d: d["intensity"], reverse=True)
        return PeakList(peaks[:max_peaks] if max_peaks and max_peaks > 0 else peaks, len(peaks))


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
class PeakList(list):
    """A peak list that remembers how many peaks were detected before ``max_peaks``
    truncation. A plain list would make a capped list indistinguishable from a complete
    one: two regions that both stop at the cap look like they hold the same number of
    ions when one may hold far more. Behaves as an ordinary list everywhere else."""

    def __init__(self, items=(), n_detected: int | None = None):
        super().__init__(items)
        self.n_detected = len(self) if n_detected is None else int(n_detected)

    @property
    def truncated(self) -> bool:
        return self.n_detected > len(self)


def _safe_meta(parser, kind: str) -> str:
    try:
        if kind == "polarity":
            val = getattr(parser, "polarity", "") or ""
        else:
            val = getattr(parser, "spectrum_mode", "") or getattr(parser, "spec_type", "") or ""
        return str(val).lower()
    except Exception:  # noqa: BLE001
        return ""


def _positive_median(inten) -> float:
    """Median over the *positive* intensities (the canonical MSI median-norm factor); 0.0 if
    there are none. Shared by prime() and features_for_rows so the streamed-subset path and
    the whole-slide path compute the same median factor."""
    pos = inten[inten > 0]
    return float(np.median(pos)) if len(pos) else 0.0


def _pixel_stats(inten):
    """Per-pixel (TIC, RMS, positive-median) for one spectrum's intensities — the normalization
    stats prime() accumulates, factored out of its two streaming branches."""
    tic = float(inten.sum())
    rms = float(np.sqrt(np.mean(inten ** 2))) if len(inten) else 0.0
    return tic, rms, _positive_median(inten)


@_njit(nogil=True)
def _reduce_windows_nb(inten, a, b, mode, out_row):
    """Compiled per-pixel window reduction: mode 0=sum, 1=max, 2=mean (float64 sums)."""
    p = a.shape[0]
    for j in range(p):
        aj = a[j]
        bj = b[j]
        if bj > aj:
            if mode == 1:
                mx = inten[aj]
                for k in range(aj + 1, bj):
                    v = inten[k]
                    if v > mx:
                        mx = v
                out_row[j] = mx
            else:
                s = 0.0
                for k in range(aj, bj):
                    s += inten[k]
                out_row[j] = s / (bj - aj) if mode == 2 else s


@_njit(nogil=True)
def _search_and_reduce_nb(mz, inten, lo_arr, hi_arr, mode, out_row):
    """Compiled binary-search + window reduction for processed-mode spectra.
    Inclusive [lo, hi] edges matching searchsorted(left)/searchsorted(right), float64 sums."""
    n = mz.shape[0]
    p = lo_arr.shape[0]
    if n == 0:
        return
    for j in range(p):
        lv = lo_arr[j]
        hv = hi_arr[j]
        # searchsorted(mz, lv, side='left')
        l0 = 0
        r0 = n
        while l0 < r0:
            mid = (l0 + r0) >> 1
            if mz[mid] < lv:
                l0 = mid + 1
            else:
                r0 = mid
        # searchsorted(mz, hv, side='right')
        l1 = l0
        r1 = n
        while l1 < r1:
            mid = (l1 + r1) >> 1
            if mz[mid] <= hv:
                l1 = mid + 1
            else:
                r1 = mid
        if l1 > l0:
            if mode == 1:
                mx = inten[l0]
                for k in range(l0 + 1, l1):
                    v = inten[k]
                    if v > mx:
                        mx = v
                out_row[j] = mx
            else:
                s = 0.0
                for k in range(l0, l1):
                    s += inten[k]
                out_row[j] = s / (l1 - l0) if mode == 2 else s


@_njit(nogil=True)
def _bin_pixel_processed_nb(mz, inten, edges, nbins, min_intensity):
    """Compiled Pass-1 spectrum binning for processed mode: maps each point with
    ``inten > min_intensity`` to ``searchsorted(edges, mz, 'right') - 1`` and coalesces
    contiguous duplicate bins in float64 before casting to float32. Returns
    ``(cols_int32, vals_float32, sorted_ok)``; ``sorted_ok=False`` signals an unsorted
    spectrum so the caller falls back to CSR."""
    n = mz.shape[0]
    ne = edges.shape[0]
    cols = np.empty(n, dtype=np.int32)
    vals = np.empty(n, dtype=np.float32)
    out_n = 0
    prev_bi = -1
    acc = 0.0
    for i in range(n):
        v = inten[i]
        if v <= min_intensity:
            continue
        x = mz[i]
        # searchsorted(edges, x, side='right') - 1
        lo = 0
        hi = ne
        while lo < hi:
            mid = (lo + hi) >> 1
            if edges[mid] <= x:
                lo = mid + 1
            else:
                hi = mid
        bi = lo - 1
        if bi < 0 or bi >= nbins:
            continue
        if bi < prev_bi:
            return cols[:0], vals[:0], False
        if bi == prev_bi:
            acc += v
        else:
            if prev_bi >= 0:
                vf = np.float32(acc)
                if vf != 0.0:
                    cols[out_n] = prev_bi
                    vals[out_n] = vf
                    out_n += 1
            prev_bi = bi
            acc = v
    if prev_bi >= 0:
        vf = np.float32(acc)
        if vf != 0.0:
            cols[out_n] = prev_bi
            vals[out_n] = vf
            out_n += 1
    return cols[:out_n], vals[:out_n], True


@_njit(nogil=True)
def _bin_pixel_shared_nb(inten, bi0, valid0, min_intensity):
    """Compiled Pass-1 spectrum binning for continuous (shared-axis) mode."""
    n = inten.shape[0]
    cols = np.empty(n, dtype=np.int32)
    vals = np.empty(n, dtype=np.float32)
    out_n = 0
    prev_bi = -1
    acc = 0.0
    for i in range(n):
        if not valid0[i]:
            continue
        v = inten[i]
        if v <= min_intensity:
            continue
        bi = bi0[i]
        if bi < prev_bi:
            return cols[:0], vals[:0], False
        if bi == prev_bi:
            acc += v
        else:
            if prev_bi >= 0:
                vf = np.float32(acc)
                if vf != 0.0:
                    cols[out_n] = prev_bi
                    vals[out_n] = vf
                    out_n += 1
            prev_bi = bi
            acc = v
    if prev_bi >= 0:
        vf = np.float32(acc)
        if vf != 0.0:
            cols[out_n] = prev_bi
            vals[out_n] = vf
            out_n += 1
    return cols[:out_n], vals[:out_n], True


def _reduce_windows(inten, a, b, reduce, out_row) -> None:
    """Reduce ``inten`` over each ``[a[j], b[j])`` peak window into ``out_row`` (sum/max/mean);
    empty windows are left untouched (0). The shared per-pixel inner loop of build_features
    and features_for_rows."""
    if _HAS_NUMBA:
        mode = 0 if reduce == "sum" else (1 if reduce == "max" else 2)
        _reduce_windows_nb(
            np.ascontiguousarray(inten, dtype=np.float64),
            np.ascontiguousarray(a, dtype=np.int64),
            np.ascontiguousarray(b, dtype=np.int64),
            mode, out_row)
        return
    for j in range(len(a)):
        if b[j] > a[j]:
            seg = inten[a[j]:b[j]]
            out_row[j] = (seg.sum() if reduce == "sum"
                          else seg.max() if reduce == "max" else seg.mean())


def _finalize_norm(raw, max_amp, scale_from=None):
    """Turn raw per-pixel normalization factors (TIC/RMS/median) into per-pixel divisors:
    scale by the mean of the *positive* factors, floor non-positive pixels at that scale so
    they can't blow up, then cap the low-signal amplification at ``max_amp`` (<=0 disables).

    The cap matters because dividing by a near-zero per-pixel factor turns a faint
    background/edge pixel into a fake hotspot that hijacks the colour scale (the artifact
    SCiLS sidesteps by excluding such pixels). Shared by :meth:`MSIDataset.norm_factors`
    (whole-slide, cached ``_pix``) and the streamed-subset path of
    :meth:`MSIDataset.features_for_rows`.

    ``scale_from`` chooses the population the mean scale is computed over, independent of the
    pixels being normalized. The divisor is ``TIC_pixel / mean(TIC over scale_from)``, so that
    mean enters every normalized intensity as one multiplicative constant per slide. Left as
    the whole slide (the default) it depends on how much empty matrix the section happens to
    sit in; pointed at the on-tissue pixels instead, it doesn't. Cross-sample comparisons
    care, because that constant differs between slides.
    """
    raw = np.asarray(raw, dtype=float)
    src = raw if scale_from is None else np.asarray(scale_from, dtype=float)
    pos = src[src > 0]
    scale = float(pos.mean()) if pos.size else 1.0
    out = np.where(raw > 0, raw, scale) / scale
    if max_amp > 0:
        np.maximum(out, 1.0 / max_amp, out=out)
    return out


def _mask_key(mask: np.ndarray) -> str:
    """Stable, compact cache key for a boolean mask: a blake2b digest over the
    bit-packed mask plus a shape/popcount guard. ~16 bytes regardless of slide
    size, versus the previous ``mask.tobytes()`` key that allocated ~1 byte/pixel
    on every call (including cache hits) and retained ~1 MB per LRU entry. The
    digest is over the *full* packed mask (not a truncated Python ``hash``), so
    collisions are cryptographically negligible for the bounded 8-entry cache."""
    packed = np.packbits(mask.ravel())
    h = hashlib.blake2b(packed.tobytes(), digest_size=16)
    h.update(np.asarray(mask.shape, dtype=np.int64).tobytes())
    h.update(np.int64(int(mask.sum())).tobytes())
    return h.hexdigest()


def _bin_edges(axis: np.ndarray) -> np.ndarray:
    mids = (axis[:-1] + axis[1:]) / 2
    first = axis[0] - (mids[0] - axis[0]) if len(mids) else axis[0]
    last = axis[-1] + (axis[-1] - mids[-1]) if len(mids) else axis[-1]
    return np.concatenate(([first], mids, [last]))


def _mad(x: np.ndarray) -> float:
    """Robust scale estimate: MAD × 1.4826 (= 1/Φ⁻¹(3/4), the normal-consistency
    constant), over positive values. The 1.4826 standardization of the MAD as a
    consistent σ estimator is Hampel (1974), J. Am. Stat. Assoc. 69(346):383–393,
    doi:10.1080/01621459.1974.10482962 (cf. Rousseeuw & Croux 1993 for Sn/Qn
    alternatives)."""
    pos = x[x > 0]
    if not len(pos):
        return 0.0
    med = np.median(pos)
    return float(np.median(np.abs(pos - med)) * 1.4826)


def _local_noise(spec: np.ndarray, n_windows: int = 32) -> np.ndarray:
    """Per-sample noise estimate: robust MAD computed in ``n_windows`` m/z bins and
    interpolated back to full length, so the S/N threshold tracks the local baseline
    (empty windows inherit the median window noise)."""
    n = len(spec)
    if n == 0:
        return np.zeros(0)
    edges = np.linspace(0, n, min(n_windows, n) + 1).astype(int)
    centers, vals = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            centers.append((a + b) / 2.0)
            vals.append(_mad(spec[a:b]))
    vals = np.asarray(vals, float)
    pos = vals[vals > 0]
    fill = float(np.median(pos)) if len(pos) else float(_mad(spec))
    vals = np.where(vals > 0, vals, fill)
    if len(centers) < 2:
        return np.full(n, vals[0] if len(vals) else fill)
    return np.interp(np.arange(n), np.asarray(centers, float), vals)


def _centroid(axis: np.ndarray, spec: np.ndarray, i: int) -> float:
    lo, hi = max(0, i - 1), min(len(axis), i + 2)
    w = spec[lo:hi]
    if w.sum() <= 0:
        return float(axis[i])
    return float(np.average(axis[lo:hi], weights=w))
