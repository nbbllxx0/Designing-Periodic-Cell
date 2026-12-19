"""Isolated independent finite-element Bloch and periodic homogenization backend using scikit-fem and MKL PARDISO.

Strictly independent of `amm/`: zero imports from `amm`. Designed for Task T01 (initial independent-reference
environment gate) and reuse by downstream exact-geometry verification tasks.

Physics convention (matching manuscript Eq. (1)-(6)):
  Unit cell Y = [0, 1]^3 (a = 1), isotropic linear elasticity with E_s = 1, rho_s = 1, Poisson ratio nu_s.
  mu = 1 / (2 (1 + nu_s)), lambda = nu_s / ((1 + nu_s) (1 - 2 nu_s)).
  Shear wave speed c_t = sqrt(mu / rho_s) = sqrt(1 / (2 (1 + nu_s))).
  Dimensionless frequency f* = f a / c_t = omega / (2 pi c_t), shift sigma = omega^2 = (2 pi c_t f*)^2.
  Floquet-Bloch condition: u(x + w) = exp(i k . w) u(x) for wrap vector w in {0, 1}^3.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import itertools
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

sys.dont_write_bytecode = True

# Set MKL defaults before importing pypardiso / numpy MKL routines
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")

import numpy as np
import psutil
import pypardiso
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.spatial import cKDTree

import skfem
from skfem import (
    Basis,
    BilinearForm,
    ElementHex1,
    ElementHex2,
    ElementTetP1,
    ElementTetP2,
    ElementVector,
    MeshHex,
    MeshTet,
    asm,
)
from skfem.helpers import ddot, dot, eye, sym_grad, trace


# ---------------------------------------------------------------------------
# Physics helpers & analytic homogeneous elastic Bloch spectrum
# ---------------------------------------------------------------------------
def is_gamma_wavevector(k: np.ndarray, tol: float = 1e-12) -> bool:
    """Return True iff k == 0 (mod 2*pi*Z^3), where exact zero-frequency rigid translations exist."""
    k_frac = np.asarray(k, dtype=np.float64) / (2.0 * np.pi)
    return bool(np.linalg.norm(k_frac - np.round(k_frac)) <= tol)


def shear_wave_speed(nu: float = 0.3, E: float = 1.0, rho: float = 1.0) -> float:
    return float(np.sqrt(E / (2.0 * (1.0 + nu) * rho)))


def longitudinal_to_shear_ratio(nu: float = 0.3) -> float:
    return float(np.sqrt(2.0 * (1.0 - nu) / (1.0 - 2.0 * nu)))


def f_star_to_sigma(f_star: float, nu: float = 0.3) -> float:
    return float((2.0 * np.pi * shear_wave_speed(nu) * f_star) ** 2)


def lam_to_f_star(lam: np.ndarray | float, nu: float = 0.3) -> np.ndarray:
    lam_arr = np.asarray(lam, dtype=np.float64)
    return np.sqrt(np.clip(lam_arr, 0.0, None)) / (2.0 * np.pi * shear_wave_speed(nu))


def isotropic_elasticity_voigt(nu: float = 0.3, E: float = 1.0) -> np.ndarray:
    """Isotropic stiffness matrix D (6x6) in engineering Voigt notation (xx, yy, zz, yz, xz, xy)."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    D = np.zeros((6, 6), dtype=np.float64)
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2.0 * mu
    D[3:, 3:] = mu * np.eye(3)
    return D


def analytic_homogeneous_spectrum(
    k_over_pi: tuple[float, float, float] | np.ndarray,
    nev: int,
    nu: float = 0.3,
    n_shell: int = 4,
) -> list[dict[str, Any]]:
    """Exact folded longitudinal (L) and shear (T) Bloch branches of a homogeneous unit cube [0,1]^3.

    Returns the lowest `nev` modes sorted ascending by f*, each with:
      index (1-based), f_star, polarization ('T' or 'L'), reciprocal_m (mx, my, mz).
    """
    k_frac = 0.5 * np.asarray(k_over_pi, dtype=np.float64)  # k / (2 pi)
    ratio = longitudinal_to_shear_ratio(nu)
    modes: list[tuple[float, str, tuple[int, int, int]]] = []
    for m in itertools.product(range(-n_shell, n_shell + 1), repeat=3):
        q = float(np.linalg.norm(k_frac + np.asarray(m, dtype=np.float64)))
        modes.append((q, "T", m))
        modes.append((q, "T", m))
        modes.append((ratio * q, "L", m))
    modes.sort(key=lambda item: (item[0], 0 if item[1] == "T" else 1, item[2]))
    return [
        {
            "index": i + 1,
            "f_star": float(f_val),
            "polarization": pol,
            "reciprocal_m": list(m_vec),
        }
        for i, (f_val, pol, m_vec) in enumerate(modes[:nev])
    ]


# ---------------------------------------------------------------------------
# Resource profiling (host RAM & GPU VRAM measured separately and continuously)
# ---------------------------------------------------------------------------
class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlProcessInfoV3(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _PdhFmtCounterValue(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [
            ("longValue", ctypes.c_long),
            ("doubleValue", ctypes.c_double),
            ("largeValue", ctypes.c_longlong),
        ]

    _fields_ = [("CStatus", wt.DWORD), ("u", _U)]


class _PdhFmtCounterValueItemW(ctypes.Structure):
    _fields_ = [("szName", wt.LPWSTR), ("FmtValue", _PdhFmtCounterValue)]


_PDH_FMT_LARGE = 0x00000400


class _PdhProcessVramReader:
    """Queries Windows PDH '\\GPU Process Memory(pid_<PID>_*)\\Dedicated Usage' in bytes (~0.01-0.25 ms/call)."""

    def __init__(self, pid: int):
        self.pid = int(pid)
        self.available = False
        self._pdh = None
        if os.name == "nt":
            try:
                self._pdh = ctypes.WinDLL("pdh.dll")
                # Smoke check that PDH opens cleanly
                qh = wt.HANDLE()
                if self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(qh)) == 0:
                    self._pdh.PdhCloseQuery(qh)
                    self.available = True
            except Exception:
                self.available = False

    def query_mib(self) -> float | None:
        if not self.available or self._pdh is None:
            return None
        qh = wt.HANDLE()
        if self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(qh)) != 0:
            return None
        try:
            ch = wt.HANDLE()
            path = f"\\GPU Process Memory(pid_{self.pid}_*)\\Dedicated Usage"
            if self._pdh.PdhAddEnglishCounterW(qh, path, 0, ctypes.byref(ch)) != 0:
                return 0.0
            if self._pdh.PdhCollectQueryData(qh) != 0:
                return 0.0
            buf_size = wt.DWORD(0)
            item_count = wt.DWORD(0)
            self._pdh.PdhGetFormattedCounterArrayW(
                ch, _PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None
            )
            if buf_size.value == 0:
                return 0.0
            buf = (ctypes.c_byte * buf_size.value)()
            rc = self._pdh.PdhGetFormattedCounterArrayW(
                ch, _PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), ctypes.byref(buf)
            )
            if rc != 0:
                return 0.0
            items = ctypes.cast(buf, ctypes.POINTER(_PdhFmtCounterValueItemW))
            total_bytes = 0
            for i in range(item_count.value):
                if items[i].FmtValue.CStatus == 0:
                    total_bytes += int(items[i].FmtValue.u.largeValue)
            return float(total_bytes / (1024 ** 2))
        except Exception:
            return None
        finally:
            self._pdh.PdhCloseQuery(qh)


class _NvmlSampler:
    """Fast (~1 us/call) NVML device memory and per-PID GPU context sampler."""

    def __init__(self, device_index: int = 0):
        self.available = False
        self.device_name: str | None = None
        self._nvml = None
        self._handle = ctypes.c_void_p()
        self._fn_compute = None
        self._fn_graphics = None
        try:
            nvml = ctypes.WinDLL("nvml.dll") if os.name == "nt" else ctypes.CDLL("libnvidia-ml.so.1")
            if nvml.nvmlInit_v2() != 0:
                return
            h = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(device_index), ctypes.byref(h)) != 0:
                nvml.nvmlShutdown()
                return
            name_buf = ctypes.create_string_buffer(128)
            if nvml.nvmlDeviceGetName(h, name_buf, ctypes.c_uint(128)) == 0:
                self.device_name = name_buf.value.decode("utf-8", errors="replace")
            self._nvml = nvml
            self._handle = h
            self._fn_compute = getattr(nvml, "nvmlDeviceGetComputeRunningProcesses_v3", None)
            self._fn_graphics = getattr(nvml, "nvmlDeviceGetGraphicsRunningProcesses_v3", None)
            self.available = True
        except Exception:
            self.available = False

    def _list_pids(self, fn) -> tuple[bool, set[int]]:
        if fn is None:
            return False, set()
        cnt = ctypes.c_uint(128)
        arr = (_NvmlProcessInfoV3 * 128)()
        rc = fn(self._handle, ctypes.byref(cnt), arr)
        if rc == 7:  # NVML_ERROR_INSUFFICIENT_SIZE
            cap = max(int(cnt.value) + 32, 256)
            cnt = ctypes.c_uint(cap)
            arr = (_NvmlProcessInfoV3 * cap)()
            rc = fn(self._handle, ctypes.byref(cnt), arr)
        if rc != 0:
            return False, set()
        return True, {int(arr[i].pid) for i in range(cnt.value)}

    def sample(self, pid: int) -> dict[str, Any]:
        if not self.available or self._nvml is None:
            return {"available": False}
        mem = _NvmlMemory()
        if self._nvml.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) != 0:
            return {"available": False}
        c_ok, c_pids = self._list_pids(self._fn_compute)
        g_ok, g_pids = self._list_pids(self._fn_graphics)
        all_pids = c_pids | g_pids
        # On Windows WDDM, desktop GUI apps appear in both Compute and Graphics (C+G),
        # whereas CUDA compute jobs appear strictly in Compute (C - G).
        compute_only_pids = c_pids - g_pids if (c_ok and g_ok) else c_pids
        wddm_cg_pids = (c_pids & g_pids) if (c_ok and g_ok) else set()
        return {
            "available": True,
            "device_name": self.device_name,
            "total_mib": float(mem.total / (1024 ** 2)),
            "used_mib": float(mem.used / (1024 ** 2)),
            "free_mib": float(mem.free / (1024 ** 2)),
            "pid_has_gpu_context": bool(pid in all_pids),
            "pid_in_compute": bool(pid in c_pids),
            "pid_in_graphics": bool(pid in g_pids),
            "compute_query_ok": bool(c_ok),
            "graphics_query_ok": bool(g_ok),
            "other_compute_only_pids": sorted(compute_only_pids - {pid}),
            "other_gpu_pids": sorted(all_pids - {pid}),
            "n_wddm_cg_desktop_pids": int(len(wddm_cg_pids - {pid})),
        }

    def close(self):
        if self.available and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        self.available = False
        self._nvml = None


def query_gpu_vram_mib() -> dict[str, Any]:
    """Query NVIDIA GPU memory via NVML (falling back to nvidia-smi) without creating a CUDA context."""
    sampler = _NvmlSampler(device_index=0)
    if sampler.available:
        try:
            s = sampler.sample(os.getpid())
            if s.get("available"):
                return {
                    "available": True,
                    "device_name": s["device_name"],
                    "total_mib": round(s["total_mib"], 2),
                    "used_mib": round(s["used_mib"], 2),
                    "free_mib": round(s["free_mib"], 2),
                    "source": "nvml",
                }
        finally:
            sampler.close()
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return {"available": False, "error": r.stderr.strip()}
        line = r.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "available": True,
            "device_name": parts[0],
            "total_mib": float(parts[1]),
            "used_mib": float(parts[2]),
            "free_mib": float(parts[3]),
            "source": "nvidia-smi",
        }
    except Exception as exc:
        return {"available": False, "error": repr(exc)}


def query_host_ram_mib() -> dict[str, float]:
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    mi = proc.memory_info()
    out = {
        "system_total_mib": float(vm.total / (1024 ** 2)),
        "system_available_mib": float(vm.available / (1024 ** 2)),
        "system_used_mib": float(vm.used / (1024 ** 2)),
        "process_rss_mib": float(mi.rss / (1024 ** 2)),
        "process_vms_mib": float(mi.vms / (1024 ** 2)),
    }
    if hasattr(mi, "peak_wset"):
        out["process_peak_wset_mib"] = float(mi.peak_wset / (1024 ** 2))
    if hasattr(mi, "private"):
        out["process_private_mib"] = float(mi.private / (1024 ** 2))
    return out


class ResourceMonitor:
    """Continuous background sampler tracking peak process host RAM, min system available RAM,
    continuous NVML device-wide GPU VRAM (peak used & min free), NVML per-PID GPU context detection,
    and Windows PDH per-process dedicated GPU VRAM separately."""

    def __init__(self, interval_s: float = 0.02, poll_gpu: bool = True):
        self.interval_s = interval_s
        self.poll_gpu = poll_gpu
        self.pid = os.getpid()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._nvml: _NvmlSampler | None = None
        self._pdh: _PdhProcessVramReader | None = None

        self.start_host: dict[str, float] = {}
        self.end_host: dict[str, float] = {}
        self.peak_rss_mib = 0.0
        self.peak_wset_mib = 0.0
        self.min_sys_avail_mib = float("inf")
        self.peak_sys_used_mib = 0.0
        self.n_samples = 0

        self.gpu_available = False
        self.device_name: str | None = None
        self.device_total_mib: float | None = None
        self.device_start_used_mib: float | None = None
        self.device_end_used_mib: float | None = None
        self.device_peak_used_mib: float = 0.0
        self.device_min_free_mib: float = float("inf")
        self.proc_gpu_context_detected = False
        self.proc_compute_context_detected = False
        self.nvml_compute_listing_ok = False
        self.other_compute_only_pids_seen: set[int] = set()
        self.other_python_gpu_pids_seen: set[int] = set()
        self.max_other_compute_only_pids = 0
        self.max_wddm_cg_desktop_pids = 0
        self._pid_name_cache: dict[int, str] = {}
        self.proc_peak_vram_mib: float | None = None
        self.proc_end_vram_mib: float | None = None
        self.pdh_available = False
        self.n_gpu_samples = 0
        self.gpu_method = "disabled"

    def _get_proc_name(self, pid: int) -> str:
        name = self._pid_name_cache.get(pid)
        if name is None:
            try:
                name = psutil.Process(pid).name()
            except Exception:
                name = ""
            self._pid_name_cache[pid] = name
        return name

    def _sample_host(self):
        h = query_host_ram_mib()
        with self._lock:
            self.peak_rss_mib = max(self.peak_rss_mib, h["process_rss_mib"])
            self.peak_wset_mib = max(self.peak_wset_mib, h.get("process_peak_wset_mib", h["process_rss_mib"]))
            self.min_sys_avail_mib = min(self.min_sys_avail_mib, h["system_available_mib"])
            self.peak_sys_used_mib = max(self.peak_sys_used_mib, h["system_used_mib"])
            self.n_samples += 1

    def _sample_gpu(self, is_start: bool = False, is_end: bool = False):
        if not self.poll_gpu:
            return
        g = self._nvml.sample(self.pid) if (self._nvml is not None and self._nvml.available) else {"available": False}
        proc_v = self._pdh.query_mib() if (self._pdh is not None and self._pdh.available) else None
        with self._lock:
            if g.get("available"):
                self.gpu_available = True
                self.device_name = g["device_name"]
                self.device_total_mib = g["total_mib"]
                used = g["used_mib"]
                free = g["free_mib"]
                if is_start or self.device_start_used_mib is None:
                    self.device_start_used_mib = used
                if is_end:
                    self.device_end_used_mib = used
                self.device_peak_used_mib = max(self.device_peak_used_mib, used)
                self.device_min_free_mib = min(self.device_min_free_mib, free)
                if g.get("pid_has_gpu_context"):
                    self.proc_gpu_context_detected = True
                if g.get("pid_in_compute"):
                    self.proc_compute_context_detected = True
                if g.get("compute_query_ok") and g.get("graphics_query_ok"):
                    self.nvml_compute_listing_ok = True
                    oc = g.get("other_compute_only_pids", [])
                    self.other_compute_only_pids_seen.update(oc)
                    self.max_other_compute_only_pids = max(self.max_other_compute_only_pids, len(oc))
                    self.max_wddm_cg_desktop_pids = max(
                        self.max_wddm_cg_desktop_pids, int(g.get("n_wddm_cg_desktop_pids", 0))
                    )
                    for opid in g.get("other_gpu_pids", []):
                        if "python" in self._get_proc_name(opid).lower():
                            self.other_python_gpu_pids_seen.add(opid)
                self.n_gpu_samples += 1
            if proc_v is not None:
                self.pdh_available = True
                if self.proc_peak_vram_mib is None:
                    self.proc_peak_vram_mib = proc_v
                else:
                    self.proc_peak_vram_mib = max(self.proc_peak_vram_mib, proc_v)
                if is_end:
                    self.proc_end_vram_mib = proc_v

    def sample_now(self):
        """Force an immediate synchronous host+GPU sample (useful at known transient peak allocation points)."""
        self._sample_host()
        self._sample_gpu()

    def _loop(self):
        while not self._stop.is_set():
            self._sample_host()
            self._sample_gpu()
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self.start_host = query_host_ram_mib()
        self._sample_host()
        if self.poll_gpu:
            self._nvml = _NvmlSampler(device_index=0)
            self._pdh = _PdhProcessVramReader(self.pid)
            if self._nvml.available and self._pdh.available:
                self.gpu_method = "nvml_continuous_device_and_pdh_per_process"
            elif self._nvml.available:
                self.gpu_method = "nvml_continuous_device_only"
            else:
                self.gpu_method = "unavailable"
            self._sample_gpu(is_start=True)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_host()
        self.end_host = query_host_ram_mib()
        self._sample_gpu(is_end=True)
        if self._nvml is not None:
            self._nvml.close()
            self._nvml = None

    def summary(self) -> dict[str, Any]:
        dev_peak_delta = None
        dev_end_delta = None
        if self.gpu_available and self.device_start_used_mib is not None:
            dev_peak_delta = round(float(self.device_peak_used_mib - self.device_start_used_mib), 2)
            if self.device_end_used_mib is not None:
                dev_end_delta = round(float(self.device_end_used_mib - self.device_start_used_mib), 2)
        return {
            "host_ram": {
                "start_process_rss_mib": round(self.start_host["process_rss_mib"], 2),
                "peak_process_rss_mib": round(self.peak_rss_mib, 2),
                "peak_process_wset_mib": round(self.peak_wset_mib, 2),
                "delta_process_rss_mib": round(self.peak_rss_mib - self.start_host["process_rss_mib"], 2),
                "start_system_available_mib": round(self.start_host["system_available_mib"], 2),
                "min_system_available_mib": round(self.min_sys_avail_mib, 2),
                "system_total_mib": round(self.start_host["system_total_mib"], 2),
                "samples": int(self.n_samples),
            },
            "device_vram": {
                "gpu_available": bool(self.gpu_available),
                "measurement_method": self.gpu_method,
                "device_name": self.device_name,
                "device_total_mib": round(self.device_total_mib, 2) if self.device_total_mib is not None else None,
                "device_start_used_mib": round(self.device_start_used_mib, 2) if self.device_start_used_mib is not None else None,
                "device_end_used_mib": round(self.device_end_used_mib, 2) if self.device_end_used_mib is not None else None,
                "device_peak_used_mib": round(self.device_peak_used_mib, 2) if self.gpu_available else None,
                "device_min_free_mib": round(self.device_min_free_mib, 2) if (self.gpu_available and np.isfinite(self.device_min_free_mib)) else None,
                "device_peak_delta_used_mib": dev_peak_delta,
                "device_endpoint_delta_used_mib": dev_end_delta,
                "process_gpu_context_detected": bool(self.proc_gpu_context_detected),
                "process_compute_context_detected": bool(self.proc_compute_context_detected),
                "nvml_compute_process_listing_ok": bool(self.nvml_compute_listing_ok),
                "other_compute_only_pids_seen": sorted(self.other_compute_only_pids_seen),
                "other_python_gpu_pids_seen": sorted(self.other_python_gpu_pids_seen),
                "max_other_compute_only_pids_concurrent": int(self.max_other_compute_only_pids),
                "max_wddm_cg_desktop_pids_concurrent": int(self.max_wddm_cg_desktop_pids),
                "solo_compute_job_confirmed": bool(
                    self.nvml_compute_listing_ok
                    and len(self.other_compute_only_pids_seen) == 0
                    and len(self.other_python_gpu_pids_seen) == 0
                ),
                "pdh_per_process_available": bool(self.pdh_available),
                "process_peak_dedicated_vram_mib": round(self.proc_peak_vram_mib, 2) if self.proc_peak_vram_mib is not None else None,
                "process_end_dedicated_vram_mib": round(self.proc_end_vram_mib, 2) if self.proc_end_vram_mib is not None else None,
                "gpu_samples": int(self.n_gpu_samples),
            },
        }


# ---------------------------------------------------------------------------
# Periodic meshes (uniform hex, graded hex, periodic Kuhn 6-tet-per-cube)
# ---------------------------------------------------------------------------
def make_uniform_hex_mesh(n: int) -> MeshHex:
    g = np.linspace(0.0, 1.0, n + 1)
    return MeshHex.init_tensor(g, g, g)


def make_graded_hex_mesh(
    axes_x: np.ndarray,
    axes_y: np.ndarray | None = None,
    axes_z: np.ndarray | None = None,
    solid_mask: np.ndarray | None = None,
) -> MeshHex:
    ax = np.asarray(axes_x, dtype=np.float64)
    ay = ax if axes_y is None else np.asarray(axes_y, dtype=np.float64)
    az = ax if axes_z is None else np.asarray(axes_z, dtype=np.float64)
    mesh = MeshHex.init_tensor(ax, ay, az)
    if solid_mask is not None:
        mask = np.asarray(solid_mask, dtype=bool)
        nx, ny, nz = len(ax) - 1, len(ay) - 1, len(az) - 1
        assert mask.shape == (nx, ny, nz)
        mid = mesh.p[:, mesh.t].mean(axis=1)  # (3, ne)
        ix = np.clip(np.searchsorted(ax, mid[0], side="right") - 1, 0, nx - 1)
        iy = np.clip(np.searchsorted(ay, mid[1], side="right") - 1, 0, ny - 1)
        iz = np.clip(np.searchsorted(az, mid[2], side="right") - 1, 0, nz - 1)
        keep = np.flatnonzero(mask[ix, iy, iz])
        mesh = mesh.restrict(keep)
    return mesh


def make_periodic_tet_mesh(n: int) -> MeshTet:
    """Conforming periodic tetrahedral mesh of [0, 1]^3 using Kuhn 6-tetrahedra subdivision per cube.

    Every opposite face pair shares the identical diagonal (u, v) -> (u+1, v+1), ensuring exact face
    and edge-midpoint matching for both P1 and P2 Lagrange elements.
    """
    g = np.linspace(0.0, 1.0, n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    p = np.vstack([X.ravel(), Y.ravel(), Z.ravel()])  # (3, (n+1)^3)

    def vid(i, j, k):
        return (i * (n + 1) + j) * (n + 1) + k

    # Six Kuhn simplices from (0,0,0) to (1,1,1)
    perms = list(itertools.permutations((0, 1, 2)))
    I, J, K = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    I, J, K = I.ravel(), J.ravel(), K.ravel()

    tets = []
    for perm in perms:
        c0 = np.zeros(3, dtype=int)
        verts = [c0.copy()]
        for axis in perm:
            c0 = c0.copy()
            c0[axis] = 1
            verts.append(c0)
        # Ensure positive signed volume on unit cube
        vmat = np.column_stack([verts[1] - verts[0], verts[2] - verts[0], verts[3] - verts[0]])
        if np.linalg.det(vmat) < 0:
            verts[2], verts[3] = verts[3], verts[2]
        v_ids = [vid(I + v[0], J + v[1], K + v[2]) for v in verts]
        tets.append(np.vstack(v_ids))  # (4, n^3)

    t = np.hstack(tets).astype(np.int64)  # (4, 6 * n^3)
    return MeshTet(p, t)


# ---------------------------------------------------------------------------
# General geometric periodic DOF pairing and Floquet-Bloch prolongation P(k)
# ---------------------------------------------------------------------------
@dataclass
class PeriodicPairing:
    n_unconstrained: int
    n_reduced: int
    n_slaves: int
    master_dofs: np.ndarray        # (n_reduced,) unconstrained DOF index of each reduced DOF
    slave_dofs: np.ndarray         # (n_slaves,) unconstrained DOF index of each slave DOF
    slave_master_red: np.ndarray   # (n_slaves,) reduced DOF index of each slave's master
    slave_wraps: np.ndarray        # (n_slaves, 3) int8 wrap vector in {0, 1}^3 \ {0}
    audit: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_basis(cls, basis: Basis, tol: float = 1e-10) -> "PeriodicPairing":
        """Build general geometric periodic pairing on [0, 1]^3 for any conforming periodic skfem Basis."""
        t0 = time.perf_counter()
        N = basis.N
        X = np.asarray(basis.doflocs, dtype=np.float64)  # (3, N)
        if X.shape != (3, N):
            raise ValueError(f"Expected 3D doflocs shape (3, {N}), got {X.shape}")

        # Verify coordinates lie in [-tol, 1+tol]^3
        min_coord = float(X.min())
        max_coord = float(X.max())
        if min_coord < -tol or max_coord > 1.0 + tol:
            raise ValueError(f"DOF coordinates outside [0, 1]^3: min={min_coord}, max={max_coord}")

        # Component index (0, 1, 2) for each vector DOF
        comp = np.full(N, -1, dtype=np.int8)
        for c, ix in enumerate(basis.split_indices()):
            comp[ix] = c
        if np.any(comp < 0):
            raise RuntimeError("Some DOFs were not assigned a vector component by basis.split_indices()")

        # Determine wrap vector w in {0, 1}^3: w_d = 1 iff x_d is on the +1 face
        wraps = (np.abs(X - 1.0) < tol).T.astype(np.int8)  # (N, 3)
        is_slave = np.any(wraps != 0, axis=1)
        master_dofs = np.flatnonzero(~is_slave)
        slave_dofs = np.flatnonzero(is_slave)

        # Match each slave (x_s - w_s, comp) against master DOFs (x_m, comp) using per-component cKDTree
        slave_master_red = np.full(len(slave_dofs), -1, dtype=np.int64)
        max_dist = 0.0
        unmatched = 0
        ambiguous = 0

        for c in range(3):
            m_mask = comp[master_dofs] == c
            m_red_idx = np.flatnonzero(m_mask)
            m_coords = X[:, master_dofs[m_red_idx]].T  # (n_m_c, 3)

            s_mask = comp[slave_dofs] == c
            s_local_idx = np.flatnonzero(s_mask)
            if len(s_local_idx) == 0:
                continue
            s_global = slave_dofs[s_local_idx]
            s_img = X[:, s_global].T - wraps[s_global].astype(np.float64)

            tree = cKDTree(m_coords)
            dists, nn = tree.query(s_img, k=2)
            # d1 = nearest master distance; d2 = second-nearest (for uniqueness check)
            d1 = dists[:, 0] if dists.ndim == 2 else dists
            nn1 = nn[:, 0] if nn.ndim == 2 else nn
            d2 = dists[:, 1] if (dists.ndim == 2 and dists.shape[1] > 1) else np.full_like(d1, np.inf)

            bad = d1 > tol
            unmatched += int(np.sum(bad))
            amb = (~bad) & (d2 <= tol)
            ambiguous += int(np.sum(amb))
            if np.any(~bad):
                max_dist = max(max_dist, float(np.max(d1[~bad])))
            slave_master_red[s_local_idx[~bad]] = m_red_idx[nn1[~bad]]

        # Check slave-to-slave count (must be 0 by construction since master_dofs = ~is_slave)
        valid_matches = slave_master_red >= 0
        slave_to_slave = int(np.sum(is_slave[master_dofs[slave_master_red[valid_matches]]])) if np.any(valid_matches) else 0

        # Check per-wrap counts and verify every master on -w boundary has its matching slave (bijection check)
        wrap_counts: dict[str, int] = {}
        master_minus_counts: dict[str, int] = {}
        bijection_ok = True
        m_X = X[:, master_dofs].T  # (n_red, 3)
        for w in itertools.product((0, 1), repeat=3):
            if not any(w):
                continue
            w_arr = np.asarray(w, dtype=np.int8)
            s_cnt = int(np.sum(np.all(wraps[slave_dofs] == w_arr, axis=1)))
            # Master DOFs lying on the matching -w face/edge/corner: x_d < tol where w_d==1 and tol <= x_d < 1-tol where w_d==0?
            # Wait: a master at (0, 0, z) maps to (1, 0, z) [w=(1,0,0)], (0, 1, z) [w=(0,1,0)], AND (1, 1, z) [w=(1,1,0)]!
            # So for wrap w, the exact master domain is: x_d < tol for every d with w_d == 1 (and x_d < 1 - tol already holds for all masters).
            # Wait: let's check exact condition! Slave has x_d == 1 iff w_d == 1, and x_d < 1 iff w_d == 0.
            # Its image x_s - w has x_d == 0 if w_d == 1, and x_d in [0, 1) if w_d == 0.
            # So the exact master set corresponding to wrap w is: x_d < tol for all d with w_d == 1!
            # (Wait: a master at x=0, y=0 has x_0 < tol (matches w=(1,0,0)), x_1 < tol (matches w=(0,1,0)), AND both (matches w=(1,1,0))!)
            cond = np.ones(len(master_dofs), dtype=bool)
            for d in range(3):
                if w[d] == 1:
                    cond &= np.abs(m_X[:, d]) < tol
            m_cnt = int(np.sum(cond))
            key = f"w{w[0]}{w[1]}{w[2]}"
            wrap_counts[key] = s_cnt
            master_minus_counts[key] = m_cnt
            if s_cnt != m_cnt:
                bijection_ok = False

        audit = {
            "n_unconstrained": int(N),
            "n_reduced": int(len(master_dofs)),
            "n_slaves": int(len(slave_dofs)),
            "unmatched_slaves": int(unmatched),
            "ambiguous_slaves": int(ambiguous),
            "slave_to_slave_count": int(slave_to_slave),
            "max_pairing_distance": float(max_dist),
            "boundary_bijection_ok": bool(bijection_ok),
            "wrap_slave_counts": wrap_counts,
            "wrap_master_image_counts": master_minus_counts,
            "pairing_tol": float(tol),
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        if unmatched > 0 or ambiguous > 0 or slave_to_slave > 0:
            raise RuntimeError(f"Periodic pairing failed: {audit}")

        return cls(
            n_unconstrained=int(N),
            n_reduced=int(len(master_dofs)),
            n_slaves=int(len(slave_dofs)),
            master_dofs=master_dofs,
            slave_dofs=slave_dofs,
            slave_master_red=slave_master_red,
            slave_wraps=wraps[slave_dofs],
            audit=audit,
        )

    def prolongation(self, k: np.ndarray | None = None) -> sp.csr_matrix:
        """Build Floquet-Bloch prolongation P(k) of shape (n_unconstrained, n_reduced)."""
        red_idx = np.arange(self.n_reduced, dtype=np.int64)
        rows = np.concatenate([self.master_dofs, self.slave_dofs])
        cols = np.concatenate([red_idx, self.slave_master_red])
        if k is None or not np.any(k):
            vals = np.ones(len(rows), dtype=np.float64)
        else:
            k_arr = np.asarray(k, dtype=np.float64)
            phases = np.exp(1j * (self.slave_wraps.astype(np.float64) @ k_arr))
            vals = np.concatenate([np.ones(self.n_reduced, dtype=np.complex128), phases])
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.n_unconstrained, self.n_reduced))


# ---------------------------------------------------------------------------
# Standalone MKL PARDISO wrapper (real SPD mtype=2 and real 2N indefinite mtype=-2)
# ---------------------------------------------------------------------------
def complex_hermitian_to_real2n_upper(A: sp.csr_matrix) -> sp.csr_matrix:
    """Convert N x N complex Hermitian matrix A to upper triangle of 2N x 2N real symmetric matrix:
       [[Re(A), -Im(A)],
        [Im(A),  Re(A)]]
    """
    A_sym = 0.5 * (A + A.conj().T)
    Ar = A_sym.real.tocsr()
    Ai = A_sym.imag.tocsr()
    Ar_up = sp.triu(Ar, format="csr")
    # Ensure every diagonal entry is explicitly present in CSR for MKL PARDISO stability
    diag_zero = sp.diags(np.zeros(A.shape[0], dtype=np.float64), format="csr")
    Ar_up = (Ar_up + diag_zero).tocsr()
    A2n = sp.bmat([[Ar_up, -Ai], [None, Ar_up]], format="csr")
    A2n.sort_indices()
    return A2n


class PardisoHermitian2N:
    """Direct factorization and multi-RHS solve for complex Hermitian N x N via MKL PARDISO real 2N mtype=-2."""

    def __init__(self):
        self.solver = pypardiso.PyPardisoSolver(mtype=-2)
        self.solver.set_statistical_info_off()
        self._A2n: sp.csr_matrix | None = None
        self._N: int = 0
        self._pattern: tuple[np.ndarray, np.ndarray] | None = None

    def factor(self, A: sp.csr_matrix) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._N = int(A.shape[0])
        A2n = complex_hermitian_to_real2n_upper(A)
        same_pat = (
            self._pattern is not None
            and len(self._pattern[0]) == len(A2n.indptr)
            and len(self._pattern[1]) == len(A2n.indices)
            and np.array_equal(self._pattern[0], A2n.indptr)
            and np.array_equal(self._pattern[1], A2n.indices)
        )
        dummy = np.zeros(2 * self._N, dtype=np.float64)
        t_sym = 0.0
        if not same_pat:
            ts = time.perf_counter()
            self.solver.set_phase(11)
            self.solver._call_pardiso(A2n, dummy)
            t_sym = time.perf_counter() - ts
            self._pattern = (A2n.indptr.copy(), A2n.indices.copy())
        tn = time.perf_counter()
        self.solver.set_phase(22)
        self.solver._call_pardiso(A2n, dummy)
        t_num = time.perf_counter() - tn
        self._A2n = A2n

        n_pos_2n = int(self.solver.get_iparm(22))
        n_neg_2n = int(self.solver.get_iparm(23))
        n_pert = int(self.solver.get_iparm(14))
        peak_sym_kb = int(self.solver.get_iparm(15))
        perm_sym_kb = int(self.solver.get_iparm(16))
        num_mem_kb = int(self.solver.get_iparm(17))
        return {
            "n_complex": self._N,
            "n_real2n": 2 * self._N,
            "nnz_upper_2n": int(A2n.nnz),
            "n_pos_2n": n_pos_2n,
            "n_neg_2n": n_neg_2n,
            "n_pos_complex": n_pos_2n // 2,
            "n_neg_complex": n_neg_2n // 2,
            "odd": int(n_neg_2n % 2),
            "n_perturbed": n_pert,
            "pardiso_peak_sym_mib": round(peak_sym_kb / 1024.0, 2),
            "pardiso_perm_sym_mib": round(perm_sym_kb / 1024.0, 2),
            "pardiso_num_factor_mib": round(num_mem_kb / 1024.0, 2),
            "pardiso_total_peak_mib": round(max(peak_sym_kb, perm_sym_kb + num_mem_kb) / 1024.0, 2),
            "t_symbolic_s": round(t_sym, 4),
            "t_numeric_s": round(t_num, 4),
            "t_total_s": round(time.perf_counter() - t0, 4),
        }

    def solve(self, B: np.ndarray) -> np.ndarray:
        """Solve A Z = B for complex vector (N,) or multi-RHS matrix (N, p)."""
        assert self._A2n is not None
        B_arr = np.asarray(B, dtype=np.complex128)
        is_1d = B_arr.ndim == 1
        if is_1d:
            rhs = np.concatenate([B_arr.real, B_arr.imag]).astype(np.float64, copy=False)
            self.solver.set_phase(33)
            y = np.asarray(self.solver._call_pardiso(self._A2n, rhs), dtype=np.float64).ravel()
            return y[: self._N] + 1j * y[self._N :]
        rhs = np.asfortranarray(np.vstack([B_arr.real, B_arr.imag]), dtype=np.float64)
        self.solver.set_phase(33)
        y = np.asarray(self.solver._call_pardiso(self._A2n, rhs), dtype=np.float64)
        return y[: self._N, :] + 1j * y[self._N :, :]

    def free(self):
        self.solver.free_memory(everything=True)
        self._A2n = None
        self._pattern = None


class PardisoRealSPD:
    """Direct factorization and multi-RHS solve for real SPD matrices via MKL PARDISO mtype=2."""

    def __init__(self):
        self.solver = pypardiso.PyPardisoSolver(mtype=2)
        self.solver.set_statistical_info_off()
        self._A_up: sp.csr_matrix | None = None

    def factor(self, A: sp.csr_matrix) -> dict[str, Any]:
        t0 = time.perf_counter()
        A_sym = 0.5 * (A + A.T)
        A_up = sp.triu(A_sym, format="csr")
        diag_zero = sp.diags(np.zeros(A.shape[0], dtype=np.float64), format="csr")
        A_up = (A_up + diag_zero).tocsr()
        A_up.sort_indices()
        dummy = np.zeros(A.shape[0], dtype=np.float64)
        self.solver.set_phase(11)
        self.solver._call_pardiso(A_up, dummy)
        self.solver.set_phase(22)
        self.solver._call_pardiso(A_up, dummy)
        self._A_up = A_up
        return {
            "mtype": 2,
            "n": int(A.shape[0]),
            "nnz_upper": int(A_up.nnz),
            "n_perturbed": int(self.solver.get_iparm(14)),
            "t_factor_s": round(time.perf_counter() - t0, 4),
        }

    def solve(self, B: np.ndarray) -> np.ndarray:
        assert self._A_up is not None
        B_arr = np.asarray(B, dtype=np.float64)
        self.solver.set_phase(33)
        if B_arr.ndim == 1:
            return np.asarray(self.solver._call_pardiso(self._A_up, B_arr), dtype=np.float64).ravel()
        rhs = np.asfortranarray(B_arr, dtype=np.float64)
        return np.asarray(self.solver._call_pardiso(self._A_up, rhs), dtype=np.float64)

    def free(self):
        self.solver.free_memory(everything=True)
        self._A_up = None


# ---------------------------------------------------------------------------
# Main scikit-fem Elastic Bloch Model
# ---------------------------------------------------------------------------
class SkfemBlochModel:
    """Assembles K0, M0 once via scikit-fem and solves periodic Bloch spectra and homogenization."""

    def __init__(
        self,
        mesh: MeshHex | MeshTet,
        element_kind: str = "hex2",
        nu: float = 0.3,
        intorder: int = 5,
        pairing_tol: float = 1e-10,
    ):
        t0 = time.perf_counter()
        self.mesh = mesh
        self.element_kind = element_kind
        self.nu = float(nu)
        self.intorder = int(intorder)

        elem_map = {
            "hex1": ElementHex1,
            "hex2": ElementHex2,
            "tet1": ElementTetP1,
            "tet2": ElementTetP2,
        }
        if element_kind not in elem_map:
            raise ValueError(f"Unknown element_kind: {element_kind}")
        scalar_elem = elem_map[element_kind]()
        self.basis = Basis(mesh, ElementVector(scalar_elem), intorder=intorder)

        lam = self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
        mu = 1.0 / (2.0 * (1.0 + self.nu))

        @BilinearForm
        def stiff_form(u, v, w):
            eps = sym_grad(u)
            return ddot(2.0 * mu * eps + lam * eye(trace(eps), 3), sym_grad(v))

        @BilinearForm
        def mass_form(u, v, w):
            return dot(u, v)

        t_asm0 = time.perf_counter()
        self.K0 = asm(stiff_form, self.basis).tocsr()
        self.M0 = asm(mass_form, self.basis).tocsr()
        t_asm1 = time.perf_counter()

        self.pairing = PeriodicPairing.from_basis(self.basis, tol=pairing_tol)
        self.setup_info = {
            "skfem_version": skfem.__version__,
            "element_kind": element_kind,
            "intorder": intorder,
            "nu": self.nu,
            "n_elements": int(mesh.nelements),
            "n_vertices": int(mesh.nvertices),
            "n_dofs_unconstrained": int(self.basis.N),
            "n_dofs_reduced": int(self.pairing.n_reduced),
            "nnz_K0": int(self.K0.nnz),
            "nnz_M0": int(self.M0.nnz),
            "t_asm_s": round(t_asm1 - t_asm0, 4),
            "t_pairing_s": self.pairing.audit["elapsed_s"],
            "t_setup_total_s": round(time.perf_counter() - t0, 4),
        }

    def reduced_matrices(self, k: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix, dict[str, Any]]:
        """Assemble reduced Bloch matrices K(k) = P^H K0 P, M(k) = P^H M0 P and audit raw Hermitian errors."""
        t0 = time.perf_counter()
        k_arr = np.asarray(k, dtype=np.float64)
        P = self.pairing.prolongation(k_arr)
        PH = P.conj().T.tocsr()
        K_raw = (PH @ self.K0 @ P).tocsr()
        M_raw = (PH @ self.M0 @ P).tocsr()

        # Raw pre-symmetrization Hermitian errors
        def herm_metrics(A: sp.csr_matrix) -> dict[str, float]:
            diff = (A - A.conj().T).tocsr()
            max_a = float(np.abs(A.data).max()) if A.nnz else 0.0
            max_d = float(np.abs(diff.data).max()) if diff.nnz else 0.0
            fro_a = float(np.linalg.norm(A.data)) if A.nnz else 0.0
            fro_d = float(np.linalg.norm(diff.data)) if diff.nnz else 0.0
            return {
                "max_rel_err": max_d / max(max_a, 1e-300),
                "fro_rel_err": fro_d / max(fro_a, 1e-300),
            }

        hK = herm_metrics(K_raw)
        hM = herm_metrics(M_raw)

        # Exact Hermitian projection for downstream eigensolvers
        K = (0.5 * (K_raw + K_raw.conj().T)).tocsr()
        M = (0.5 * (M_raw + M_raw.conj().T)).tocsr()
        K.sort_indices()
        M.sort_indices()

        info = {
            "nnz_K": int(K.nnz),
            "nnz_M": int(M.nnz),
            "K_hermitian_raw": hK,
            "M_hermitian_raw": hM,
            "t_reduce_s": round(time.perf_counter() - t0, 4),
        }
        return K, M, info

    def check_mass_and_rigid_modes(self, k: np.ndarray, K: sp.csr_matrix, M: sp.csr_matrix) -> dict[str, Any]:
        """Audit M(k) positive definiteness via PARDISO inertia, and at Gamma check rigid translations."""
        ps = PardisoHermitian2N()
        m_fac = ps.factor(M)
        ps.free()
        out: dict[str, Any] = {
            "M_spd_inertia": {
                "n_pos_complex": m_fac["n_pos_complex"],
                "n_neg_complex": m_fac["n_neg_complex"],
                "odd": m_fac["odd"],
                "n_perturbed": m_fac["n_perturbed"],
                "is_spd": bool(
                    m_fac["n_neg_complex"] == 0
                    and m_fac["n_pos_complex"] == M.shape[0]
                    and m_fac["odd"] == 0
                    and m_fac["n_perturbed"] == 0
                ),
                "t_factor_s": m_fac["t_total_s"],
            }
        }
        if is_gamma_wavevector(k):
            # Build exact unit translation vectors e_x, e_y, e_z in reduced periodic basis
            N_unc = self.basis.N
            N_red = self.pairing.n_reduced
            comp_unc = np.full(N_unc, -1, dtype=np.int8)
            for c, ix in enumerate(self.basis.split_indices()):
                comp_unc[ix] = c
            comp_red = comp_unc[self.pairing.master_dofs]
            E_rig = np.zeros((N_red, 3), dtype=np.float64)
            for c in range(3):
                E_rig[comp_red == c, c] = 1.0
            M_rig = np.real(E_rig.T @ (M @ E_rig))
            K_rig = np.real(E_rig.T @ (K @ E_rig))
            out["Gamma_rigid_body_check"] = {
                "M_rigid_3x3": M_rig.tolist(),
                "K_rigid_3x3": K_rig.tolist(),
                "M_rigid_max_abs_err_vs_I": float(np.max(np.abs(M_rig - np.eye(3)))),
                "K_rigid_max_abs_err_vs_0": float(np.max(np.abs(K_rig))),
            }
        return out

    def homogenize_periodic(self) -> dict[str, Any]:
        """Periodic static homogenization C* on the unit cell (sanity check: equals iso D on homogeneous solid)."""
        t0 = time.perf_counter()
        P = self.pairing.prolongation(None)  # real periodic prolongation
        Kp = (P.T @ self.K0 @ P).tocsr()
        X = np.asarray(self.basis.doflocs, dtype=np.float64)  # (3, N_unc)
        split = self.basis.split_indices()
        N_unc = self.basis.N
        U0 = np.zeros((N_unc, 6), dtype=np.float64)
        eps_eye = np.eye(6)
        for c in range(6):
            e = eps_eye[c]
            E = np.array(
                [
                    [e[0], e[5] / 2.0, e[4] / 2.0],
                    [e[5] / 2.0, e[1], e[3] / 2.0],
                    [e[4] / 2.0, e[3] / 2.0, e[2]],
                ],
                dtype=np.float64,
            )
            for comp, ix in enumerate(split):
                U0[ix, c] = (E @ X[:, ix])[comp]
        F = -P.T @ (self.K0 @ U0)
        N_red = Kp.shape[0]
        keep = np.ones(N_red, dtype=bool)
        # Pin one node's 3 components (first DOF of each component in reduced space)
        comp_unc = np.full(N_unc, -1, dtype=np.int8)
        for c, ix in enumerate(split):
            comp_unc[ix] = c
        comp_red = comp_unc[self.pairing.master_dofs]
        for c in range(3):
            keep[int(np.flatnonzero(comp_red == c)[0])] = False
        Kr = Kp[keep][:, keep].tocsr()
        spd = PardisoRealSPD()
        spd_stats = spd.factor(Kr)
        Ur = spd.solve(F[keep])
        spd.free()
        U = np.zeros((N_red, 6), dtype=np.float64)
        U[keep] = Ur
        tot = U0 + P @ U
        C = tot.T @ (self.K0 @ tot)
        C = 0.5 * (C + C.T)
        res = float(np.max(np.abs(Kr @ Ur - F[keep])) / max(float(np.max(np.abs(F))), 1e-300))
        D_iso = isotropic_elasticity_voigt(self.nu)
        return {
            "C": C.tolist(),
            "max_abs_err_vs_iso_D": float(np.max(np.abs(C - D_iso))),
            "linear_solve_rel_res": res,
            "pardiso_mtype": spd_stats["mtype"],
            "pardiso_n_perturbed": spd_stats["n_perturbed"],
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }

    def solve_bloch_modes(
        self,
        k: np.ndarray,
        nev: int,
        sigma: float = -0.01,
        extra: int | None = None,
        m_krylov: int = 5,
        rtol: float = 1e-10,
        max_restarts: int = 80,
        audit_f_stars: list[float] | None = None,
        dense_crosscheck: bool = False,
        seed: int = 7,
        rigid_f_tol: float = 1e-3,
    ) -> dict[str, Any]:
        """Solve lowest `nev` Bloch eigenpairs at wave vector k via restarted M-orthonormal block Krylov
        with MKL PARDISO shift-invert multi-RHS solves, and audit mode completeness via Sylvester inertia.

        Rigid-body zero-mode classification (`f* <= rigid_f_tol`) is strictly gated on `is_gamma_wavevector(k)`
        so that genuine low-frequency acoustic modes near Gamma (k != 0 mod 2*pi*Z^3) are never treated as rigid.
        """
        t_start = time.perf_counter()
        k_arr = np.asarray(k, dtype=np.float64)
        is_gamma = is_gamma_wavevector(k_arr)
        K, M, mat_info = self.reduced_matrices(k_arr)
        N = int(K.shape[0])

        mass_audit = self.check_mass_and_rigid_modes(k_arr, K, M)

        # Factor K - sigma M via real 2N MKL PARDISO
        ps = PardisoHermitian2N()
        A_shift = (K - sigma * M).tocsr()
        fac_stats = ps.factor(A_shift)

        # Block Krylov setup
        if extra is None:
            extra = max(16, nev // 3)
        p = min(nev + extra, N)
        m_eff = max(1, min(m_krylov, N // max(p, 1)))
        if p == N:
            m_eff = 1

        rng = np.random.default_rng(seed)
        X = rng.standard_normal((N, p)) + 1j * rng.standard_normal((N, p))

        def m_orthonormalize(Z: np.ndarray, Qs: list[np.ndarray], MQs: list[np.ndarray]):
            for _ in range(2):
                for Qb, MQb in zip(Qs, MQs):
                    Z = Z - Qb @ (MQb.conj().T @ Z)
            MZ = M @ Z
            G = Z.conj().T @ MZ
            G = 0.5 * (G + G.conj().T)
            g, U = sla.eigh(G)
            g_max = float(np.max(g)) if len(g) else 0.0
            keep = g > 1e-12 * max(g_max, 1e-300)
            if not np.any(keep):
                return np.zeros((N, 0), dtype=np.complex128), np.zeros((N, 0), dtype=np.complex128)
            W = U[:, keep] / np.sqrt(g[keep])[None, :]
            return Z @ W, MZ @ W

        def compute_residuals(V: np.ndarray, lam: np.ndarray):
            KV = K @ V
            MV = M @ V
            R = KV - MV * lam[None, :]
            nR = np.linalg.norm(R, axis=0)
            nKV = np.linalg.norm(KV, axis=0)
            nMV = np.linalg.norm(MV, axis=0)
            rel_K = nR / np.maximum(nKV, 1e-300)
            rel_sum = nR / np.maximum(nKV + np.abs(lam) * nMV, 1e-300)
            abs_over_M = nR / np.maximum(nMV, 1e-300)
            return rel_K, rel_sum, abs_over_M

        t_eig0 = time.perf_counter()
        n_rhs_solves = 0
        lam_cur = np.zeros(p, dtype=np.float64)
        rel_K = np.ones(nev, dtype=np.float64)
        rel_sum = np.ones(nev, dtype=np.float64)
        abs_over_M = np.ones(nev, dtype=np.float64)
        hist: list[float] = []

        for it in range(1, max_restarts + 1):
            Qb, MQb = m_orthonormalize(X, [], [])
            Qs, MQs = [Qb], [MQb]
            # On restarts > 1, only expand columns that are not yet tightly converged (plus the buffer columns)
            if it == 1:
                act_idx = np.arange(Qb.shape[1])
            else:
                # Re-check which of the first nev Ritz vectors are still above rtol * 0.2.
                # Only treat f* <= rigid_f_tol as rigid when k == 0 (mod 2*pi*Z^3).
                f_prev = lam_to_f_star(lam_cur[:nev], self.nu)
                nonrigid_prev = (f_prev > rigid_f_tol) if is_gamma else np.ones(nev, dtype=bool)
                need = np.flatnonzero((rel_K > rtol * 0.2) & nonrigid_prev)
                buf = np.arange(min(nev, Qb.shape[1]), Qb.shape[1])
                act_idx = np.unique(np.concatenate([need, buf])).astype(int)
                if len(act_idx) == 0:
                    act_idx = np.arange(Qb.shape[1])

            cur_MQ = MQb[:, act_idx]
            for _ in range(m_eff - 1):
                if cur_MQ.shape[1] == 0:
                    break
                # Apply shift-invert operator: (K - sigma M)^{-1} M Q_last
                Y = ps.solve(cur_MQ)
                n_rhs_solves += cur_MQ.shape[1]
                Z, MZ = m_orthonormalize(Y, Qs, MQs)
                if Z.shape[1] == 0:
                    break
                Qs.append(Z)
                MQs.append(MZ)
                cur_MQ = MZ
            Q = np.hstack(Qs)
            KQ = K @ Q
            H = Q.conj().T @ KQ
            H = 0.5 * (H + H.conj().T)
            lam_all, V_sub = sla.eigh(H)
            p_take = min(p, len(lam_all))
            lam_cur = np.real(lam_all[:p_take])
            X = Q @ V_sub[:, :p_take]

            rel_K, rel_sum, abs_over_M = compute_residuals(X[:, :nev], lam_cur[:nev])
            f_cur = lam_to_f_star(lam_cur[:nev], self.nu)
            nonrigid = (f_cur > rigid_f_tol) if is_gamma else np.ones(nev, dtype=bool)
            rmax_nonrigid = float(np.max(rel_K[nonrigid])) if np.any(nonrigid) else 0.0
            rmax_rigid_lam = float(np.max(np.abs(lam_cur[:nev][~nonrigid]))) if np.any(~nonrigid) else 0.0
            hist.append(rmax_nonrigid)
            if rmax_nonrigid <= rtol and rmax_rigid_lam <= 1e-11:
                break
            if len(hist) >= 6 and rmax_nonrigid <= 3e-10 and rmax_rigid_lam <= 1e-11 and rmax_nonrigid >= 0.90 * min(hist[-5:-1]):
                break

        t_eig1 = time.perf_counter()
        lam_out = lam_cur[:nev]
        f_out = lam_to_f_star(lam_out, self.nu)

        # Sylvester inertia completeness audits (reusing the same PARDISO symbolic pattern!)
        t_aud0 = time.perf_counter()
        inertia_audits: list[dict[str, Any]] = []
        # Always include the base shift sigma < 0 check (already factored!)
        inertia_audits.append(
            {
                "label": "below_spectrum_sigma",
                "f_star_shift": None,
                "sigma": float(sigma),
                "n_neg_complex": int(fac_stats["n_neg_complex"]),
                "odd": int(fac_stats["odd"]),
                "n_perturbed": int(fac_stats["n_perturbed"]),
                "computed_below": int(np.sum(lam_out < sigma)),
                "mismatch": int(fac_stats["n_neg_complex"] - int(np.sum(lam_out < sigma))),
                "t_factor_s": fac_stats["t_total_s"],
            }
        )
        if audit_f_stars:
            for f_sh in audit_f_stars:
                s_sh = f_star_to_sigma(f_sh, self.nu)
                st = ps.factor((K - s_sh * M).tocsr())
                comp_below = int(np.sum(lam_out < s_sh))
                inertia_audits.append(
                    {
                        "label": f"f_star={f_sh}",
                        "f_star_shift": float(f_sh),
                        "sigma": float(s_sh),
                        "n_neg_complex": int(st["n_neg_complex"]),
                        "odd": int(st["odd"]),
                        "n_perturbed": int(st["n_perturbed"]),
                        "computed_below": comp_below,
                        "mismatch": int(st["n_neg_complex"] - comp_below),
                        "t_factor_s": st["t_total_s"],
                    }
                )
        t_aud1 = time.perf_counter()
        ps.free()

        # Optional dense LAPACK cross-check (exact algebraic reference on small meshes)
        dense_check = None
        if dense_crosscheck:
            td0 = time.perf_counter()
            w_dense = sla.eigh(K.toarray(), M.toarray(), eigvals_only=True)
            f_dense = lam_to_f_star(w_dense[:nev], self.nu)
            nr_mask = (f_dense > rigid_f_tol) if is_gamma else np.ones(nev, dtype=bool)
            dense_check = {
                "max_abs_f_diff_all": float(np.max(np.abs(f_out - f_dense))),
                "max_abs_f_diff_nonrigid": float(np.max(np.abs(f_out[nr_mask] - f_dense[nr_mask]))) if np.any(nr_mask) else 0.0,
                "max_abs_lam_diff_all": float(np.max(np.abs(lam_out - w_dense[:nev]))),
                "t_dense_s": round(time.perf_counter() - td0, 4),
            }

        nonrigid_mask = (f_out > rigid_f_tol) if is_gamma else np.ones(nev, dtype=bool)
        rigid_mask = ~nonrigid_mask
        return {
            "k": k_arr.tolist(),
            "k_over_pi": (k_arr / np.pi).tolist(),
            "is_gamma": bool(is_gamma),
            "nev": int(nev),
            "n_dofs_reduced": N,
            "sigma": float(sigma),
            "block_width": int(p),
            "m_krylov": int(m_eff),
            "restarts": int(it),
            "n_rhs_solves": int(n_rhs_solves),
            "lambda": lam_out.tolist(),
            "f_star": f_out.tolist(),
            "rel_res_K": rel_K.tolist(),
            "rel_res_sum": rel_sum.tolist(),
            "abs_res_over_M": abs_over_M.tolist(),
            "max_rel_res_K_nonrigid": float(np.max(rel_K[nonrigid_mask])) if np.any(nonrigid_mask) else 0.0,
            "max_rel_res_sum_nonrigid": float(np.max(rel_sum[nonrigid_mask])) if np.any(nonrigid_mask) else 0.0,
            "n_rigid_found": int(np.sum(rigid_mask)),
            "max_rigid_abs_lambda": float(np.max(np.abs(lam_out[rigid_mask]))) if np.any(rigid_mask) else None,
            "max_rigid_f_star": float(np.max(f_out[rigid_mask])) if np.any(rigid_mask) else None,
            "matrix_info": mat_info,
            "mass_audit": mass_audit,
            "factor_stats": fac_stats,
            "inertia_audits": inertia_audits,
            "dense_crosscheck": dense_check,
            "timing_s": {
                "reduce": mat_info["t_reduce_s"],
                "factor_shift": fac_stats["t_total_s"],
                "eigensolve": round(t_eig1 - t_eig0, 4),
                "inertia_audits": round(t_aud1 - t_aud0, 4),
                "total": round(time.perf_counter() - t_start, 4),
            },
        }
