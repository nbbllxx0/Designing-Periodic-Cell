import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def probe_env():
    info = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count_logical": os.cpu_count(),
        "packages": {},
        "cuda": {},
        "mkl_pardiso": {},
    }
    pkgs = [
        "numpy", "scipy", "skfem", "meshio", "gmsh", "pypardiso", "mkl",
        "torch", "cupy", "petsc4py", "slepc4py", "dolfinx", "psutil",
        "numba", "cython", "trimesh", "pyvista", "pyamg", "vtk",
        "scikits.umfpack", "threadpoolctl", "skimage", "pydantic",
    ]
    for p in pkgs:
        try:
            m = importlib.import_module(p)
            info["packages"][p] = str(getattr(m, "__version__", "installed"))
        except Exception as e:
            info["packages"][p] = None

    try:
        import torch
        info["cuda"]["torch_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda"]["device_name"] = torch.cuda.get_device_name(0)
            info["cuda"]["cuda_version"] = str(torch.version.cuda)
            props = torch.cuda.get_device_properties(0)
            info["cuda"]["total_memory_bytes"] = int(props.total_memory)
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["cuda"]["free_memory_bytes"] = int(free_b)
    except Exception as e:
        info["cuda"]["error"] = str(e)

    # Check psutil memory
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["host_ram"] = {
            "total_bytes": int(vm.total),
            "available_bytes": int(vm.available),
            "used_bytes": int(vm.used),
            "percent": float(vm.percent),
        }
        info["cpu_count_physical"] = psutil.cpu_count(logical=False)
    except Exception as e:
        info["host_ram"] = {"error": str(e)}

    # Check isolated MKL PARDISO availability via pypardiso (zero imports from parent repository)
    try:
        import numpy as np
        import pypardiso
        import scipy.sparse as sp

        # Indefinite symmetric (mtype=-2) check
        A_ind = sp.csr_matrix(np.diag([2.0, -1.0, 3.0]))
        A_ind_up = sp.triu(A_ind, format="csr")
        A_ind_up.sort_indices()
        p_ind = pypardiso.PyPardisoSolver(mtype=-2)
        p_ind.set_statistical_info_off()
        rhs_ind = np.array([2.0, -1.0, 3.0], dtype=np.float64)
        p_ind.set_phase(11)
        p_ind._call_pardiso(A_ind_up, np.zeros(3, dtype=np.float64))
        p_ind.set_phase(22)
        p_ind._call_pardiso(A_ind_up, np.zeros(3, dtype=np.float64))
        n_pos = int(p_ind.get_iparm(22))
        n_neg = int(p_ind.get_iparm(23))
        p_ind.set_phase(33)
        x_ind = np.asarray(p_ind._call_pardiso(A_ind_up, rhs_ind), dtype=np.float64).ravel()
        p_ind.free_memory(everything=True)

        # SPD (mtype=2) check
        A_spd = sp.csr_matrix(np.diag([2.0, 4.0, 3.0]))
        A_spd_up = sp.triu(A_spd, format="csr")
        A_spd_up.sort_indices()
        p_spd = pypardiso.PyPardisoSolver(mtype=2)
        p_spd.set_statistical_info_off()
        rhs_spd = np.array([2.0, 4.0, 3.0], dtype=np.float64)
        p_spd.set_phase(11)
        p_spd._call_pardiso(A_spd_up, np.zeros(3, dtype=np.float64))
        p_spd.set_phase(22)
        p_spd._call_pardiso(A_spd_up, np.zeros(3, dtype=np.float64))
        n_pert_spd = int(p_spd.get_iparm(14))
        p_spd.set_phase(33)
        x_spd = np.asarray(p_spd._call_pardiso(A_spd_up, rhs_spd), dtype=np.float64).ravel()
        p_spd.free_memory(everything=True)

        info["mkl_pardiso"]["pypardiso_isolated_ok"] = bool(
            n_pos == 2 and n_neg == 1 and n_pert_spd == 0
        )
        info["mkl_pardiso"]["mtype_neg2_inertia"] = {"n_pos": n_pos, "n_neg": n_neg}
        info["mkl_pardiso"]["mtype_neg2_residual"] = float(np.linalg.norm(A_ind @ x_ind - rhs_ind))
        info["mkl_pardiso"]["mtype_2_n_perturbed"] = n_pert_spd
        info["mkl_pardiso"]["mtype_2_residual"] = float(np.linalg.norm(A_spd @ x_spd - rhs_spd))
    except Exception as e:
        info["mkl_pardiso"]["pypardiso_isolated_ok"] = False
        info["mkl_pardiso"]["error"] = repr(e)

    # Check scikit-fem 3D elements available
    try:
        import skfem
        el_names = [n for n in dir(skfem) if n.startswith("ElementHex") or n.startswith("ElementTet") or n.startswith("ElementVector")]
        mesh_names = [n for n in dir(skfem) if n.startswith("MeshHex") or n.startswith("MeshTet")]
        info["skfem_details"] = {
            "version": skfem.__version__,
            "elements_3d": el_names,
            "meshes_3d": mesh_names,
        }
    except Exception as e:
        info["skfem_details"] = {"error": repr(e)}

    # Check docker running (read-only)
    try:
        r = subprocess.run(["docker", "ps", "--format", "{{.Names}} {{.Image}} {{.Status}}"],
                           capture_output=True, text=True, timeout=5)
        info["docker_ps"] = {
            "returncode": r.returncode,
            "stdout": r.stdout.strip(),
            "stderr": r.stderr.strip(),
        }
    except Exception as e:
        info["docker_ps"] = {"error": repr(e)}

    return info


if __name__ == "__main__":
    res = probe_env()
    out_path = Path(__file__).parent / "env_probe.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
