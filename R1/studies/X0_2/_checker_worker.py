"""Isolated single-call worker for Task X0_2 live released_v020 checker execution.

Invoked in a fresh `python -B` subprocess with strictly ONE code root (`C:\\AI\\AgenticMetamaterials`),
asserting exact `checker_hash() == f99ce2b2f65d7630` and module isolation, passing ONLY blinded
`(spec, gap, nu)` into `amm.certify.bloch_block(spec, gap, nu=nu)`.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def main() -> None:
    payload = json.loads(sys.stdin.read())
    code_root = pathlib.Path(payload["code_root"]).resolve()
    expected_hash = str(payload["expected_checker_hash"])
    spec = payload["spec"]
    gap = payload["gap"]
    nu = float(payload["nu"])

    # Strictly prepend ONLY the requested code root
    sys.path.insert(0, str(code_root))

    import numpy as np
    import amm  # noqa: F401
    import amm.bloch as bloch
    import amm.certify as cert

    actual_hash = cert.checker_hash()
    if actual_hash != expected_hash:
        raise RuntimeError(f"checker_hash mismatch: got {actual_hash}, expected {expected_hash}")

    expected_prefix = str((code_root / "amm").resolve()).lower()
    loaded_mods = {}
    for mod_name, mod_obj in list(sys.modules.items()):
        if (mod_name == "amm" or mod_name.startswith("amm.")) and getattr(mod_obj, "__file__", None):
            mp = str(pathlib.Path(mod_obj.__file__).resolve())
            if not mp.lower().startswith(expected_prefix):
                raise RuntimeError(
                    f"Module isolation breach: {mod_name} -> {mp} (expected under {expected_prefix})"
                )
            loaded_mods[mod_name] = mp

    t0 = time.perf_counter()
    report = cert.bloch_block(spec, gap, nu=nu)
    elapsed_s = round(time.perf_counter() - t0, 3)

    # Read-only exact float64 capture of the exact adversarial k-points used inside bloch_block
    # (for three-way adversarial-k parity verification; never alters bloch_block report)
    adv_ks_rad_exact = None
    adv_match_ok = None
    if isinstance(report.get("adversarial"), dict) and report["adversarial"].get("ks") is not None:
        m10, _ = cert._mesh(spec, int(report["adversarial"].get("n", 10)), nu)
        adv_raw = bloch.adversarial_ks(m10, float(gap["f_lo"]), float(gap["f_hi"]))
        ks_rad = np.asarray(adv_raw["ks"], dtype=np.float64)
        ks_round = np.round(ks_rad / np.pi, 4).tolist()
        adv_match_ok = bool(ks_round == report["adversarial"]["ks"])
        if not adv_match_ok:
            raise RuntimeError(
                f"Adversarial k determinism check failed: {ks_round} != {report['adversarial']['ks']}"
            )
        adv_ks_rad_exact = ks_rad.tolist()

    out = {
        "rule_set": payload["rule_set"],
        "checker_hash": actual_hash,
        "code_root": str(code_root),
        "n_amm_modules_verified": len(loaded_mods),
        "isolation_verified": True,
        "blinded_inputs": {"spec": spec, "gap": gap, "nu": nu},
        "elapsed_s": elapsed_s,
        "adversarial_ks_rad_exact": adv_ks_rad_exact,
        "adversarial_ks_determinism_verified": adv_match_ok,
        "report": report,
    }
    sys.stdout.write(json.dumps(out))


if __name__ == "__main__":
    main()
