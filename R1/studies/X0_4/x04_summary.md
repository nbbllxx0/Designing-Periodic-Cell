# Task X0_4 Summary — S13.1 Stiffness-Label Audit & Practical Hz-Range Hypothetical Custom Material Demonstration

- **Task ID:** `X0_4`
- **Serves:** Reviewer 4 Comment 1 (`R4.1`)
- **Primary output file:** `tasks/X0_4/x04_results.json`
- **Checker codebase used:** Frozen redesigned phase-averaged, phase-spread-guarded candidate (`work/tasks/X0_1/frozen_code`, 17 `amm` modules verified isolated).

## Part 1 — Supplementary Section S13.1 (`supp_body.tex:893`) Label Audit
Confirmed mislabeling against `work/tasks/T11/t11_results.json` (`split_c`):
- **Current text (`supp_body.tex:893`, status `pending_writer_application`):** *"For corresponding six-cell blocks the uniaxial estimate increases from 7.654 to 765.394~kN/mm and the estimated mass from 0.4115~kg to 411.5 tonnes."*
- **Pipeline write-separation boundary:** Under the revision pipeline rules, experiment tasks must never edit `revision/manuscript/*.tex` (any direct edit is reverted as a violation). The exact verified replacement sentence is handed off in `tasks/X0_4/FOR_WRITER.md` for application in the next writer pass, and `tasks/X0_4/run_x04.py` audits `supp_body.tex` non-destructively without asserting that the erroneous text must remain present.
- **Verified 3D homogenized FE six-cell block axial stiffness** (bonded rigid end plates, traction-free sides, $m=8$ elements/cell, guarded $E_{100} = 63.758969\text{ MPa}$, $G = 2.492796\text{ MPa}$, worst guarded $\nu_{100} = 0.041502$): **`7.653945 kN/mm`** (`7.654 kN/mm`) at $a_0 = 20\text{ mm}$ $\to$ **`765.394453 kN/mm`** (`765.394 kN/mm`) at $a = 2\text{ m}$ (exact ratio `100.0`).
- **Verified uniaxial stiffness estimate** ($6 E_{100} a$): **`7.651076 kN/mm`** (`7.651 kN/mm`) at $a_0 = 20\text{ mm}$ $\to$ **`765.107629 kN/mm`** (`765.108 kN/mm`) at $a = 2\text{ m}$ (ratio `100.0`; 3D FE is `+0.0375%` stiffer due to lateral Poisson restraint at the bonded plates).

## Part 2 — Practical-Size Hz-Range Hypothetical Custom Isotropic Material Demonstrations
Both cases specify hypothetical compliant, high-density isotropic solid inputs ($E_s = 15.0\text{ MPa}$, $\rho_s = 3000\text{ kg/m}^3$, with no specific compound or filler formulation claimed), unit cell $a = 50\text{ mm}$ ($6\times 6\times 6$ block $= 300\text{ mm}$ cube, envelope $0.027\text{ m}^3$, bar width $7.57\text{ mm}$, $6.05$ voxels at $n = 40$), targeting $E_{100,\min} = 0.50\text{ MPa}$ and a complete elastic-wave band gap over **$250\text{--}350\text{ Hz}$** (a higher target interval than the $115.0\text{--}149.5\text{ Hz}$ target of the $2\text{ m}$ PA12 scaling case):

| Metric | PA12 Mount ($20\text{ mm}$, T11) | Scaled PA12 ($2\text{ m}$, T11) | Hypothetical Custom `H1` ($\nu_s = 0.39$) | Hypothetical Custom `H2` ($\nu_s = 0.45$) |
|---|---:|---:|---:|---:|
| Material $(E_s, \nu_s, \rho_s)$ | $1.70\text{ GPa}, 0.39, 1010\text{ kg/m}^3$ | $1.70\text{ GPa}, 0.39, 1010\text{ kg/m}^3$ | $15.0\text{ MPa}, 0.39, 3000\text{ kg/m}^3$ | $15.0\text{ MPa}, 0.45, 3000\text{ kg/m}^3$ |
| Shear-wave speed $c_t$ (m/s) | $778.11$ | $778.11$ | $42.41$ | $41.52$ |
| Atlas available / `check_bounds` | Yes / `FEASIBLE` | Yes / `FEASIBLE` | Yes / `FEASIBLE` (rank-1 selected) | No / `NOT_REFUTED`, atlas `UNAVAILABLE` |
| Cell size $a$ / $6\times 6\times 6$ cube edge | $20\text{ mm}$ / $0.12\text{ m}$ | $2\text{ m}$ / $12\text{ m}$ | $50\text{ mm}$ / $0.30\text{ m}$ | $50\text{ mm}$ / $0.30\text{ m}$ |
| Six-cell block mass (extrapolated $\phi = 0.2358$) | $0.4115\text{ kg}$ | $411.5\text{ t}$ | **$19.10\text{ kg}$** ($21{,}547\times$ lighter than $2\text{ m}$ PA12) | **$19.10\text{ kg}$** |
| Requested complete band gap | $11.50\text{--}14.95\text{ kHz}$ | $115.0\text{--}149.5\text{ Hz}$ | $250\text{--}350\text{ Hz}$ | $250\text{--}350\text{ Hz}$ |
| Guarded safe interval (physical) | $10.28\text{--}25.60\text{ kHz}$ (v0.2.0) | $102.84\text{--}255.96\text{ Hz}$ (v0.2.0) | **$230.53\text{--}538.95\text{ Hz}$** (revised rule) | **$234.51\text{--}518.50\text{ Hz}$** (revised rule) |
| Guarded safe interval ($f^*$) | $[0.264338, 0.657906]$ | $[0.264338, 0.657906]$ | $[0.271789, 0.635409]$ | $[0.282392, 0.624355]$ |
| Certificate verdict / edge status | `certified` | `certified` | **`certified` / `resolved`** | **`certified` / `resolved`** |
| Guarded lower $E_{100}$ (MPa) | $63.76$ | $63.76$ | **$0.563$** (`0.5626`) | **$0.564$** (`0.5641`) |
| 3D homogenized FE $k_{\text{block}}$ (kN/mm) | $7.654$ | $765.394$ | **$0.1688$** (`168.84 N/mm`) | **$0.1693$** (`169.29 N/mm`) |
| Uniaxial estimate $6 E_{100} a$ (kN/mm) | $7.651$ | $765.108$ | **$0.1688$** (`168.77 N/mm`) | **$0.1692$** (`169.22 N/mm`) |
| Deflection at $200\text{ N}$ / $500\text{ N}$ (mm) | — ($0.235\text{ mm}$ at $1.8\text{ kN}$) | — ($2.35\ \mu\text{m}$ at $1.8\text{ kN}$) | $1.18\text{ mm}$ ($0.39\%$) / $2.96\text{ mm}$ ($0.99\%$) | $1.18\text{ mm}$ ($0.39\%$) / $2.95\text{ mm}$ ($0.98\%$) |
| Self-weight base stress (effective / solid) | $0.28\text{ kPa}$ / $1.19\text{ kPa}$ | $28.0\text{ kPa}$ / $118.9\text{ kPa}$ | $2.08\text{ kPa}$ / $8.83\text{ kPa}$ ($0.18\%$ avg strain) | $2.08\text{ kPa}$ / $8.83\text{ kPa}$ ($0.18\%$ avg strain) |
| Static / dynamic $E_s$ window (MPa) | $\ge 1600$ / $\le 2130$ | $\ge 1600$ / $\le 2130$ | $\ge 13.33$ / $[6.33, 17.64]$ | $\ge 13.30$ / $[6.83, 17.05]$ |
| As-built $\pm 0.01 a$ screen (`robust`) | `false` (dilate ok, erode fails static) | `false` (dilate ok, erode fails static) | `false` ($\pm 0.50\text{ mm}$: erode $0.480\text{ MPa}$, dilate gap fails) | `false` ($\pm 0.50\text{ mm}$: erode $0.489\text{ MPa}$, dilate gap fails) |

## Scaling Ratios (`H1` vs. PA12 at $\nu_s = 0.39$)
- Solid modulus ratio $E_{s,\text{PA12}}/E_{s,\text{custom}} = 113.33\times$; density ratio $\rho_{s,\text{custom}}/\rho_{s,\text{PA12}} = 2.97\times$; shear-wave speed ratio $c_{t,\text{PA12}}/c_{t,H1} = 18.35\times$ ($c_t \propto \sqrt{E_s/\rho_s}$).
- Guarded effective modulus $E_{100}$ scales linearly with $E_s$ ($113.33\times$ ratio), whereas six-cell block axial stiffness $k_{\text{block}} \propto E_s a$ depends on both $E_s$ and cell size $a$ ($45.33\times$ lower than the $a = 20\text{ mm}$ PA12 block and $4{,}533\times$ lower than the $a = 2\text{ m}$ PA12 block).
- The PA12 scaled case ($115.0\text{--}149.5\text{ Hz}$) and the hypothetical custom-input cases ($250\text{--}350\text{ Hz}$) target different frequency intervals.
