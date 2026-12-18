"""Baseline: run the PowerMove and Enola compilers on a QASM circuit and report their times.

Both tools are imported from a clone of the PowerMove repository
(github.com/Scarlett0815/PowerMove, branch ``powermove-cz-throttling``) next to
this repo (``../PowerMove``): ``mvqc`` (PowerMove, one AOD), ``mvqc_multi_aod``
and ``enola``. The circuit is transpiled to {u1, u2, u3, cz, id} and split into
CZ blocks; each tool's transfer and movement times come from its own model, and
gate time is the number of CZ stages run times T_RYDBERG_US. PowerMove's CZ
throttling can split a stage, so its CZ stages are counted as they run. Results
are printed; with ``--csv`` and ``--benchmark`` they also replace (or add) that
benchmark's PowerMove and Enola rows in a timings CSV such as
``benchmarks/output/scheduler_batch_timings.csv`` (solver "PowerMove" for
storage off, "PowerMove (storage on)" with ``--storage``). PowerMove runs are not
repeatable (its CZ blocks are sets), so ``--repeats N`` runs it N times and
keeps the smallest T_exec. With ``--per-qubit`` PowerMove also reports how many
times each qubit is loaded into (and unloaded from) the AOD.

One-AOD PowerMove runs are also scored with ``fidelity.py``: every CZ stage and
move PowerMove makes is recorded (``mvqc`` is run from its source with two trace
lines added; the clone is not edited), written as a schedule and scored twice,
with fidelity.py's parameters and with PowerMove's own (QuEra) ones. The factors
are printed; ``--fidelity-csv`` (with ``--benchmark``) replaces or adds them in a
CSV, and ``--schedule`` keeps the schedule file. See benchmarks/FIDELITY.md.

Usage (from the repo root):

    python benchmarks/powermove_script.py \\
        --qasm inputs/qasm_files/qLDPC/bb_n144_k12_d12_cz_syndrome.qasm

    python benchmarks/powermove_script.py \\
        --qasm inputs/qasm_files/qft/qft_n63_transpiled.qasm --repeats 3 \\
        --csv benchmarks/output/scheduler_batch_timings.csv --benchmark QFT-63

    python benchmarks/powermove_script.py \
        --qasm inputs/qasm_files/bv/bv_n50.qasm --skip-enola --repeats 3 \
        --fidelity-csv benchmarks/output/powermove_fidelity.csv --benchmark BV-50
"""

import argparse
import collections
import contextlib
import csv
import importlib.util
import io
import math
import os
import random
import sys
import tempfile
import time

import networkx
from qiskit import QuantumCircuit, QuantumRegister, transpile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(REPO_ROOT, ".."))
POWERMOVE_ROOT = os.path.join(PROJECT_ROOT, "PowerMove")#change this to the name of your clone
if POWERMOVE_ROOT not in sys.path:
    sys.path.insert(0, POWERMOVE_ROOT)

from Construct_Circuit import get_cz_blocks


def _load_traced_mvqc():
    """PowerMove's ``mvqc``, run from its source with two trace lines added.

    ``TRACE`` gets ("cz", pairs) for every CZ stage run (after CZ throttling)
    and ("move", [(qubit, (x, y) before, (x, y) after), ...]) for every
    parallel move group; storage rows have y < 0. Each stage's moves follow its
    "cz" entry.
    """
    path = os.path.join(POWERMOVE_ROOT, "mvqc.py")
    with open(path, encoding="utf-8") as fh:
        source = fh.read()
    hooks = {
        "        cir_fidelity_2q_gate *= pow(Fidelity_2Q_Gate, len(mg))\n":
            "        TRACE.append(('cz', [tuple(m) for m in mg]))\n",
        "            cir_fidelity_atom_transfer *= pow(Fidelity_Atom_Transfer, len(list_active_qubits))\n":
            "            TRACE.append(('move', [(m[0], tuple(pos[m[0]]), tuple(m[1])) for m in ms]))\n",
    }
    for anchor, line in hooks.items():
        if source.count(anchor) != 1:
            raise RuntimeError(f"{path} has changed: no unique line {anchor.strip()!r} to trace after")
        source = source.replace(anchor, anchor + line)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("mvqc", loader=None))
    module.__file__ = path
    module.TRACE = []
    exec(compile(source, path, "exec"), module.__dict__)
    return module


powermove_module = _load_traced_mvqc()
import mvqc_multi_aod as powermove_multi_aod_module
from enola import enola, storage_gate_scheduling as enola_stage_scheduling
from router.codegen import T_ACTIVATE

import fidelity

powermove_stage_scheduling = powermove_module.storage_gate_scheduling


# Table 1 of the paper: one CZ pulse (0.416 us) plus the pulse switching time (2 us) per CZ stage.
T_RYDBERG_US = 0.416 + 2.0
# Both artifacts charge this fidelity per atom transfer, so the number of atom
# transfers is log(cir_fidelity_atom_transfer) / log(FIDELITY_ATOM_TRANSFER).
FIDELITY_ATOM_TRANSFER = 0.999


# The ../PowerMove clone times its moves as cubic profiles at 2750 m/s^2.
POWERMOVE_MOTION = {"max_acceleration": "2750 m/s^2", "movement_shape": "Cubic_Spline"}
# PowerMove schedules no one-qubit gates. Charge one layer of them (0.25 us gate +
# 2 us t_switch, Table 1 and the naive_n_dag configs) before the first CZ stage
# and after every CZ stage.
ONE_Q_LAYER_US = 0.25 + 2.0
FIDELITY_FIELDS = [
    "Benchmark", "solver", "parameters", "atoms", "time (µs)", "1q gates", "2q gates", "transfers",
    "moved legs", "cooling events", "F 1q gates", "F 2q gates", "F heating", "F transfer loss",
    "F motion loss", "F cooling", "F decoherence", "F idle excitation", "fidelity",
]


def _atom_transfers(fidelity_atom_transfer: float) -> int:
    """Number of atom transfers implied by an artifact's total transfer fidelity."""
    return round(math.log(fidelity_atom_transfer) / math.log(FIDELITY_ATOM_TRANSFER))


@contextlib.contextmanager
def _track_stages(gate_stages: list, loads: collections.Counter):
    """While active, record every stage PowerMove's one-AOD ``mvqc`` runs.

    ``mvqc`` takes each stage's CZs off a deque (CZ throttling may put a
    reduced stage back and retry it), builds a cycle graph whose nodes are the
    stage's moves (qubit, target), and calls ``update`` once per stage it runs.
    Wraps those three names in the module (does not edit it). Per stage run:
    one CZ stage if it has gates, and one load (and unload) per moved qubit.
    Counting moved qubits as loads is right only because PowerMove loads and
    unloads every atom it moves in every stage (no atom stays in the AOD
    between stages); it does not carry over to a scheduler that holds atoms.
    """
    module = powermove_module
    last = {"gates": [], "moves": []}

    class RecordingDeque(collections.deque):
        def popleft(self):
            last["gates"] = super().popleft()
            return last["gates"]

    class RecordingNetworkx:
        def __getattr__(self, name):
            return getattr(networkx, name)

        def simple_cycles(self, graph):
            last["moves"] = list(graph.nodes)
            return networkx.simple_cycles(graph)

    original_update = module.update

    def update(*args, **kwargs):
        gate_stages[0] += bool(last["gates"])
        for qubit, _ in last["moves"]:
            loads[qubit] += 1
        last["moves"] = []
        return original_update(*args, **kwargs)

    saved = module.deque, module.nx, module.update
    module.deque, module.nx, module.update = RecordingDeque, RecordingNetworkx(), update
    try:
        yield
    finally:
        module.deque, module.nx, module.update = saved


def load_cz_blocks(qasm_path: str):
    """Transpile the QASM to the artifacts' basis; return (num_qubits, CZ blocks, one-qubit gate count)."""
    circ = QuantumCircuit.from_qasm_file(qasm_path)
    # get_cz_blocks reads register-local q._index, so give it one register (global order).
    flat = QuantumCircuit(QuantumRegister(circ.num_qubits, "q"), *circ.cregs)
    for inst in circ.data:
        flat.append(inst.operation, [flat.qubits[circ.find_bit(q).index] for q in inst.qubits], inst.clbits)
    circ = flat
    test_circuit = transpile(
        circ,
        basis_gates=["u1", "u2", "u3", "cz", "id"],
        optimization_level=2,
    )
    one_qubit_gates = sum(
        1 for inst in test_circuit.data
        if inst.operation.num_qubits == 1 and inst.operation.name not in ("measure", "barrier")
    )
    # get_cz_blocks prints every block.
    with contextlib.redirect_stdout(io.StringIO()):
        cz_blocks = get_cz_blocks(test_circuit)
    return test_circuit.num_qubits, cz_blocks, one_qubit_gates


def _require_unit_distance(d: int) -> None:
    """The current PowerMove repository has no distance scaling (the artifact's ``d``)."""
    if d != 1:
        raise ValueError(f"d={d} is not supported: the current PowerMove repository has no distance scaling")


def run_powermove(
    qasm_path: str,
    d: int,
    num_aod: int,
    quiet: bool,
    storage_flag: bool = False,
    per_qubit: bool = False,
) -> dict:
    """Compile with PowerMove (``mvqc``) and return its stage counts and times in us.

    With ``per_qubit`` the result also holds each qubit's AOD load count (one
    AOD only). One-AOD results also hold PowerMove's ``trace`` (see
    ``_load_traced_mvqc``) for ``powermove_fidelity``.
    """
    _require_unit_distance(d)
    if per_qubit and num_aod != 1:
        raise ValueError("per-qubit load counts need num_aod=1")
    t0 = time.time()
    n, cz_blocks, one_qubit_gates = load_cz_blocks(qasm_path)
    powermove_module.TRACE.clear()
    row = math.ceil(math.sqrt(n))

    gate_stages, loads = [0], collections.Counter()
    if num_aod == 1:
        tracking = _track_stages(gate_stages, loads)

        def run():
            return powermove_module.mvqc(cz_blocks, row, n, storage_flag)
    else:
        # mvqc_multi_aod has no CZ throttling: its stages are the scheduled ones.
        gate_stages[0] = sum(len(powermove_multi_aod_module.storage_gate_scheduling(g, storage_flag)) for g in cz_blocks)
        tracking = contextlib.nullcontext()

        def run():
            return powermove_multi_aod_module.mvqc(cz_blocks, row, n, storage_flag, num_aod)
    with tracking:
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                result = run()
        else:
            result = run()
    gate_stages = gate_stages[0]
    transfer_us, move_us, fidelity_transfer, movement_stages = result[0], result[1], result[6], result[8]

    gate_time_us = gate_stages * T_RYDBERG_US
    transport_us = transfer_us + move_us

    extra = {}
    if per_qubit:
        # Each stage that moves a qubit loads and unloads it once, so the
        # unload counts equal these.
        per_qubit_loads = [loads.get(q, 0) for q in range(n)]
        max_loads = max(per_qubit_loads)
        extra = {
            "per_qubit_loads": per_qubit_loads,
            "max_loads_one_qubit": max_loads,
            "max_load_qubits": [q for q, c in enumerate(per_qubit_loads) if c == max_loads],
            "mean_loads_per_qubit": sum(per_qubit_loads) / n,
        }

    return {
        "qasm": qasm_path,
        "qubits": n,
        "row": row,
        "storage_flag": storage_flag,
        "d": d,
        "num_aod": num_aod,
        "gate_stages": gate_stages,
        # mvqc: every movement stage picks atoms up and drops them off, and
        # adds 2 * MUS_PER_FRM (load + unload) of transfer time per stage; each moved
        # atom is charged one transfer fidelity per stage (per load/unload pair).
        "load_steps": movement_stages,
        "unload_steps": movement_stages,
        "atoms_loaded": _atom_transfers(fidelity_transfer),
        "atoms_unloaded": _atom_transfers(fidelity_transfer),
        "transfer_us": transfer_us,
        "move_us": move_us,
        "transport_us": transport_us,
        "gate_time_us": gate_time_us,
        "total_exec_us": transport_us + gate_time_us,
        "t_comp_s": time.time() - t0,
        "one_qubit_gates": one_qubit_gates,
        "trace": list(powermove_module.TRACE) if num_aod == 1 else None,
        **extra,
    }


def run_enola(qasm_path: str, d: int, quiet: bool) -> dict:
    """Compile with Enola and return its stage counts and times in us."""
    _require_unit_distance(d)
    t0 = time.time()
    n, cz_blocks, _ = load_cz_blocks(qasm_path)
    row = math.ceil(math.sqrt(n))

    gate_stages = 0
    for gates in cz_blocks:
        gate_stages += len(enola_stage_scheduling(gates, False))

    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            result = enola(cz_blocks, row, n)
    else:
        result = enola(cz_blocks, row, n)
    transfer_us, move_us, fidelity_transfer = result[0], result[1], result[6]

    gate_time_us = gate_stages * T_RYDBERG_US
    transport_us = transfer_us + move_us

    return {
        "qasm": qasm_path,
        "qubits": n,
        "row": row,
        "d": d,
        "gate_stages": gate_stages,
        # Enola emits Activate (load) and Deactivate (unload) instructions of
        # T_ACTIVATE us each and charges the fidelity per atom in each, so
        # these totals count loads and unloads together.
        "load_unload_steps": round(transfer_us / T_ACTIVATE),
        "atom_loads_plus_unloads": _atom_transfers(fidelity_transfer),
        "transfer_us": transfer_us,
        "move_us": move_us,
        "transport_us": transport_us,
        "gate_time_us": gate_time_us,
        "total_exec_us": transport_us + gate_time_us,
        "t_comp_s": time.time() - t0,
    }


def fidelity_parameter_sets() -> dict:
    """The parameter sets PowerMove's schedule is scored with.

    "ours" is fidelity.py's (locally addressed gates, so no global pulse).
    "quera" is PowerMove's own constants in mvqc.py: its Rydberg pulse is
    global, so every idle atom in the interaction zone takes PowerMove's
    1 - (1 - F_2Q) / 2 per CZ stage. Heating, motion loss and cooling use
    fidelity.py's trap in both.
    """
    m = powermove_module
    return {
        "ours": {"F_1Q": fidelity.F_1Q, "F_2Q": fidelity.F_2Q, "P_LOSS_TRANSFER": fidelity.P_LOSS_TRANSFER,
                 "T2": fidelity.T2, "F_IDLE_PULSE": None},
        "quera": {"F_1Q": m.Fidelity_1Q_Gate, "F_2Q": m.Fidelity_2Q_Gate,
                  "P_LOSS_TRANSFER": 1 - m.Fidelity_Atom_Transfer,
                  "T2": m.Coherence_Time * 1e-6,  # mvqc adds idle times in us
                  "F_IDLE_PULSE": 1 - (1 - m.Fidelity_2Q_Gate) / 2},
    }


def powermove_schedule(result: dict) -> tuple[str, int]:
    """PowerMove's trace as a schedule file for fidelity.py, and the idle-atom count of a global pulse.

    PowerMove site (x, y) is grid (2y, 2x), so traps sit on even coordinates.
    Each moved atom is loaded and unloaded in its move step; each stage's CZs
    follow its moves. The one-qubit gates are counted in one final step. The
    idle count sums, over CZ stages, the interaction-zone (y >= 0) atoms not in
    a CZ; with storage on every atom starts in storage.
    """
    site = lambda p: f"({2 * p[1]},{2 * p[0]})"
    n = result["qubits"]
    y = {q: -1 if result["storage_flag"] else 0 for q in range(n)}
    steps, pending, idle = [], None, 0

    def flush():
        nonlocal idle
        if pending:
            steps.append(" ".join(f"cz q[{a}],q[{b}];" for a, b in pending))
            idle += sum(v >= 0 for v in y.values()) - 2 * len(pending)

    for kind, data in result["trace"]:
        if kind == "cz":
            flush()
            pending = data
        else:
            steps.append(" ".join(f"load q[{q}] -> {site(s)} : {site(e)};" for q, s, e in data))
            steps.append(" ".join(f"unload q[{q}] -> {site(e)} : {site(e)};" for q, s, e in data))
            for q, _, e in data:
                y[q] = e[1]
    flush()
    if result["one_qubit_gates"]:
        steps.append(" ".join(["u3 q[0];"] * result["one_qubit_gates"]))
    one_q_us = (result["gate_stages"] + 1) * ONE_Q_LAYER_US if result["one_qubit_gates"] else 0.0
    lines = [f"solver: PowerMove (storage {'on' if result['storage_flag'] else 'off'})",
             f"final_time: {result['total_exec_us'] + one_q_us} microsecond", "",
             "T=0", "initialize " + " ".join(f"q[{q}] -> (0,0);" for q in range(n))]
    for t, step in enumerate(steps, 1):
        lines += [f"T={t}", step]
    return "\n".join(lines) + "\n", idle


def powermove_fidelity(result: dict, parameters: dict, schedule_path: str | None = None) -> dict:
    """Score a one-AOD PowerMove run with fidelity.py and one of ``fidelity_parameter_sets``."""
    text, idle = powermove_schedule(result)
    with tempfile.TemporaryDirectory() as tmp:
        path = schedule_path or os.path.join(tmp, "powermove.schedule.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        factors, counts, _, atoms, time_us = fidelity.estimate(path, POWERMOVE_MOTION, parameters=parameters)
    factors["decoherence"] = fidelity.decoherence(atoms, time_us, parameters["T2"])
    factors["idle excitation"] = parameters["F_IDLE_PULSE"] ** idle if parameters["F_IDLE_PULSE"] else 1.0
    return {"atoms": atoms, "time_us": time_us, "counts": counts, "factors": factors,
            "fidelity": math.prod(factors.values())}


def print_fidelity(scores: dict) -> None:
    print("PowerMove fidelity (fidelity.py):")
    for name, f in scores.items():
        print(f"  {name}: time_us={f['time_us']:.1f} fidelity={f['fidelity']:.6g}")
        print("    " + ", ".join(f"{k}={v}" for k, v in f["counts"].items()))
        print("    " + ", ".join(f"{k}={v:.6g}" for k, v in f["factors"].items()))
    print()


def update_fidelity_csv(path: str, benchmark: str, solver: str, scores: dict) -> None:
    """Replace (or add) this benchmark's rows for ``solver`` in a fidelity CSV, one per parameter set."""
    rows = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if not (r["Benchmark"] == benchmark and r["solver"] == solver)]
    for name, f in scores.items():
        c, x = f["counts"], f["factors"]
        rows.append({
            "Benchmark": benchmark, "solver": solver, "parameters": name, "atoms": f["atoms"],
            "time (µs)": f"{f['time_us']:.1f}", "1q gates": c["1q gates"], "2q gates": c["2q gates"],
            "transfers": c["transfers"], "moved legs": c["moved legs"], "cooling events": c["cooling events"],
            **{f"F {k}": f"{x[k]:.6g}" for k in ("1q gates", "2q gates", "heating", "transfer loss",
                                                  "motion loss", "cooling", "decoherence", "idle excitation")},
            "fidelity": f"{f['fidelity']:.6g}",
        })
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIDELITY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"updated {solver} fidelity rows for {benchmark} in {path}")


def print_result(name: str, result: dict) -> None:
    print(f"{name}:")
    print(f"  qasm={result['qasm']}")
    print(f"  qubits={result['qubits']} row={result['row']}")
    if "storage_flag" in result:
        print(f"  storage={result['storage_flag']}")
    print(f"  gate_stages={result['gate_stages']}")
    for key in ("load_steps", "unload_steps", "atoms_loaded", "atoms_unloaded",
                "load_unload_steps", "atom_loads_plus_unloads"):
        if key in result:
            print(f"  {key}={result[key]}")
    print(f"  transfer_us={result['transfer_us']:.6f}")
    print(f"  move_us={result['move_us']:.6f}")
    print(f"  transport_us={result['transport_us']:.6f}")
    print(f"  gate_time_us={result['gate_time_us']:.6f}")
    print(f"  total_exec_us={result['total_exec_us']:.6f}")
    print(f"  t_comp_s={result['t_comp_s']:.6f}")
    if "per_qubit_loads" in result:
        print(f"  max_loads_one_qubit={result['max_loads_one_qubit']} (= max unloads)")
        print(f"  max_load_qubits={result['max_load_qubits']}")
        print(f"  mean_loads_per_qubit={result['mean_loads_per_qubit']:.3f}")
        print(f"  per_qubit_loads={result['per_qubit_loads']}")
    print()


TIMINGS_FIELDS = ["solver", "config_json", "qasm_arg", "Tcomp (s)", "output_file", "Texec (µs)", "Benchmark"]


def update_timings_csv(path: str, benchmark: str, results: dict) -> None:
    """Replace (or add) one row per solver for ``benchmark`` in a timings CSV.

    ``results`` maps a solver name ("PowerMove", "Enola") to its run_* result.
    Other rows are kept as they are.
    """
    rows, fields = [], TIMINGS_FIELDS
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames or TIMINGS_FIELDS
            rows = [r for r in reader if not (r["Benchmark"] == benchmark and r["solver"] in results)]
    for solver, result in results.items():
        rows.append({
            "solver": solver,
            "config_json": "benchmarks/powermove_script.py",
            "qasm_arg": os.path.basename(result["qasm"]),
            "Tcomp (s)": round(result["t_comp_s"], 2),
            "output_file": "",
            "Texec (µs)": round(result["total_exec_us"], 2),
            "Benchmark": benchmark,
        })
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"updated {', '.join(results)} rows for {benchmark} in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PowerMove then Enola on a QASM circuit (default: the [[144,12,12]] BB syndrome circuit)"
    )
    parser.add_argument(
        "--qasm",
        default=os.path.join(REPO_ROOT, "inputs", "qasm_files", "qLDPC", "bb_n144_k12_d12_cz_syndrome.qasm"),
        help="Path to QASM file (default: inputs/qasm_files/qLDPC/bb_n144_k12_d12_cz_syndrome.qasm)",
    )
    parser.add_argument("--d", type=int, default=1,
                        help="Distance scaling factor d; the current PowerMove repository supports only 1 (default: 1)")
    parser.add_argument("--num-aod", type=int, default=1, help="PowerMove number of AODs (default: 1)")
    parser.add_argument(
        "--storage",
        action="store_true",
        help="Enable the storage-zone model (default: disabled, matching the paper's non-storage column)",
    )
    parser.add_argument(
        "--paper-placement",
        action="store_true",
        help="Reproduce the RNG advance in PowerMove's original BV benchmark script",
    )
    parser.add_argument(
        "--per-qubit",
        action="store_true",
        help="Also report PowerMove's AOD load (= unload) count per qubit, its maximum and mean",
    )
    parser.add_argument(
        "--skip-enola",
        action="store_true",
        help="Run only PowerMove instead of also running the Enola comparison",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show raw PowerMove/Enola logs",
    )
    parser.add_argument("--skip-powermove", action="store_true", help="Run only Enola")
    parser.add_argument("--repeats", type=int, default=1,
                        help="PowerMove runs; the one with the smallest T_exec is kept (default: 1)")
    parser.add_argument("--csv", help="Timings CSV whose PowerMove/Enola rows for --benchmark are replaced or added")
    parser.add_argument("--benchmark", help="Benchmark label for --csv and --fidelity-csv, e.g. QFT-63")
    parser.add_argument("--fidelity-csv",
                        help="Fidelity CSV whose PowerMove rows for --benchmark are replaced or added")
    parser.add_argument("--schedule", help="Also write PowerMove's schedule (fidelity.py format) to this file")
    args = parser.parse_args()

    qasm_path = os.path.abspath(args.qasm)
    if not os.path.exists(qasm_path):
        raise FileNotFoundError(f"QASM file not found: {qasm_path}")
    if (args.csv or args.fidelity_csv) and not args.benchmark:
        parser.error("--csv and --fidelity-csv need --benchmark")
    if (args.csv or args.fidelity_csv or args.schedule) and args.num_aod != 1:
        parser.error("--csv, --fidelity-csv and --schedule record one-AOD PowerMove runs")

    quiet = not args.verbose

    if args.paper_placement:
        # The artifact's BV benchmark makes this otherwise-unused draw before
        # simulated-annealing placement, changing the deterministic layout.
        random.choice(range(10))

    if args.skip_powermove and args.skip_enola:
        parser.error("nothing to run: both --skip-powermove and --skip-enola")
    results = {}
    if not args.skip_powermove:
        runs = [run_powermove(qasm_path, args.d, args.num_aod, quiet, args.storage, args.per_qubit)
                for _ in range(args.repeats)]
        if args.repeats > 1:
            print("PowerMove T_exec per run (us): " + ", ".join(f"{r['total_exec_us']:.1f}" for r in runs))
        pm = min(runs, key=lambda r: r["total_exec_us"])
        print_result("PowerMove", pm)
        solver = "PowerMove (storage on)" if args.storage else "PowerMove (storage off)"
        if args.num_aod == 1:
            scores = {name: powermove_fidelity(pm, parameters, args.schedule if i == 0 else None)
                      for i, (name, parameters) in enumerate(fidelity_parameter_sets().items())}
            print_fidelity(scores)
            if args.fidelity_csv:
                update_fidelity_csv(args.fidelity_csv, args.benchmark, solver, scores)
        # The timings CSV keeps storage-off runs as "PowerMove".
        results["PowerMove (storage on)" if args.storage else "PowerMove"] = pm
    if not args.skip_enola:
        en = run_enola(qasm_path, args.d, quiet)
        print_result("Enola", en)
        results["Enola"] = en
    if args.csv:
        update_timings_csv(args.csv, args.benchmark, results)


if __name__ == "__main__":
    main()
