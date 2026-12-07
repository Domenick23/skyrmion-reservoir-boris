"""Figure 3(b) workflow for the existing importable MicMag2 transport library.

No BORIS connection or output creation occurs on import, plan, plot, or status.
The magnetic solver is BORIS LLG-STT/RK4; electrical solves use Python/SciPy.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil
import time
import traceback
import numpy as np

from boris_transport import (connect, values, BorisCurrentAdapter,
                             check_time_advance, TIME_TOLERANCE_STEP_FRACTION)
from micromagnum_transport_solver import MicromagnumAMRTransport, UPSTREAM_COMMIT
from transport_solver import read_ovf, write_ovf
from figure3b_experiment import PulseProtocol, random_sequence, write_pattern_dataset

DEPENDENCIES = ("micromagnum_figure3b_experiment.py", "micromagnum_transport_solver.py",
                "boris_transport.py", "transport_solver.py", "figure3b_experiment.py")


class StopRequested(Exception):
    """A STOP_REQUESTED file requested a clean stop at a saved sample."""


def stamp():
    return time.strftime("%Y%m%d_%H%M%S", time.gmtime()) + f"_{time.time_ns()%1000000000:09d}Z"


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding="utf-8")
    replace_file(temporary, path)


def replace_file(source, destination):
    """Tolerate short Windows reader/antivirus locks, without losing the old file."""
    for delay in (0., .02, .05, .1, .2, .5):
        if delay:
            time.sleep(delay)
        try:
            Path(source).replace(destination)
            return
        except PermissionError:
            if delay == .5:
                raise


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def magnetic_digest(m):
    return hashlib.sha256(np.ascontiguousarray(m, dtype="<f8").tobytes()).hexdigest()


def phase_plan(protocol, config):
    """Map all pulse edges to integer magnetic steps; never accumulate Python time."""
    dt = config["dt_fs"] * 1e-15
    protocol.validate_steps(dt)

    def aligned(seconds):
        n = int(round(seconds / dt))
        if not np.isclose(n * dt, seconds, rtol=1e-11, atol=1e-22):
            raise ValueError("Pulse edges and refresh intervals must align with magnetic dt")
        return n

    refresh = aligned(config["update_ps"] * 1e-12)
    rest_refresh = aligned(config["rest_update_ps"] * 1e-12)
    if min(refresh, rest_refresh) < 1:
        raise ValueError("Refresh interval must be at least one magnetic step")
    return dict(dt=dt, end=aligned(protocol.duration_s),
                refresh=refresh, rest_refresh=rest_refresh,
                boundaries=sorted(set(aligned(x) for x in protocol.boundaries())),
                rests=[(aligned(a), aligned(b)) for a, b in protocol.rests()])


def next_block(step, plan):
    resting = any(a <= step < b for a, b in plan["rests"])
    edge = plan["boundaries"][bisect_right(plan["boundaries"], step)]
    return min(plan["rest_refresh"] if resting else plan["refresh"], edge-step, plan["end"]-step)


def build_plan(config, explicit_sequence=None):
    numeric = [config[k] for k in ("duration_ns", "voltage", "frequency_ghz", "amr", "dt_fs",
                                  "update_ps", "rest_update_ps", "checkpoint_ps", "figure_window_ns")]
    if not np.isfinite(numeric).all():
        raise ValueError("Experiment settings must be finite")
    if min(config[k] for k in ("duration_ns", "voltage", "frequency_ghz", "dt_fs", "update_ps",
                               "rest_update_ps", "checkpoint_ps", "figure_window_ns")) <= 0 or config["amr"] <= -100:
        raise ValueError("Use positive time scales/voltage and AMR greater than -100 percent")
    if config["linear_tol"] <= 0 or not np.isfinite(config["linear_tol"]):
        raise ValueError("Linear tolerance must be positive and finite")
    sequence = (explicit_sequence.upper() if explicit_sequence is not None else
                random_sequence(config["duration_ns"], config["frequency_ghz"], config["seed"]))
    protocol = PulseProtocol(sequence, config["frequency_ghz"], config["voltage"],
                             config["initial_delay_periods"], config["final_rest_periods"])
    phase_plan(protocol, config)
    window = min(config["figure_window_ns"], protocol.duration_s * 1e9)
    reference_periods = max(1, int(np.ceil(window * 1e-9 / protocol.period_s -
                                         protocol.initial_delay_periods - 1e-10)))
    reference_ns = reference_periods * protocol.period_s * 1e9 if config["linear_reference"] else 0.
    phases = [("train", protocol)]
    if config["linear_reference"]:
        phases += [("isolated_sine", PulseProtocol("S", protocol.frequency_ghz, protocol.amplitude, 0., reference_periods-1)),
                   ("isolated_square", PulseProtocol("Q", protocol.frequency_ghz, protocol.amplitude, 0., reference_periods-1))]
    for _, schedule in phases:
        phase_plan(schedule, config)
    return dict(protocol=vars(protocol), pulse_count=len(sequence),
                sine_count=sequence.count("S"), square_count=sequence.count("Q"),
                driven_duration_ns=len(sequence)*protocol.period_s*1e9,
                train_duration_ns=protocol.duration_s*1e9, figure_window_ns=window,
                isolated_reference_duration_ns_each=reference_ns,
                total_simulated_duration_ns=protocol.duration_s*1e9+2*reference_ns,
                sequence_sha256=hashlib.sha256(sequence.encode("ascii")).hexdigest(),
                phases=[dict(name=name, protocol=vars(schedule)) for name, schedule in phases],
                magnetic_steps_train=phase_plan(protocol, config)["end"],
                time_validation=dict(tolerance_step_fraction=TIME_TOLERANCE_STEP_FRACTION,
                                     tolerance_fs=max(1e-19, TIME_TOLERANCE_STEP_FRACTION*config["dt_fs"]*1e-15)*1e15,
                                     checks="Cumulative clock AND advance of each magnetic block"))


def read_table(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty trace: " + str(path))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def plot_results(folder):
    """Postprocess saved CSV files only; never contact BORIS."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = Path(folder)
    manifest = json.loads((folder/"experiment.json").read_text(encoding="utf-8"))
    protocol = PulseProtocol(**manifest["protocol"])
    data = read_table(folder/"train"/"coupled.csv")
    t = data["time_s"]
    r0 = data["R_ohm"][0]
    response = data["R_ohm"]/r0-1
    mask = t <= manifest["figure_window_ns"]*1e-9+1e-20
    excerpt_t = t[mask]
    linear = None
    if all((folder/name/"summary.json").exists() for name in ("isolated_sine", "isolated_square")):
        references = {code: read_table(folder/name/"coupled.csv") for code, name in
                      (("S", "isolated_sine"), ("Q", "isolated_square"))}
        linear = np.zeros_like(excerpt_t)
        for index, code in enumerate(protocol.sequence):
            lag = excerpt_t-(protocol.initial_delay_periods+index)*protocol.period_s
            reference = references[code]
            if lag.max() > reference["time_s"][-1]+1e-18:
                raise RuntimeError("Isolated response is too short for the requested reconstruction")
            kernel = (reference["R_ohm"]-reference["R_ohm"][0])/r0
            linear += np.interp(lag, reference["time_s"], kernel, left=0., right=0.)
        with (folder/"linear_reconstruction.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_ns", "physical_R_over_R0_minus_1", "linear_R_over_R0_minus_1", "voltage_mV"])
            writer.writerows(zip(excerpt_t*1e9, response[mask], linear, data["V_V"][mask]*1000))
    # Reuse the established label exporter, retaining its original CSV schema.
    write_pattern_dataset(folder, manifest, data)
    for excerpt, name in ((False, "full_pulse_train_es"), (True, "figure3b_es")):
        selected = mask if excerpt else np.ones(len(t), dtype=bool)
        end = manifest["figure_window_ns"] if excerpt else protocol.duration_s*1e9
        fig, ax = plt.subplots(figsize=(14, 4.8), constrained_layout=True)
        other = ax.twinx()
        red, = ax.plot(t[selected]*1e9, response[selected], color="#d62728", lw=1.15 if excerpt else .55,
                       label="Resistencia simulada")
        handles = [red]
        if excerpt and linear is not None:
            yellow, = ax.plot(excerpt_t*1e9, linear, color="#b7ad00", lw=1.1, alpha=.75, label="Reconstrucción lineal")
            handles.append(yellow)
        # Sample the prescribed waveform independently; show both sides of jumps.
        dense = np.linspace(0., end*1e-9, max(2001, int(end*protocol.frequency_ghz)*250))
        edges = np.array(protocol.boundaries())
        edges = edges[(edges > 0) & (edges <= end*1e-9)]
        dense = np.unique(np.r_[dense, edges, edges-protocol.period_s*1e-8])
        blue, = other.plot(dense*1e9, [protocol.voltage(x)*1000 for x in dense],
                           color="#1456b8", ls="--", lw=1.35 if excerpt else .55, alpha=.9,
                           label="Voltaje aplicado")
        handles.append(blue)
        ax.set(xlim=(0., end), xlabel="Tiempo (ns)", ylabel=r"Resistencia $R/R_0-1$")
        other.set(ylabel="Voltaje (mV)", ylim=(-1.2*protocol.amplitude*1000, 1.2*protocol.amplitude*1000))
        other.tick_params(axis="y", labelcolor="#1456b8")
        other.yaxis.label.set_color("#1456b8")
        ax.axhline(0., color="gray", lw=.5)
        ax.grid(alpha=.18)
        mode = "esténcil original" if manifest["config"]["cross_normalization"] == "upstream" else "normalización tensorial corregida"
        title = "Figura 3(b): primeros" if excerpt else "Tren aleatorio completo:"
        ax.set_title(f"{title} {end:g} ns · MicMag2, {mode}\n"
                     f"{protocol.frequency_ghz:g} GHz · {protocol.amplitude*1000:g} mV · AMR {manifest['config']['amr']:g} %")
        ax.legend(handles=handles, loc="upper right", fontsize=9)
        for extension in ("png", "svg"):
            fig.savefig(folder/(name+"."+extension), dpi=200)
        plt.close(fig)
    metrics = dict(R0_ohm=float(r0), last_train_time_ns=float(t[-1]*1e9), train_samples=len(t),
                   excerpt_samples=int(mask.sum()), linear_reconstruction_available=linear is not None,
                   figure_window_ns=manifest["figure_window_ns"],
                   normalization="Initial train R0; isolated kernels subtract their own initial resistance; no fitting")
    if linear is not None:
        metrics["max_abs_physical_minus_linear"] = float(np.max(abs(response[mask]-linear)))
    atomic_json(folder/"figure3b_metrics.json", metrics)
    return metrics


def run_phase(ns, folder, source, protocol, config, *, expected_initial_digest=None, on_sample=None):
    """A continuous magnetic trajectory, with frozen-M transport between blocks."""
    folder.mkdir()
    plan = phase_plan(protocol, config)
    dt = plan["dt"]
    solver = MicromagnumAMRTransport(amr=config["amr"], sigma_perp=5e6,
        cross_normalization=config["cross_normalization"], linear_tolerance=config["linear_tol"],
        preconditioning="reference_lu")
    # Every phase starts from the same frozen equilibrium and a fresh solver.
    ns.loadsim(str(source))
    ns.savedataflag(0)
    ns.dataprecision(14)
    ns.cuda(config["cuda"])
    if not np.allclose(ns.ecellsize("FM"), solver.steps, rtol=1e-12, atol=0):
        raise RuntimeError("Source electrical mesh differs from the transport solver")
    ns.setode("LLG-STT", "RK4")
    ns.setdt(dt)
    ns.setstage(meshname="FM", stagetype="Hxyz")
    ns.editstagevalue(0, [0., 0., .4/(4*np.pi*1e-7)])
    ns.editdatasave(0, "none")
    ns.reset()
    ns.disabletransportsolver(1)
    adapter = BorisCurrentAdapter(ns, solver, folder, "current")
    mpath = folder/"live_M.ovf"
    step = 0
    actual = float(values(ns, "time")[0])
    clock = check_time_advance(0., actual, 0, 0, dt)
    previous_seconds = 0.
    last_voltage = None
    start = time.perf_counter()
    next_checkpoint_ps = config["checkpoint_ps"]
    samples = 0
    maxima = {key: 0. for key in ("abs_net_over_I", "BORIS_abs_net_over_I", "cell_balance_relative_error",
                                 "abs_BORIS_time_error_s", "abs_BORIS_block_time_error_s")}
    charge_seconds = 0.
    response_min = response_max = 0.
    with (folder/"coupled.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        while True:
            ns.saveovf2("FM", "M", "bin8", str(mpath))
            m, header = read_ovf(mpath)
            if step == 0:
                initial_digest = magnetic_digest(m)
                if expected_initial_digest is not None and initial_digest != expected_initial_digest:
                    raise RuntimeError("Initial magnetization differs between the train and isolated controls")
                write_ovf(folder/"initial_M.ovf", m, [float(header[a+"stepsize"]) for a in "xyz"], quantity="M", units="A/m")
            # Virtual reference solve measures R at zero voltage without injecting a probe current.
            info = solver.solve(m)
            v = float(protocol.voltage(step*dt))
            if last_voltage == v == 0.:
                current, net = values(ns, "I")
            else:
                current, net = adapter.inject(v)
                last_voltage = v
            expected = info["I"]*v/solver.reference_voltage
            if abs(current-expected) > max(abs(expected)*1e-8, 1e-15):
                raise RuntimeError("BORIS imported current does not match the shared-face terminal current")
            boris_balance = abs(net/current) if abs(current) > 1e-15 else 0.
            if boris_balance > 1e-7:
                raise RuntimeError("BORIS terminal current imbalance after import")
            row = dict(time_s=step*dt, V_V=v, I_A=current, Net_I_A=net, R_ohm=info["R_ohm"],
                I_reference_A=info["I"], I_expected_A=expected, Net_I_reference_A=info["net_I"],
                abs_net_over_I=info["abs_net_over_I"], gmres_iterations=info["gmres_iterations"],
                gmres_cycles=info["gmres_cycles"], linear_relative_residual=info["linear_relative_residual"],
                max_cell_balance_relative_error=info["max_cell_balance_relative_error"],
                charge_seconds=info["charge_seconds"], BORIS_seconds_previous_block=previous_seconds,
                BORIS_time_s=actual, BORIS_time_error_s=clock["total_time_error_s"],
                BORIS_block_time_error_s=clock["block_time_error_s"],
                Mx_A_per_m=float(m[..., 0].mean()), My_A_per_m=float(m[..., 1].mean()), Mz_A_per_m=float(m[..., 2].mean()))
            if not np.isfinite(list(row.values())).all() or row["R_ohm"] <= 0:
                raise RuntimeError("Nonfinite diagnostics or nonpositive resistance")
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                r0 = row["R_ohm"]
            writer.writerow(row)
            stream.flush()
            samples += 1
            charge_seconds += row["charge_seconds"]
            response = row["R_ohm"]/r0-1
            response_min = min(response_min, response)
            response_max = max(response_max, response)
            for key, value in (("abs_net_over_I", info["abs_net_over_I"]), ("BORIS_abs_net_over_I", boris_balance),
                    ("cell_balance_relative_error", info["max_cell_balance_relative_error"]),
                    ("abs_BORIS_time_error_s", abs(clock["total_time_error_s"])),
                    ("abs_BORIS_block_time_error_s", abs(clock["block_time_error_s"]))):
                maxima[key] = max(maxima[key], value)
            simulated_ps = step*dt*1e12
            stop = (folder.parent/"STOP_REQUESTED").exists()
            if simulated_ps+1e-7 >= next_checkpoint_ps or step == plan["end"] or stop:
                temporary = folder/"checkpoint_new.bsm"
                ns.savesim(str(temporary))
                replace_file(temporary, folder/"last_checkpoint.bsm")
                atomic_json(folder/"last_checkpoint.json", dict(phase=folder.name, step=step, time_ps=simulated_ps,
                    dt_fs=config["dt_fs"], protocol=vars(protocol), row=row,
                    state_file="last_checkpoint.bsm", note="Recovery state; no automatic mid-phase resume"))
                next_checkpoint_ps = (int(simulated_ps/config["checkpoint_ps"])+1)*config["checkpoint_ps"]
            if on_sample is not None:
                on_sample(row)
            if stop:
                raise StopRequested("STOP_REQUESTED found; CSV flushed and checkpoint saved")
            if step == plan["end"]:
                break
            block = next_block(step, plan)
            ns.editstagestop(0, "iter", block)
            midpoint = float(protocol.voltage((step+block/2)*dt))
            if midpoint != last_voltage:
                adapter.inject(midpoint)
                last_voltage = midpoint
            before = time.perf_counter()
            ns.Run(0)
            previous_seconds = time.perf_counter()-before
            next_time = float(values(ns, "time")[0])
            # Retains the fix for the old ~342 ns failure: 0.1 dt roundoff
            # tolerance, checked cumulatively AND independently for every block.
            clock = check_time_advance(actual, next_time, step+block, block, dt)
            step += block
            actual = next_time
            if ns.disabletransportsolver() != 1:
                raise RuntimeError("Native transport unexpectedly enabled")
    ns.saveovf2("FM", "M", "bin8", str(folder/"final_M.ovf"))
    ns.saveovf2("FM", "Jc", "bin8", str(folder/"final_J.ovf"))
    ns.savesim(str(folder/"final.bsm"))
    np.savez_compressed(folder/"final_transport.npz", potential_reference_V=solver.potential,
        current_density_reference_A_per_m2=solver.cell_j, conductivity_tensor_S_per_m=solver.sigma_tensor,
        shared_face_current_reference_A=solver.face_current, reference_voltage_V=solver.reference_voltage)
    summary = dict(completed=True, duration_ns=step*dt*1e9, samples=samples,
        initial_magnetization_sha256=initial_digest, R0_ohm=r0, response_min=response_min,
        response_max=response_max, final_response=response, elapsed_seconds=time.perf_counter()-start,
        charge_seconds=charge_seconds, maxima=maxima)
    atomic_json(folder/"summary.json", summary)
    return summary


def execute(ns, folder, manifest):
    """Back up one idle session, run all phases, and restore the original session."""
    if ns.isrunning():
        raise RuntimeError("BORIS is already running; nothing was interrupted")
    source = folder/"input_equilibrium.bsm"
    if digest(source) != manifest["source_sha256"]:
        raise RuntimeError("Frozen source equilibrium has changed")
    backup = folder/"live_backup"
    backup.mkdir()
    config = manifest["config"]
    original = None
    captured = False
    completed = False
    state = dict(state="running", phase="initializing", pid=os.getpid(), solver="micromagnum")
    start = time.perf_counter()
    last_status_write = -float("inf")

    def status(**extra):
        nonlocal last_status_write
        state.update(extra, elapsed_seconds=time.perf_counter()-start,
                     updated_UTC=datetime.now(timezone.utc).isoformat())
        # Avoid excessive replacements if a test/small mesh samples very fast.
        if time.perf_counter()-last_status_write >= 1. or any(k in extra for k in
                ("state", "phase", "restored_prejob_state")):
            atomic_json(folder/"job_status.json", state)
            last_status_write = time.perf_counter()

    try:
        ns.savesim(str(backup/"before_job.bsm"))
        original = dict(focus=ns.meshfocus(), time_s=float(values(ns, "time")[0]), cuda=ns.cuda(), currents=[])
        if original["focus"] in ("FM", "Au", "Au_1"):
            original.update(voltage=values(ns, "V")[0], transport_disabled=ns.disabletransportsolver())
            for mesh in ("FM", "Au", "Au_1"):
                ns.saveovf2(mesh, "Jc", "bin8", str(backup/("before_J_"+mesh+".ovf")))
                original["currents"].append(mesh)
        atomic_json(backup/"before_job.json", original)
        captured = True
        expected_digest = None
        for phase in manifest["phases"]:
            name = phase["name"]
            protocol = PulseProtocol(**phase["protocol"])
            status(phase=name, last_time_ns=0., phase_duration_ns=protocol.duration_s*1e9)
            print(f"START {name}: {protocol.duration_s*1e9:g} ns, {protocol.amplitude*1000:g} mV", flush=True)

            def sample(row):
                status(last_time_ns=row["time_s"]*1e9, R_ohm=row["R_ohm"],
                       abs_net_over_I=row["abs_net_over_I"])

            result = run_phase(ns, folder/name, source, protocol, config,
                               expected_initial_digest=expected_digest, on_sample=sample)
            if expected_digest is None:
                expected_digest = result["initial_magnetization_sha256"]
            print(f"COMPLETE {name}: {result['samples']} samples", flush=True)
            if name == "train":
                # Full train remains available even if a later isolated control fails.
                plot_results(folder)
        metrics = plot_results(folder)
        completed = True
        status(state="complete", phase="complete", metrics=metrics)
    except StopRequested as error:
        status(state="stopped", reason=str(error))
        print(str(error), flush=True)
    except BaseException:
        status(state="failed", error=traceback.format_exc())
        raise
    finally:
        try:
            if captured:
                ns.loadsim(str(backup/"before_job.bsm"))
                if original["currents"]:
                    ns.setpotential(original["voltage"])
                    for mesh in original["currents"]:
                        ns.loadovf2curr(mesh, str(backup/("before_J_"+mesh+".ovf")))
                    ns.disabletransportsolver(int(original["transport_disabled"]))
                ns.cuda(int(original["cuda"]))
                after = dict(focus=ns.meshfocus(), time_s=float(values(ns, "time")[0]), cuda=ns.cuda(), running=ns.isrunning())
                restored = (after["focus"] == original["focus"] and after["cuda"] == original["cuda"] and
                            abs(after["time_s"]-original["time_s"]) <= max(1e-15, abs(original["time_s"])*1e-5)
                            and not after["running"])
                atomic_json(backup/"restoration_check.json", dict(passed=restored, before=original, after=after))
                if not restored:
                    raise RuntimeError("Pre-job BORIS restoration check failed")
                status(restored_prejob_state=True)
        except BaseException:
            status(state="failed", restoration_error=traceback.format_exc())
            raise
    if completed:
        print("COMPLETE: " + str(folder), flush=True)


def main(defaults, driver_path):
    driver_path = Path(driver_path).resolve()
    project = driver_path.parent
    parser = argparse.ArgumentParser(description="400 ns Figure 3(b), MicMag2 transport coupled to BORIS")
    parser.add_argument("mode", nargs="?", choices=("run", "plan", "plot", "status"), default="run")
    parser.add_argument("--run-dir", type=Path, help="Existing result folder for plot/status; never connects to BORIS")
    parser.add_argument("--output-dir", type=Path, default=project/"figure3b_results"/"micromagnum")
    parser.add_argument("--source", type=Path, default=project/"equilibrium_400mT.bsm")
    parser.add_argument("--sequence", default=defaults["sequence"])
    for key in ("duration_ns", "frequency_ghz", "voltage", "amr", "dt_fs", "update_ps", "rest_update_ps",
                "checkpoint_ps", "initial_delay_periods", "final_rest_periods", "figure_window_ns"):
        parser.add_argument("--"+key.replace("_", "-"), type=float, default=defaults[key])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument("--no-linear-reference", dest="linear_reference", action="store_false", default=defaults["linear_reference"])
    parser.add_argument("--cross-normalization", choices=("upstream", "tensor_consistent"), default=defaults["cross_normalization"])
    parser.add_argument("--linear-tol", type=float, default=1e-12)
    parser.add_argument("--cuda", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    if args.mode in ("plot", "status"):
        if args.run_dir is None:
            parser.error("plot/status requires --run-dir <existing result folder>")
        if args.mode == "plot":
            print(json.dumps(plot_results(args.run_dir.resolve()), indent=2))
        else:
            print((args.run_dir/"job_status.json").read_text(encoding="utf-8"))
        return
    if args.run_dir is not None:
        parser.error("--run-dir is for plot/status; new runs always use a fresh folder")
    config = {key: value for key, value in vars(args).items() if key not in
              ("mode", "run_dir", "output_dir", "source", "sequence")}
    try:
        plan = build_plan(config, args.sequence)
    except ValueError as error:
        parser.error(str(error))
    if args.mode == "plan":
        print(json.dumps(dict(output_root=str(args.output_dir.resolve()), source=str(args.source.resolve()),
                              config=config, **plan), indent=2))
        return
    if not args.source.is_file():
        parser.error("Source equilibrium file was not found")
    # Refuse a busy BORIS before writing a new run folder or changing live state.
    ns = connect()
    if ns.isrunning():
        raise RuntimeError("BORIS is already running; nothing was interrupted")
    folder = args.output_dir.resolve()/("Fig3b_micromagnum_"+stamp())
    folder.mkdir(parents=True)
    frozen = folder/"input_equilibrium.bsm"
    shutil.copy2(args.source, frozen)
    snapshot = folder/"source_snapshot"
    snapshot.mkdir()
    code_paths = [driver_path]+[project/name for name in DEPENDENCIES]
    for path in code_paths:
        shutil.copy2(path, snapshot/path.name)
    manifest = dict(tag=folder.name, solver="micromagnum", config=config, **plan,
        source=str(args.source.resolve()), source_sha256=digest(frozen),
        created_UTC=datetime.now(timezone.utc).isoformat(), code_sha256={p.name:digest(p) for p in code_paths},
        random_generator="numpy.PCG64; independent equiprobable S/Q" if args.sequence is None else "explicit sequence override",
        random_seed=args.seed if args.sequence is None else None, upstream_commit=UPSTREAM_COMMIT,
        transport_note="Python/SciPy port of the public MicMag2 CurrentPath stencil; same upstream mode as Figure 3(a)",
        magnetic_solver="BORIS LLG-STT/RK4, 400 mT perpendicular bias",
        electrode_convention="Top Au cell-centre potentials; no half-cell resistance",
        linear_reconstruction_scope="First figure_window_ns only; measured isolated responses, no fitted amplitude",
        checkpoint_policy="Latest state per phase replaced every checkpoint_ps; no automatic mid-phase resume")
    atomic_json(folder/"experiment.json", manifest)
    protocol = PulseProtocol(**plan["protocol"])
    with (folder/"pulse_sequence.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pulse_index", "type", "start_ns", "end_ns", "present_Q", "latent_Q", "past_Q"])
        for i, code in enumerate(protocol.sequence):
            writer.writerow([i, code, (protocol.initial_delay_periods+i)*protocol.period_s*1e9,
                (protocol.initial_delay_periods+i+1)*protocol.period_s*1e9, int(code=="Q"),
                int(protocol.sequence[i-1]=="Q") if i >= 1 else "", int(protocol.sequence[i-2]=="Q") if i >= 2 else ""])
    print("Run folder: " + str(folder), flush=True)
    execute(ns, folder, manifest)
