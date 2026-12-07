"""Shared 400 ns random pulse-train experiment and Figure 3(b) excerpt.

The two public drivers differ only in AMR_SOLVER. No BORIS connection or file
write is made on import. The train is run first; long isolated sine/square
responses are measured afterward for the linear-reconstruction curve.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
PUBLISHED_EXAMPLE_SEQUENCE = "SSQQSSQQSQQSSQSQSQ"


class StopRequested(Exception):
    """Raised at a completed coupling sample after a checkpoint is saved."""


def random_sequence(duration_ns, frequency_ghz, seed):
    """Independent equiprobable S/Q pulses; PCG64 seed is saved with the run."""
    if not np.isfinite([duration_ns, frequency_ghz]).all() or min(duration_ns, frequency_ghz) <= 0:
        raise ValueError("Random train duration and frequency must be finite and positive")
    count = duration_ns * frequency_ghz
    if not np.isclose(count, round(count), rtol=0, atol=1e-9):
        raise ValueError("Duration must contain a whole number of pulse periods")
    rng = np.random.Generator(np.random.PCG64(seed))
    return "".join(np.array(["S", "Q"])[rng.integers(0, 2, int(round(count)))])


def write_pattern_dataset(run_dir, manifest, train):
    """Export time-trace samples and present/latent/past labels for later RC."""
    protocol = PulseProtocol(**manifest["protocol"])
    r0 = train["R_ohm"][0]
    with (Path(run_dir)/"pattern_recognition_samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_ns", "pulse_index", "time_in_pulse_ns", "pulse_type",
                         "present_Q", "latent_Q", "past_Q", "R_ohm", "R_over_R0_minus_1", "voltage_V"])
        for time_s, resistance, voltage in zip(train["time_s"], train["R_ohm"], train["V_V"]):
            phase = round(float(time_s)/protocol.period_s, 12)-protocol.initial_delay_periods
            if phase < 0 or phase >= len(protocol.sequence):
                continue
            index = int(np.floor(phase))
            labels = [int(protocol.sequence[index-lag]=="Q") if index >= lag else "" for lag in (0,1,2)]
            writer.writerow([time_s*1e9,index,(phase-index)*protocol.period_s*1e9,protocol.sequence[index],
                             *labels,resistance,resistance/r0-1,voltage])


def plot_overview(run_dir, manifest, train):
    """Full recorded trace; the yellow reference is reserved for the excerpt."""
    import matplotlib.pyplot as plt
    protocol = PulseProtocol(**manifest["protocol"])
    fig, ax = plt.subplots(figsize=(15,5), constrained_layout=True)
    other = ax.twinx()
    ax.plot(train["time_s"]*1e9, train["R_ohm"]/train["R_ohm"][0]-1, color="red", lw=.6)
    other.plot(train["time_s"]*1e9, train["V_V"]*1e3, color="blue", lw=.35, alpha=.2)
    ax.set(xlabel="Time (ns)", ylabel=r"Resistance $R/R_0-1$", xlim=(0,protocol.duration_s*1e9))
    other.set_ylabel("Voltage (mV)", color="blue")
    other.set_ylim(-1.15*max(abs(protocol.amplitude)*1e3,1),1.15*max(abs(protocol.amplitude)*1e3,1))
    ax.set_title(f"Full random pulse train: {manifest['solver']} AMR; {len(protocol.sequence)} pulses")
    ax.grid(alpha=.18)
    fig.savefig(Path(run_dir)/"full_pulse_train.png", dpi=200)
    fig.savefig(Path(run_dir)/"full_pulse_train.svg")
    plt.close(fig)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True)
class PulseProtocol:
    """S=sine, Q=bipolar square; times are in periods, voltages in V."""
    sequence: str
    frequency_ghz: float
    amplitude: float
    initial_delay_periods: float = 0.25
    final_rest_periods: float = 1.0

    def __post_init__(self):
        if not self.sequence or set(self.sequence) - {"S", "Q"}:
            raise ValueError("sequence must be a nonempty string of S and Q")
        if not np.isfinite([self.frequency_ghz, self.amplitude, self.initial_delay_periods, self.final_rest_periods]).all():
            raise ValueError("Protocol parameters must be finite")
        if self.frequency_ghz <= 0 or self.initial_delay_periods < 0 or self.final_rest_periods < 0:
            raise ValueError("Invalid frequency or rest duration")

    @property
    def period_s(self):
        return 1e-9 / self.frequency_ghz

    @property
    def duration_s(self):
        return (self.initial_delay_periods + len(self.sequence) + self.final_rest_periods) * self.period_s

    def voltage(self, time_s):
        phase = round(float(time_s) / self.period_s, 12) - self.initial_delay_periods
        if phase < 0 or phase >= len(self.sequence):
            return 0.0
        pulse = int(np.floor(phase))
        local = phase - pulse
        if self.sequence[pulse] == "S":
            return self.amplitude * np.sin(2 * np.pi * local)
        return self.amplitude if local < .5 else -self.amplitude

    def boundaries(self):
        # Include every half-period and the exact rest transitions.
        phases = {0.0, self.initial_delay_periods, self.duration_s / self.period_s}
        for index in range(2 * len(self.sequence) + 1):
            phases.add(self.initial_delay_periods + index / 2)
        return sorted(phase * self.period_s for phase in phases)

    def rests(self):
        start = self.initial_delay_periods * self.period_s
        stop = (self.initial_delay_periods + len(self.sequence)) * self.period_s
        return [(a, b) for a, b in [(0., start), (stop, self.duration_s)] if b > a]

    def validate_steps(self, dt_s):
        if not np.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("Magnetic dt must be positive and finite")
        for value in self.boundaries():
            steps = value / dt_s
            if not np.isclose(steps, round(steps), rtol=1e-11, atol=1e-8):
                raise ValueError("Protocol boundaries must align with magnetic dt; adjust frequency or dt")


def table(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {name: np.array([float(row[name]) for row in rows]) for name in rows[0]}


def plot_figure3b(run_dir, *, partial=False):
    """Plot raw train response and, if available, measured isolated superposition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    tag = manifest["tag"]
    train = table(run_dir / "train" / (tag + "_coupled.csv"))
    protocol = PulseProtocol(**manifest["protocol"])
    window_s = min(manifest.get("figure_window_ns", protocol.duration_s*1e9)*1e-9, protocol.duration_s)
    mask = train["time_s"] <= window_s+1e-20
    t = train["time_s"][mask]
    r0 = train["R_ohm"][0]
    response = train["R_ohm"][mask] / r0 - 1
    plot_overview(run_dir, manifest, train)
    write_pattern_dataset(run_dir, manifest, train)
    linear = None
    references = {}
    for code, name in [("S", "sine"), ("Q", "square")]:
        path = run_dir / ("isolated_" + name) / (tag + "_" + name + "_coupled.csv")
        # Only completed references may contribute to the yellow curve.
        complete = path.with_name(path.name.replace("_coupled.csv", "_coupled_summary.json"))
        if not path.exists() or not complete.exists():
            break
        data = table(path)
        references[code] = data
    if len(references) == 2:
        linear = np.zeros_like(t)
        for index, code in enumerate(protocol.sequence):
            lag = t - (protocol.initial_delay_periods + index) * protocol.period_s
            reference = references[code]
            if np.max(lag) > reference["time_s"][-1] + 1e-18:
                raise RuntimeError("Isolated pulse response does not cover the reconstruction lag")
            # Remove each control's own numerical initial offset; use the train R0.
            kernel = (reference["R_ohm"] - reference["R_ohm"][0]) / r0
            linear += np.interp(np.minimum(lag, reference["time_s"][-1]), reference["time_s"], kernel, left=0., right=0.)
        with (run_dir / "linear_reconstruction.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_ns", "physical_R_over_R0_minus_1", "linear_R_over_R0_minus_1", "voltage_mV"])
            writer.writerows(zip(t * 1e9, response, linear, train["V_V"][mask] * 1e3))
    dense_t = np.linspace(0, window_s, max(2001, int(np.ceil(window_s/protocol.period_s)) * 300))
    # Duplicate discontinuity times for an accurate square/rest outline.
    for index, code in enumerate(protocol.sequence):
        if code == "Q":
            onset = (protocol.initial_delay_periods + index) * protocol.period_s
            dense_t = np.r_[dense_t, onset, onset + .5 * protocol.period_s, onset + protocol.period_s]
    dense_t = dense_t[(dense_t >= 0) & (dense_t <= window_s)]
    dense_t.sort()
    dense_v = np.array([protocol.voltage(value) for value in dense_t])
    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    other = ax.twinx()
    ax.plot(t * 1e9, response, color="red", lw=1.2, label="Physical response")
    if linear is not None:
        ax.plot(t * 1e9, linear, color="#b7ad00", lw=1.2, label="Linear reconstruction")
    other.plot(dense_t * 1e9, dense_v * 1e3, color="blue", ls=":", lw=.9, alpha=.65)
    ax.set(xlabel="Time (ns)", ylabel=r"Resistance $R/R_0-1$", xlim=(0, window_s * 1e9))
    response_limit = max(float(np.max(abs(response))), float(np.max(abs(linear))) if linear is not None else 0., 1e-6) * 1.15
    ax.set_ylim(-response_limit, response_limit)
    other.set_ylabel("Voltage (mV)", color="blue")
    other.tick_params(axis="y", labelcolor="blue")
    other.set_ylim(-1.15 * max(abs(protocol.amplitude) * 1e3, 1), 1.15 * max(abs(protocol.amplitude) * 1e3, 1))
    ax.axhline(0, color="black", lw=.5, alpha=.4)
    ax.grid(alpha=.18)
    ax.legend(loc="best")
    state = "partial" if partial else ("with measured isolated-pulse reconstruction" if linear is not None else "isolated references pending")
    ax.set_title(f"Figure 3(b) excerpt: {manifest['solver']} AMR, {protocol.frequency_ghz:g} GHz; {state}")
    fig.savefig(run_dir / "figure3b.png", dpi=200)
    fig.savefig(run_dir / "figure3b.svg")
    plt.close(fig)
    metrics = {
        "solver": manifest["solver"], "R0_ohm": float(r0), "train_samples": len(train["time_s"]), "excerpt_samples": len(t),
        "last_train_time_ns": float(train["time_s"][-1] * 1e9), "figure_window_ns": window_s*1e9, "linear_reconstruction_available": linear is not None,
        "max_abs_response": float(np.max(abs(response))), "excerpt_final_response": float(response[-1]), "final_response": float(train["R_ohm"][-1]/r0-1),
        "normalization": "Initial train resistance; no amplitude fitting or detrending",
        "sequence": protocol.sequence,
    }
    if linear is not None:
        metrics["max_abs_physical_minus_linear"] = float(np.max(abs(response-linear)))
        metrics["kernel_tail_policy"] = "Measured full lag coverage for the plotted excerpt; no assumed zero tail"
    atomic_json(run_dir / "figure3b_metrics.json", metrics)
    return metrics


def _capture_live(ns, folder):
    from boris_transport import values
    folder.mkdir(exist_ok=True)
    ns.savesim(str(folder / "before_job.bsm"))
    metadata = {"V": values(ns, "V")[0], "I": values(ns, "I"), "time": values(ns, "time")[0], "disabled": ns.disabletransportsolver()}
    for mesh in ("FM", "Au", "Au_1"):
        ns.saveovf2(mesh, "Jc", "bin8", str(folder / ("before_J_" + mesh + ".ovf")))
    ns.saveovf2("FM", "M", "bin8", str(folder / "before_M.ovf"))
    atomic_json(folder / "before_job.json", metadata)
    return metadata


def _restore_live(ns, folder, metadata):
    ns.loadsim(str(folder / "before_job.bsm"))
    ns.setpotential(metadata["V"])
    for mesh in ("FM", "Au", "Au_1"):
        ns.loadovf2curr(mesh, str(folder / ("before_J_" + mesh + ".ovf")))
    ns.disabletransportsolver(int(metadata["disabled"]))


def main(model, defaults, driver_path):
    """CLI entry point shared by the two otherwise identical driver files."""
    if model not in ("scalar", "tensor"):
        raise ValueError("Unknown AMR solver")
    parser = argparse.ArgumentParser(description="Figure 3(b): identical pulse train, selected conservative AMR solver")
    parser.add_argument("mode", nargs="?", choices=["run", "plot", "status"], default="run")
    parser.add_argument("--tag", default="Fig3b_" + time.strftime("%Y%m%d_%H%M%SZ", time.gmtime()))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figure3b_results" / model)
    parser.add_argument("--source", type=Path, default=ROOT / "equilibrium_400mT.bsm")
    parser.add_argument("--sequence", default=defaults.get("sequence"), help="Explicit S/Q override; otherwise generate a seeded random train")
    parser.add_argument("--duration-ns", type=float, default=defaults["duration_ns"], help="Driven random-train duration, excluding initial/final rest")
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument("--figure-window-ns", type=float, default=defaults["figure_window_ns"])
    parser.add_argument("--checkpoint-ps", type=float, default=defaults["checkpoint_ps"])
    parser.add_argument("--frequency-ghz", type=float, default=defaults["frequency_ghz"])
    parser.add_argument("--voltage", type=float, default=defaults["voltage"])
    parser.add_argument("--amr", type=float, nargs=1, default=[defaults["amr"]])
    parser.add_argument("--dt-fs", type=float, default=defaults["dt_fs"])
    parser.add_argument("--update-ps", type=float, default=defaults["update_ps"])
    parser.add_argument("--rest-update-ps", type=float, default=defaults["rest_update_ps"])
    parser.add_argument("--initial-delay-periods", type=float, default=defaults["initial_delay_periods"])
    parser.add_argument("--final-rest-periods", type=float, default=defaults["final_rest_periods"])
    parser.add_argument("--no-linear-reference", dest="linear_reference", action="store_false", default=True)
    parser.add_argument("--restore-state", dest="keep_final_state", action="store_false", default=True)
    parser.add_argument("--cuda", type=int, choices=[0,1], default=1)
    args = parser.parse_args()
    if not args.tag or Path(args.tag).name != args.tag or any(c in args.tag for c in "/\\:") or args.tag in (".", ".."):
        parser.error("Use a simple name for --tag")
    run_dir = args.output_dir.resolve() / args.tag
    if args.mode == "plot":
        print(json.dumps(plot_figure3b(run_dir), indent=2))
        return
    if args.mode == "status":
        print((run_dir / "job_status.json").read_text(encoding="utf-8"))
        return
    if not np.isfinite([args.figure_window_ns,args.checkpoint_ps]).all() or min(args.figure_window_ns,args.checkpoint_ps) <= 0:
        parser.error("Figure window and checkpoint interval must be positive and finite")
    try:
        sequence = args.sequence.upper() if args.sequence is not None else random_sequence(args.duration_ns,args.frequency_ghz,args.seed)
        protocol = PulseProtocol(sequence,args.frequency_ghz,args.voltage,args.initial_delay_periods,args.final_rest_periods)
    except ValueError as error:
        parser.error(str(error))
    protocol.validate_steps(args.dt_fs * 1e-15)
    if min(args.dt_fs, args.update_ps, args.rest_update_ps) <= 0 or not np.isfinite([args.dt_fs,args.update_ps,args.rest_update_ps]).all():
        parser.error("Time steps must be finite and positive")
    if not args.source.is_file():
        parser.error("Source equilibrium file was not found")
    if run_dir.exists() and any(run_dir.iterdir()):
        parser.error("Output folder is not empty; choose a new --tag")
    run_dir.mkdir(parents=True, exist_ok=True)
    # Freeze the source for a job that may run for hours.
    import shutil
    shutil.copy2(args.source, run_dir / "input_equilibrium.bsm")
    source_sha = hashlib.sha256((run_dir / "input_equilibrium.bsm").read_bytes()).hexdigest()
    figure_window_ns = min(args.figure_window_ns,protocol.duration_s*1e9)
    # Only the short Figure 3(b) excerpt needs measured isolated kernels. The
    # complete 400 ns dataset is saved independently and is never repeated.
    reference_periods = max(1,int(np.ceil(figure_window_ns*1e-9/protocol.period_s-protocol.initial_delay_periods-1e-10)))
    manifest = {
        "tag": args.tag, "solver": model, "pid": os.getpid(), "created_UTC": datetime.now(timezone.utc).isoformat(),
        "source": str(args.source.resolve()), "source_sha256": source_sha, "settings": vars(args),
        "protocol": {key:getattr(protocol,key) for key in ("sequence","frequency_ghz","amplitude","initial_delay_periods","final_rest_periods")},
        "train_duration_ns": protocol.duration_s*1e9,
        "driven_duration_ns": len(protocol.sequence)*protocol.period_s*1e9,
        "pulse_count": len(protocol.sequence), "figure_window_ns": figure_window_ns,
        "random_generator": "numpy.PCG64; independent equiprobable S/Q" if args.sequence is None else "explicit sequence override",
        "random_seed": args.seed if args.sequence is None else None,
        "sequence_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
        "total_simulated_duration_ns": (protocol.duration_s+2*reference_periods*protocol.period_s*args.linear_reference)*1e9,
        "linear_reconstruction_scope": "Only the short figure excerpt, not the complete 400 ns dataset",
        "isolated_reference_duration_ns_each": reference_periods*protocol.period_s*1e9 if args.linear_reference else 0,
        "paper_protocol_note": "Section IV specifies a 400 ns random pulse train for pattern recognition. Figure 3(b) illustrates a short trace. The authors' numerical random sequence and seed are unavailable; this run uses its saved reproducible sequence. The quarter-period initial delay is retained from the plotted example.",
        "driver_sha256": hashlib.sha256(Path(driver_path).read_bytes()).hexdigest(),
        "workflow_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    atomic_json(run_dir / "experiment.json", manifest)
    with (run_dir / "pulse_sequence.csv").open("w", newline="", encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(["pulse_index","type","start_ns","end_ns","present_Q","latent_Q","past_Q"])
        for index, kind in enumerate(protocol.sequence):
            writer.writerow([index,kind,(protocol.initial_delay_periods+index)*protocol.period_s*1e9,(protocol.initial_delay_periods+index+1)*protocol.period_s*1e9,int(kind=="Q"),int(protocol.sequence[index-1]=="Q") if index>=1 else "",int(protocol.sequence[index-2]=="Q") if index>=2 else ""])
    from boris_transport import connect, run_coupled_experiment, load_coupled_result
    from figure3a_analysis import coupled_plot
    from transport_solver import CoupledTransport
    from tensor_transport_solver import TensorAMRTransport
    ns = connect()
    if ns.isrunning():
        raise RuntimeError("BORIS is already running; no simulation was interrupted")
    original = _capture_live(ns, run_dir / "live_backup")
    completed = False
    start = time.perf_counter()
    phase_name = "initializing"

    def status(**extra):
        value={"state":"running","phase":phase_name,"solver":model,"pid":os.getpid(),"elapsed_seconds":time.perf_counter()-start,"updated_UTC":datetime.now(timezone.utc).isoformat(),**extra}
        atomic_json(run_dir / "job_status.json", value)

    try:
        solver = TensorAMRTransport(amr=args.amr[0], sigma_perp=5e6) if model=="tensor" else CoupledTransport(amr=args.amr[0],cold_start=True)
        phases=[("train",protocol,args.tag)]
        if args.linear_reference:
            phases += [("isolated_sine",PulseProtocol("S",args.frequency_ghz,args.voltage,0,reference_periods-1),args.tag+"_sine"),
                       ("isolated_square",PulseProtocol("Q",args.frequency_ghz,args.voltage,0,reference_periods-1),args.tag+"_square")]
        for phase_name, schedule, phase_tag in phases:
            schedule.validate_steps(args.dt_fs*1e-15)
            phase_dir=run_dir/phase_name
            from argparse import Namespace
            phase_args=Namespace(**vars(args))
            phase_args.tag=phase_tag
            phase_args.source=run_dir/"input_equilibrium.bsm"
            phase_args.duration=schedule.duration_s*1e12
            phase_args.drive="pulse_train"
            phase_args.grid=None
            phase_args.charge_tol=1e-6
            phase_args.cold_start=True
            phase_args.keep_final_state=True
            phase_args.save_state=True
            phase_args.reference_tag=None
            phase_args.initial_m=None
            status(last_time_ps=0.,phase_duration_ps=phase_args.duration)

            next_checkpoint_ps = args.checkpoint_ps

            def sample(row):
                nonlocal next_checkpoint_ps
                simulated_ps = row["time_s"]*1e12
                stop_requested = (run_dir/"STOP_REQUESTED").exists()
                if simulated_ps+1e-7 >= next_checkpoint_ps or stop_requested or simulated_ps+1e-7 >= phase_args.duration:
                    temporary = phase_dir/"checkpoint_new.bsm"
                    ns.savesim(str(temporary))
                    temporary.replace(phase_dir/"last_checkpoint.bsm")
                    atomic_json(phase_dir/"last_checkpoint.json", {"phase":phase_name,"time_ps":simulated_ps,
                                "state_file":"last_checkpoint.bsm","csv_file":phase_tag+"_coupled.csv",
                                "sequence_sha256":manifest["sequence_sha256"],"row":row})
                    next_checkpoint_ps = (int(simulated_ps/args.checkpoint_ps)+1)*args.checkpoint_ps
                status(last_time_ps=simulated_ps,phase_duration_ps=phase_args.duration,R_ohm=row["R_ohm"],abs_net_over_I=row["abs_net_over_I"])
                if stop_requested:
                    raise StopRequested("STOP_REQUESTED found; latest state saved at a completed coupling sample")

            run_coupled_experiment(ns,phase_args,project_dir=ROOT,output_dir=phase_dir,
                                   voltage_function=schedule.voltage,solver=solver,transport_model=model,
                                   driver_path=driver_path,block_boundaries_s=schedule.boundaries(),
                                   rest_intervals_s=schedule.rests(),on_sample=sample,
                                   extra_metadata={"experiment":"figure3b","phase":phase_name,"sequence":schedule.sequence,"source_sha256":source_sha})
            coupled_plot(phase_args,output_dir=phase_dir)
            if phase_name=="train":
                plot_figure3b(run_dir)
        metrics=plot_figure3b(run_dir)
        # Reference controls finish on their own states; leave the TRAIN visible.
        from argparse import Namespace
        load_coupled_result(ns,Namespace(tag=args.tag,source=None),output_dir=run_dir/"train")
        status(state="complete",phase="complete",metrics=metrics)
        completed=True
        print(json.dumps({"completed":str(run_dir),"metrics":metrics}),flush=True)
    except StopRequested as error:
        status(state="stopped",reason=str(error),checkpoint=str(run_dir/phase_name/"last_checkpoint.bsm"))
        print(str(error),flush=True)
    except BaseException:
        status(state="failed",error=traceback.format_exc())
        raise
    finally:
        if not completed or not args.keep_final_state:
            _restore_live(ns,run_dir/"live_backup",original)

