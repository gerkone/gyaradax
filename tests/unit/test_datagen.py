"""gyaradax datagen: configs on the local GPUs, one run each, finished runs skipped."""

import os
import subprocess

import pytest

from gyaradax import datagen


class _Proc:
    def __init__(self, cmd, **kw):
        self.cmd = cmd

    def poll(self):
        return 0


def test_configs_run_one_per_gpu_and_finished_runs_are_skipped(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: calls.append(cmd) or _Proc(cmd))
    a, b, c = "av9_00000", "av9_00001", "av9_00002"
    configs = []
    for name in (a, b, c):
        path = tmp_path / f"{name}.yaml"
        path.write_text("run: {}\n")
        configs.append(str(path))
    out = tmp_path / "out"
    (out / c).mkdir(parents=True)
    (out / c / datagen.EXIT_FILE).write_text("0\n")
    (out / b).mkdir()
    (out / b / "config.yaml").write_text("run: {}\n")
    argv = [*configs, "--out", str(out), "--gpus", "0,1", "--dataset", str(tmp_path / "data"), "--poll", "0"]
    assert datagen.main(argv) == 0
    by_name = {os.path.basename(c[c.index("--device") - 1].removesuffix(".yaml")): c for c in calls}
    assert sorted(by_name) == [a, b]
    # a starts from its config into its run directory and trajectory; b continues its run directory
    assert by_name[a][4] == configs[0] and by_name[a][by_name[a].index("--dataset-name") + 1] == a
    assert by_name[b][4] == str(out / b) and "--dataset" not in by_name[b]
    assert {c[c.index("--device") + 1] for c in calls} <= {"0", "1"}
    # every run leaves its exit code; a finished run is skipped next time
    assert (out / a / datagen.EXIT_FILE).read_text() == "0\n"


def test_trajectory_names_are_run_ids_of_their_mode(tmp_path):
    kinetic, adiabatic = tmp_path / "kv9_00000.yaml", tmp_path / "kv9_00001.yaml"
    kinetic.write_text("grid:\n  adiabatic_electrons: false\n")
    adiabatic.write_text("grid:\n  adiabatic_electrons: true\n")
    assert datagen.run_id_problem("kv9_00000", str(kinetic)) is None
    assert "starts with a" in datagen.run_id_problem("kv9_00001", str(adiabatic))
    assert "not a run id" in datagen.run_id_problem("kv9_000", str(kinetic))
    with pytest.raises(SystemExit):
        datagen.main([str(kinetic), str(adiabatic), "--out", str(tmp_path / "out"), "--gpus", "0",
                      "--dataset", str(tmp_path / "data")])


def test_runs_take_aligned_gpu_blocks_from_their_sharding(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: calls.append(cmd) or _Proc(cmd))
    sizes = {"one": None, "two": "n_gpus: 2", "quad": "n_gpus_sp: 2\n  n_gpus_mu: 2"}
    configs = []
    for name, shard in sizes.items():
        path = tmp_path / f"{name}.yaml"
        path.write_text("run: {}\n" + (f"sharding:\n  {shard}\n" if shard else ""))
        configs.append(str(path))
    assert datagen.main([*configs, "--out", str(tmp_path / "out"), "--gpus", "0,1,2,3,4,5,6,7", "--poll", "0"]) == 0
    where = {}
    for cmd in calls:
        name = os.path.basename(cmd[4]).removesuffix(".yaml")
        where[name] = cmd[cmd.index("--device") + 1] if "--device" in cmd else cmd[cmd.index("--device-list") + 1]
    # one GPU for "one"; "two" gets the first free aligned pair, "quad" the first free aligned quad
    assert where == {"one": "0", "two": "2,3", "quad": "4,5,6,7"}


def test_a_run_wider_than_the_pool_is_refused(tmp_path):
    path = tmp_path / "wide.yaml"
    path.write_text("sharding:\n  n_gpus: 4\n")
    with pytest.raises(SystemExit):
        datagen.main([str(path), "--out", str(tmp_path / "out"), "--gpus", "0,1", "--poll", "0"])


def test_one_gpu_runs_share_a_gpu_up_to_per_gpu(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: calls.append(cmd) or _Running(cmd))
    configs = []
    for name in ("a", "b", "c", "d", "e"):
        path = tmp_path / f"{name}.yaml"
        path.write_text("run: {}\n")
        configs.append(str(path))
    monkeypatch.setattr(datagen.time, "sleep", lambda s: (_ for _ in ()).throw(StopIteration))
    with pytest.raises(StopIteration):
        datagen.main([*configs, "--out", str(tmp_path / "out"), "--gpus", "0,1", "--per-gpu", "2", "--poll", "0"])
    # four runs start at once, two per GPU; the fifth waits
    assert [cmd[cmd.index("--device") + 1] for cmd in calls] == ["0", "0", "1", "1"]


class _Running(_Proc):
    def poll(self):
        return None


def _fake_slurm(tmp_path, monkeypatch, queued=()):
    # sbatch records its arguments and answers job ids 100, 101, ...; squeue knows the queued ids
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text(
        f'#!/bin/bash\necho "$@" >> {tmp_path}/sbatch.calls\n'
        f'echo $((100 + $(wc -l < {tmp_path}/sbatch.calls) - 1))\n'
    )
    (bin_dir / "squeue").write_text(
        "#!/bin/bash\n" + "".join(f'[ "$3" = {j} ] && echo RUNNING\n' for j in queued) + "exit 0\n"
    )
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    return tmp_path / "sbatch.calls"


def test_without_gpus_each_unfinished_config_becomes_a_slurm_job(tmp_path, monkeypatch):
    calls = _fake_slurm(tmp_path, monkeypatch, queued=("7",))
    configs = []
    for name, extra in (("a", ""), ("b", ""), ("c", ""), ("two", "sharding:\n  n_gpus: 2\n")):
        path = tmp_path / f"{name}.yaml"
        path.write_text("run: {}\n" + extra)
        configs.append(str(path))
    out = tmp_path / "out"
    (out / "b").mkdir(parents=True)
    (out / "b" / datagen.EXIT_FILE).write_text("0\n")
    (out / "c.job").write_text("7\n")
    argv = [*configs, "--out", str(out), "--sbatch", "-p gpu --time 24:00:00", "--args", "--backend cuda"]
    assert datagen.main(argv) == 0
    lines = calls.read_text().splitlines()
    # b finished, c still queued; a and two submitted with their GPU count and the extra arguments
    assert [line.split("--job-name ")[1].split()[0] for line in lines] == ["a", "two"]
    assert "--gres gpu:1" in lines[0] and "--gres gpu:2" in lines[1] and "-p gpu --time 24:00:00" in lines[0]
    assert (out / "a.job").read_text() == "100\n" and (out / "two.job").read_text() == "101\n"
    script = (out / "a.sbatch").read_text()
    assert "--device" not in script and "--backend cuda" in script and "--dataset-name" not in script


def test_a_slurm_job_stopped_before_its_time_limit_resumes_in_a_new_job(tmp_path, monkeypatch):
    import signal
    import sys
    import time

    calls = _fake_slurm(tmp_path, monkeypatch)
    # a stand-in for gyaradax run: writes its run directory, exits 75 on SIGTERM
    fake = tmp_path / "fake_run.py"
    fake.write_text(
        "import os, signal, sys, time\n"
        "os.makedirs(sys.argv[1], exist_ok=True)\n"
        "open(os.path.join(sys.argv[1], 'config.yaml'), 'w').write('run: {}\\n')\n"
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(75))\n"
        "open(os.path.join(sys.argv[1], 'up'), 'w').close()\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(datagen, "_command", lambda config, run_dir, devices, args, resume=None: [sys.executable, str(fake), run_dir, "resume" if resume else "start"])
    out = tmp_path / "out"
    for name in ("late", "cancelled"):
        (tmp_path / f"{name}.yaml").write_text("run: {}\n")
    assert datagen.main([str(tmp_path / "late.yaml"), str(tmp_path / "cancelled.yaml"), "--out", str(out)]) == 0
    assert "resume" in (out / "late.sbatch").read_text()
    for name, sig in (("late", signal.SIGUSR1), ("cancelled", signal.SIGTERM)):
        job = subprocess.Popen(["bash", str(out / f"{name}.sbatch")])
        for _ in range(200):
            if (out / name / "up").exists():
                break
            time.sleep(0.05)
        job.send_signal(sig)
        assert job.wait(timeout=30) == 75
        assert (out / name / datagen.EXIT_FILE).read_text() == "75\n"
    # the time-limit signal submits the run again; a plain SIGTERM (scancel -b) does not
    assert len(calls.read_text().splitlines()) == 3
    assert (out / "late.job").read_text() == "102\n" and (out / "cancelled.job").read_text() == "101\n"
