"""The plan of scripts/run_vi.py: nothing is run here."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LAST = ("export", "speed", "systems", "evaluate")


@pytest.fixture()
def runner(monkeypatch):
    spec = importlib.util.spec_from_file_location("run_vi", ROOT / "scripts" / "run_vi.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("PIPER_PYTHON", raising=False)
    return module


@pytest.fixture()
def ran(runner, monkeypatch):
    """The steps that were started; ``ran.codes`` gives the exit code of some of them."""

    class Ran(list):
        def __init__(self):
            super().__init__()
            self.codes = {}

    steps = Ran()

    def run_step(name, commands, work):
        steps.append(name)
        return steps.codes.get(name, 0)

    monkeypatch.setattr(runner, "run_step", run_step)
    return steps


def option(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


@pytest.mark.parametrize("ckpt", [None, Path("some/e2e_step30000.pt")])
def test_the_evaluation_gets_the_weights_that_were_exported(runner, ckpt):
    steps = runner.plan(Path("w"), [], [], ckpt)
    [export], [evaluate] = steps["export"], steps["evaluate"]
    latest = Path("w/train/e2e/checkpoints/e2e_latest.pt")
    assert Path(option(export, "--ckpt")) == (ckpt or latest)
    # training.export_onnx saves the weights it exports as <out-dir>/<prefix>.pt.
    saved = Path(option(export, "--out-dir")) / f"{option(export, '--prefix')}.pt"
    assert Path(option(evaluate, "--ckpt")) == saved
    assert option(evaluate, "--onnx-dir") == option(export, "--out-dir")
    others = [c for name, cmds in steps.items() if name != "export" for c in cmds]
    assert ckpt is None or str(ckpt) not in [arg for command in others for arg in command]


def test_the_exporter_saves_what_the_evaluation_reads():
    source = (ROOT / "training" / "export_onnx.py").read_text(encoding="utf-8")
    assert 'torch.save(release, out_dir / f"{args.prefix}.pt")' in source


def test_order_and_arguments_of_the_last_steps(runner):
    steps = runner.plan(Path("w"), [], [], piper="env/python.exe", eval_args=["--limit", "3"])
    assert tuple(steps)[-5:] == ("e2e", *LAST)
    [speed], [audio, score] = steps["speed"], steps["systems"]
    assert "--speed" in speed and "--speed" not in audio
    assert option(speed, "--onnx-dir") == option(steps["export"][0], "--out-dir")
    assert option(speed, "--piper-python") == option(audio, "--piper-python") == "env/python.exe"
    assert option(score, "--steps") == "others"
    assert option(score, "--cache") == option(steps["evaluate"][0], "--cache")
    assert option(score, "--limit") == option(steps["evaluate"][0], "--limit") == "3"
    assert "loss.pt" not in " ".join(arg for name in LAST for c in steps[name] for arg in c)


def test_piper_comes_from_the_environment_or_is_left_out(runner, ran, monkeypatch):
    assert not any("--piper-python" in c for c in runner.plan(Path("w"), [], [])["systems"])
    plans = []
    plan = runner.plan
    monkeypatch.setattr(runner, "plan", lambda *a: plans.append(plan(*a)) or plans[-1])
    monkeypatch.setenv("PIPER_PYTHON", "piper/python.exe")
    assert runner.main(["--steps", "speed"]) == 0
    assert option(plans[0]["speed"][0], "--piper-python") == "piper/python.exe"


def test_a_failure_of_an_optional_step_does_not_stop_the_evaluation(runner, ran, tmp_path):
    ran.codes = {"speed": 1}
    assert runner.main(["--work", str(tmp_path), "--steps", *LAST]) == 1
    assert ran == list(LAST)


def test_a_failed_export_stops_everything_after_it(runner, ran, tmp_path):
    ran.codes = {"export": 2}
    assert runner.main(["--work", str(tmp_path), "--steps", *LAST]) == 2
    assert ran == ["export"]


def test_ckpt_is_refused_when_nothing_is_exported(runner, ran, tmp_path):
    ckpt = tmp_path / "a.pt"
    ckpt.write_bytes(b"")
    command = ["--work", str(tmp_path), "--ckpt", str(ckpt)]
    with pytest.raises(SystemExit):
        runner.main([*command, "--steps", "evaluate"])
    with pytest.raises(SystemExit):
        runner.main(["--ckpt", str(tmp_path / "missing.pt"), "--steps", *LAST])
    assert ran == []
    for name in runner.plan(tmp_path, [], []):  # the export was done before
        (tmp_path / "done").mkdir(exist_ok=True)
        (tmp_path / "done" / name).write_text("")
    with pytest.raises(SystemExit):
        runner.main(command)
    assert runner.main([*command, "--steps", *LAST]) == 0
    assert ran == list(LAST)
