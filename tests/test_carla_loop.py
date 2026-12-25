"""The complete stack drives a real CARLA road network against a stand-in server. Needs ADPIPE_PROFILE=carla, the carla
package and ADPIPE_XODR; a perfect segmentation replaces the network."""
import os
from pathlib import Path

import numpy as np
import pytest

from adpipe import config as C

XODR = Path(os.environ.get("ADPIPE_XODR", "missing"))
if C.PROFILE != "carla" or not XODR.exists():
    pytest.skip("needs the CARLA profile and road network files", allow_module_level=True)
carla = pytest.importorskip("carla")

import fake_carla

from adpipe.carla_sim import world as W
from adpipe.carla_sim.frames import _LABEL
from adpipe.evaluation.drive import run_episode
from adpipe.perception.segmenter import SegResult


def perfect(rgb):
    mask = _LABEL[rgb[..., 0]]
    return SegResult(mask, 8.0 if mask[C.H // 2:].any() else 0.0, 5.0)


@pytest.fixture(scope="module", params=["Town10HD_Opt", "Town05"])
def town(request):
    return carla.Map(request.param, (XODR / f"{request.param}.xodr").read_text())


def make(monkeypatch, m, **kw):
    c, world = fake_carla.client(m)
    monkeypatch.setattr(W.carla, "Client", lambda *a: c)
    return W.CarlaSim(m.name, "rain_dusk", vehicles=0, length=200, **kw), world


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_drives_the_route(monkeypatch, town, seed):
    sim, _ = make(monkeypatch, town)
    r = run_episode(sim, perfect, seed)
    assert r["outcome"] == "arrive_dest", str(r)
    assert r["lateral_p95"] < 0.6 and r["mode_steps"]["AEB_ACTIVE"] == 0, str(r)


def test_recorder_writes_the_training_format(monkeypatch, town, tmp_path):
    from adpipe.carla_sim import collect
    out = Path(os.environ.get("ADPIPE_KEEP", tmp_path)) / "data_carla"
    monkeypatch.setattr(C, "DATA", out)
    sim, _ = make(monkeypatch, town)
    name = {"Town10HD_Opt": "Town10HD_Opt", "Town05": "Town05_Opt"}[town.name]
    collect.record(sim, name, "wet_night", 24, 3, 0)
    meta = __import__("json").loads((out / f"{name}_wet_night" / "meta.json").read_text())
    assert len(meta["frames"]) == 24 and meta["split"] == collect.SPLIT[name]


def test_stops_behind_a_standing_car(monkeypatch, town):
    sim, world = make(monkeypatch, town)
    original = sim._traffic

    def one_car(seed, start):
        w = sim.way[60]
        world.spawn_actor(world.lib.find("vehicle.tesla.model3"), w.transform)
    sim._traffic = one_car
    r = run_episode(sim, perfect, 1, max_steps=250)
    assert original and r["outcome"] == "timeout" and 1.0 < r["min_gap"] < 7.0, str(r)


def test_camera_loss_ends_in_a_safe_stop_and_video_is_written(monkeypatch, town, tmp_path):
    from adpipe.evaluation.dashboard import DashboardVideo
    sim, _ = make(monkeypatch, town, hd=True)
    video = DashboardVideo(str(tmp_path / "v.mp4"), lambda f: W.CarlaHd(sim, f), W.CarlaHd.FPS)
    r = run_episode(sim, perfect, 0, "camera_lost", on_frame=video)
    video.close()
    assert r["outcome"] == "safe_stop" and r["reaction_steps"] <= 2, str(r)
    assert (tmp_path / "v.mp4").stat().st_size > 100_000
    keep = os.environ.get("ADPIPE_KEEP")
    if keep:
        Path(keep, f"{town.name}.mp4").write_bytes((tmp_path / "v.mp4").read_bytes())


def test_stills_need_no_network(monkeypatch, town, tmp_path):
    from adpipe.carla_sim import stills
    monkeypatch.setattr(C, "RUNS", tmp_path)
    monkeypatch.setattr(stills, "CarlaSim", lambda *a, **kw: make(monkeypatch, town, hd=True)[0])
    monkeypatch.setattr("sys.argv", ["stills", "--seed", "0", "1"])
    worlds = []
    client = fake_carla.client
    monkeypatch.setattr(fake_carla, "client", lambda m: worlds.append(client(m)) or worlds[-1])
    stills.main()
    assert worlds[0][1].cars == []  # everything is cleaned up between and after the pictures
    assert len(list((tmp_path / "carla_stills").glob("*.png"))) == 2
