"""ui/system_panel.py — the system check in the sidebar, with Streamlit's AppTest: each state drawn, the config it
checks against (the experiment selected on the Run screen), a config that can't be loaded, the Weaviate start button
(when it is offered, what a click does, what a failure shows), and that no key's value reaches the page.

Offline, under tmp_path: HTTP, docker, nvidia-smi, the secrets and `shutil.which` are the fakes of
`tests/test_ui_system.py` (`system.World`), the configs folder is a temp dir (`ui_configs`), so no test reaches a
service, starts a program or reads the real .env.
"""
import os

import pytest
import requests
import yaml
from streamlit.testing.v1 import AppTest

from chunkeval.core.config import Secrets
from chunkeval.ui import runner, system, system_panel
from test_ui_system import (ALL_KEYS, OLLAMA, OLLAMA_UP, SENTINEL, WEAVIATE, WEAVIATE_UP, Net, Procs, Resp, done,  # noqa: F401
                            make_world, net, procs, world)  # (fixtures used below)


def panel_script(services, world):
    import streamlit as st
    from chunkeval.ui import system_panel
    with st.sidebar:
        system_panel.render(services, world)


def screen_script(services, world):
    """The panel in the sidebar, then the Run screen: what `app.py` draws, in its order."""
    import streamlit as st
    from chunkeval.ui import run_page, system_panel
    with st.sidebar:
        system_panel.render(services, world)
    run_page.render(services)


@pytest.fixture
def services(ui_configs, tmp_path):
    ui_configs.write()
    return runner.Services(runner.Registry(), configs_dir=ui_configs.configs_dir,
                           status_fetcher=lambda path: runner.StatusResult(None, "no status here"),
                           data_root=tmp_path / "data_root")


def open_panel(services, world, script=panel_script):
    at = AppTest.from_function(script, args=(services, world), default_timeout=30).run()
    assert not at.exception, at.exception
    return at


def leaves(block):
    for child in block.children.values():
        if hasattr(child, "children"):
            yield from leaves(child)
        else:
            yield child


def side_text(at):
    """Everything the sidebar holds, as one string: the text of every element and its whole protobuf."""
    return "\n".join(str(e.proto) for e in leaves(at.sidebar))


def lines(at):
    return [m.value for m in at.sidebar.markdown] + [c.value for c in at.sidebar.caption]


def line(at, name):
    return next(m.value for m in at.sidebar.markdown if f"**{name}**" in m.value)


def start_buttons(at):
    return [b for b in at.sidebar.button if b.key == "system:start_weaviate"]


# --------------------------------------------------------------------------------------
# The states
# --------------------------------------------------------------------------------------

def test_everything_ok(services, world):
    at = open_panel(services, world)
    assert [s.value for s in at.sidebar.subheader] == ["System"]
    assert line(at, "Weaviate").startswith(":green[✓] **Weaviate**: version 1.39.8")
    assert line(at, "Ollama").startswith(":green[✓] **Ollama**: version 0.40.6")
    assert line(at, "GPU").startswith(":green[✓] **GPU**: 15.0 of 16.0 GiB free")
    assert line(at, "Keys").startswith(":green[✓] **Keys**")
    assert "Checked against run exp-a (default.yaml)." in lines(at)
    assert "OPENAI_API_KEY: set" in lines(at)
    assert [b.label for b in at.sidebar.button] == ["Check again"]


def test_a_problem_is_orange_and_down_is_red_and_not_needed_is_gray(services, net, procs, make_world):
    net.routes[f"{WEAVIATE}/v1/.well-known/ready"] = Resp(503)                         # starting: a problem
    net.routes.pop(f"{OLLAMA}/api/version")                                             # Ollama down
    at = open_panel(services, make_world(net, Procs(**{"nvidia-smi": done("", "no driver", 9), "docker": done()})))
    assert line(at, "Weaviate").startswith(":orange[!] **Weaviate**: starting")
    assert line(at, "Ollama").startswith(":red[✗] **Ollama**: not reachable")
    assert line(at, "GPU").startswith(":red[✗] **GPU**: nvidia-smi failed")
    assert "no driver" in lines(at)


def test_not_needed_is_gray(ui_configs, services, net, procs, make_world):
    ui_configs.raw["llm"]["qa_generator"]["provider"] = "openai"
    ui_configs.raw["llm"]["qa_critic"]["provider"] = "openai"
    ui_configs.raw["llm"]["rag_generator"]["provider"] = "openai"
    ui_configs.write()
    net.routes.pop(f"{OLLAMA}/api/version")
    at = open_panel(services, make_world(net, procs))
    assert line(at, "Ollama").startswith(":gray[–] **Ollama**: not needed")


def test_a_check_that_raises_does_not_break_the_page(services, net, procs, make_world):
    net.routes[f"{OLLAMA}/api/tags"] = Resp(200, {"nothing": "useful"})
    at = open_panel(services, make_world(net, procs))
    assert line(at, "Ollama").startswith(":orange[!] **Ollama**: the check itself failed")
    assert line(at, "GPU").startswith(":green[✓]")


# --------------------------------------------------------------------------------------
# Which config
# --------------------------------------------------------------------------------------

def test_a_config_that_cannot_be_loaded_is_said_and_the_rest_still_shows(ui_configs, services, net, world):
    (ui_configs.configs_dir / "default.yaml").write_text("run_id: [not, a, name]\n", encoding="utf-8")
    at = open_panel(services, world)
    assert "The config can't be loaded, so what needs it can't be checked." in lines(at)
    assert any("default.yaml" in c.value and "can't be loaded" in c.value for c in at.sidebar.code)
    assert "can't be checked" in line(at, "Weaviate") and "can't be checked" in line(at, "Ollama")
    assert line(at, "GPU").startswith(":green[✓]")
    assert "OPENAI_API_KEY: set" in lines(at)
    assert net.requests == []


def test_it_checks_the_config_the_run_screen_selected(ui_configs, services, net, procs, make_world):
    ui_configs.raw["weaviate"]["host"] = "other-host"
    ui_configs.write("other", run_id="exp-b")
    ui_configs.raw["weaviate"]["host"] = "localhost"
    ui_configs.write("default", run_id="exp-a")
    net.routes[f"http://other-host:8080/v1/.well-known/ready"] = Resp(200)
    net.routes[f"http://other-host:8080/v1/meta"] = Resp(200, {"version": "9.9.9"})
    at = open_panel(services, make_world(net, procs), screen_script)
    assert "Checked against run exp-a (default.yaml)." in lines(at) and "1.39.8" in line(at, "Weaviate")
    at.selectbox(key="experiment").select("other.yaml").run()
    assert not at.exception
    assert "Checked against run exp-b (other.yaml)." in lines(at)
    assert "9.9.9" in line(at, "Weaviate") and "other-host:8080" in line(at, "Weaviate")


def test_without_a_selection_it_follows_the_url_then_the_default_config(ui_configs, services, net, world):
    ui_configs.write("other", run_id="exp-b")
    at = AppTest.from_function(panel_script, args=(services, world), default_timeout=30)
    at.query_params["config"] = "other.yaml"
    at.run()
    assert "Checked against run exp-b (other.yaml)." in lines(at)
    assert "Checked against run exp-a (default.yaml)." in lines(open_panel(services, world))


def test_the_ui_config_is_checked_when_nothing_is_selected(ui_configs, tmp_path, services, world):
    ui_configs.write("mine", run_id="exp-c")
    services.default_config = ui_configs.configs_dir / "mine.yaml"
    assert "Checked against run exp-c (mine.yaml)." in lines(open_panel(services, world))


# --------------------------------------------------------------------------------------
# The start button
# --------------------------------------------------------------------------------------

@pytest.fixture
def down(net):
    net.routes.pop(f"{WEAVIATE}/v1/.well-known/ready")
    return net


def test_the_start_button_is_there_when_weaviate_is_down(services, down, procs, make_world):
    at = open_panel(services, make_world(down, procs))
    assert len(start_buttons(at)) == 1 and start_buttons(at)[0].label == "Start Weaviate"
    assert procs.calls == [(system.SMI_COMMAND, None, system.SMI_TIMEOUT)]     # drawing it started nothing


@pytest.mark.parametrize("kind", ["up", "starting", "remote", "no docker"])
def test_no_start_button_otherwise(ui_configs, services, net, procs, make_world, kind):
    docker = kind != "no docker"
    if kind == "starting":
        net.routes[f"{WEAVIATE}/v1/.well-known/ready"] = Resp(503)
    if kind in ("remote", "no docker"):
        net.routes.pop(f"{WEAVIATE}/v1/.well-known/ready")
    if kind == "remote":
        ui_configs.raw["weaviate"]["host"] = "weaviate.example.org"
        ui_configs.write()
    at = open_panel(services, make_world(net, procs, docker=docker))
    assert start_buttons(at) == []
    if kind in ("remote", "no docker"):
        assert any("docker compose up -d" in t or "another machine" in t for t in lines(at))


def test_a_click_starts_it_once_with_the_right_command(services, down, procs, make_world, tmp_path):
    at = open_panel(services, make_world(down, procs))
    start_buttons(at)[0].click().run()
    assert not at.exception
    docker = [c for c in procs.calls if c[0][0] == "docker"]
    assert docker == [(["docker", "compose", "up", "-d", "weaviate"], tmp_path / "repo", system.START_TIMEOUT)]
    assert any("takes a few seconds to answer" in c.value and "Check again" in c.value for c in at.sidebar.caption)
    at.run()                                           # a rerun is no second click
    assert len([c for c in procs.calls if c[0][0] == "docker"]) == 1


def test_a_failing_start_shows_its_output(services, down, make_world):
    procs = Procs(**{"nvidia-smi": done("gpu, 1, 2\n"),
                     "docker": done(stderr="required variable WEAVIATE_API_KEY is missing: set WEAVIATE_API_KEY in .env",
                                    code=1)})
    at = open_panel(services, make_world(down, procs))
    start_buttons(at)[0].click().run()
    assert any("failed (exit code 1)" in e.value for e in at.sidebar.error)
    assert any("set WEAVIATE_API_KEY in .env" in c.value for c in at.sidebar.code)
    assert not at.sidebar.caption or not any("takes a few seconds" in c.value for c in at.sidebar.caption)


def test_the_start_message_goes_once_weaviate_answers(services, down, procs, make_world):
    at = open_panel(services, make_world(down, procs))
    start_buttons(at)[0].click().run()
    down.routes.update(WEAVIATE_UP)
    at.run()
    assert not any("takes a few seconds" in c.value for c in at.sidebar.caption)
    assert start_buttons(at) == []


def test_the_start_is_offered_for_the_finished_study_too(ui_configs, services, down, procs, make_world):
    ui_configs.write("default", run_id=runner.READ_ONLY_RUNS[0])
    at = open_panel(services, make_world(down, procs))
    assert len(start_buttons(at)) == 1


def test_the_start_is_offered_while_a_stage_runs(services, ui_configs, down, procs, make_world):
    from chunkeval.core.lock import stage_lock
    with stage_lock(ui_configs.load(), "parse"):
        at = open_panel(services, make_world(down, procs))
    assert len(start_buttons(at)) == 1


# --------------------------------------------------------------------------------------
# What it never does
# --------------------------------------------------------------------------------------

def test_no_key_value_anywhere_on_the_page(services, net, procs, make_world):
    for routes in (WEAVIATE_UP, {**WEAVIATE_UP, f"{WEAVIATE}/v1/meta": Resp(401)},
                   {f"{WEAVIATE}/v1/.well-known/ready": RuntimeError(f"boom {SENTINEL}-weaviate")}):
        net.routes = {**OLLAMA_UP, **routes}
        at = open_panel(services, make_world(net, procs))
        assert "SENTINEL" not in side_text(at) and "sk-" not in side_text(at)
        assert "SENTINEL" not in repr(at.sidebar)
    net.routes = {**OLLAMA_UP, **WEAVIATE_UP}
    missing = open_panel(services, make_world(net, procs, secrets=Secrets()))
    assert "NOT SET" in side_text(missing) and "SENTINEL" not in side_text(missing)


def test_the_panel_writes_nothing_and_leaves_the_environment_alone(services, ui_configs, down, procs, make_world,
                                                                  tmp_path):
    before_files = sorted(p for p in tmp_path.rglob("*"))
    before_env = dict(os.environ)
    at = open_panel(services, make_world(down, procs))
    start_buttons(at)[0].click().run()
    at.button(key="system:again").click().run()
    assert sorted(p for p in tmp_path.rglob("*")) == before_files and dict(os.environ) == before_env


def test_app_py_draws_the_panel_under_the_navigation(services, world, monkeypatch):
    from pathlib import Path
    from chunkeval.ui import run_page
    monkeypatch.setattr(run_page, "default_services", lambda: services)
    monkeypatch.setattr(system_panel, "default_world", lambda: world)
    at = AppTest.from_file(str(Path(run_page.__file__).with_name("app.py")), default_timeout=30).run()
    assert not at.exception, at.exception
    assert [t.value for t in at.title] == ["Run"]                  # the page is still the Run screen
    assert [s.value for s in at.sidebar.subheader] == ["System"]
    assert line(at, "Weaviate").startswith(":green[✓]")


def test_the_panel_follows_a_new_experiment_made_in_the_same_run(ui_configs, services, net, procs, make_world):
    """The panel is drawn before the page; the Run screen pops `switch_to` and sets `experiment` only after it."""
    ui_configs.write("other", run_id="exp-b")
    at = open_panel(services, make_world(net, procs), screen_script)
    assert "Checked against run exp-a (default.yaml)." in lines(at)
    at.session_state["switch_to"] = "other.yaml"
    at.run()
    assert not at.exception
    assert at.selectbox(key="experiment").value == "other.yaml"
    assert "Checked against run exp-b (other.yaml)." in lines(at)


def test_the_panel_is_drawn_before_the_page_in_app_py():
    from pathlib import Path
    source = Path(system_panel.__file__).with_name("app.py").read_text(encoding="utf-8")
    assert source.index("system_panel.render") < source.index("page.run()")


def test_a_start_that_succeeded_but_left_weaviate_down_stops_claiming_it_is_coming(services, down, procs, make_world,
                                                                                monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(system_panel, "_now", lambda: clock[0])
    at = open_panel(services, make_world(down, procs))
    start_buttons(at)[0].click().run()
    assert any("takes a few seconds to answer" in c.value for c in at.sidebar.caption)
    clock[0] += system_panel.START_GRACE + 1
    at.run()
    assert not any("takes a few seconds" in c.value for c in at.sidebar.caption)
    warning = " ".join(w.value for w in at.sidebar.warning)
    assert "still doesn't answer" in warning and "docker compose logs weaviate" in warning
    assert len(start_buttons(at)) == 1                  # and it can be tried again


def test_the_ollama_url_is_not_a_link_on_the_page(services, world):
    assert f"at `{OLLAMA}`" in line(open_panel(services, world), "Ollama")
