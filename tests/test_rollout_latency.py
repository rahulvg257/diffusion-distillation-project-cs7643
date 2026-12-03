"""RolloutL (final Alg. 7) and MeasureLatency (final Alg. 8)."""

import json

import numpy as np
import pytest
import torch

from diff_dist.envs.pusht import PushTImageEnv
from diff_dist.latency import (
    check_control_period,
    checked_latency_measurement,
    device_synchronizer,
    latency_steps,
    load_latency_file,
    measure_latency,
    same_device,
    select_latency_file,
)
from diff_dist.policy import build_arm_policy
from diff_dist.rollout import (
    executed_slice_start,
    rollout_episode,
    rollout_with_latency,
)

from test_ctm import tiny_config, tiny_teacher
from test_policy_rollout import env_normalizers

T_O, T_P, T_A = 2, 16, 8
THRESHOLD = 0.95


class ScriptedEnv:
    """Minimal environment: records commands, terminates at a chosen step."""

    def __init__(self, terminate_at: int | None = None) -> None:
        self.terminate_at = terminate_at
        self.commands: list[np.ndarray] = []

    def step(self, action):
        self.commands.append(np.array(action, dtype=np.float64))
        step = len(self.commands)
        terminated = self.terminate_at is not None and step >= self.terminate_at
        coverage = 0.99 if terminated else 0.01 * step
        obs = {"image": np.zeros((3, 4, 4), np.float32), "agent_pos": np.full(2, step)}
        return (
            obs,
            min(coverage / THRESHOLD, 1.0),
            terminated,
            False,
            {"coverage": coverage},
        )


def scripted_plan(calls: list):
    """Plan number ``c`` has entry ``j`` equal to ``(100 c + j, j)``."""

    def plan(history, rng):
        index = len(calls)
        calls.append([obs["agent_pos"][0] for obs in history])
        return np.stack(
            [100.0 * index + np.arange(T_P), np.arange(T_P, dtype=np.float64)], axis=1
        )

    return plan


def run_scripted(
    env, latency, stale_rule="skip", max_steps=30, hold=(7.0, 7.0), calls=None
):
    calls = [] if calls is None else calls
    start = {"image": np.zeros((3, 4, 4), np.float32), "agent_pos": np.zeros(2)}
    return rollout_with_latency(
        env,
        scripted_plan(calls),
        [start, start],
        T_O,
        T_P,
        T_A,
        max_steps=max_steps,
        success_threshold=THRESHOLD,
        rng=torch.Generator().manual_seed(0),
        latency_steps=latency,
        stale_rule=stale_rule,
        hold_action=np.array(hold),
        nfe_per_plan=35,
    )


def test_zero_latency_reproduces_the_paused_rollout_record():
    policy = build_arm_policy(
        "T-H2", tiny_teacher(), env_normalizers(), tiny_config(), "cpu"
    )
    seed, max_steps = 100003, 37
    env = PushTImageEnv(legacy=True)
    reference = rollout_episode(
        env,
        policy.act,
        T_O,
        max_steps,
        THRESHOLD,
        torch.Generator().manual_seed(seed),
        seed=seed,
    )
    obs, info = env.reset(seed=seed)
    result = rollout_with_latency(
        env,
        policy.plan,
        [obs] * T_O,
        T_O,
        T_P,
        T_A,
        max_steps=max_steps,
        success_threshold=THRESHOLD,
        rng=torch.Generator().manual_seed(seed),
        latency_steps=0,
        nfe_per_plan=policy.nfe,
        seed=seed,
        initial_coverage=float(info["coverage"]),
    )
    env.close()
    record = result.record
    for field in (
        "seed",
        "init_state",
        "success",
        "max_coverage",
        "max_reward",
        "final_coverage",
        "success_step",
        "n_steps",
        "trace",
    ):
        assert getattr(record, field) == getattr(reference, field), field
    assert record.n_steps == max_steps
    # 37 steps = 4 full chunks of 8 and one of 5: five planning calls of 3 NFE.
    assert record.n_planning_calls == 5
    assert record.n_network_evaluations == 5 * 3
    assert record.latency_steps == 0
    assert len(result.history) == T_O and result.last_command is not None


@pytest.mark.parametrize("latency", [0, 1, 3, 7])
def test_skip_rule_holds_then_executes_the_still_current_slice(latency):
    env = ScriptedEnv()
    calls: list = []
    result = run_scripted(
        env, latency, "skip", max_steps=2 * (latency + T_A), calls=calls
    )
    commands = np.array(env.commands)
    cycle = latency + T_A
    assert commands.shape == (2 * cycle, 2)
    q = T_O - 1 + latency
    assert executed_slice_start(T_O, latency, "skip") == q
    # Cycle 0: L holds of the initial command, then plan 0 entries q .. q + T_a - 1.
    assert np.all(commands[:latency] == 7.0)
    assert commands[latency:cycle, 0].tolist() == list(range(q, q + T_A))
    # Cycle 1: L holds of the last executed command, then plan 1's slice.
    assert np.all(commands[cycle : cycle + latency, 0] == q + T_A - 1)
    assert commands[cycle + latency :, 0].tolist() == [
        100 + j for j in range(q, q + T_A)
    ]
    assert result.record.n_planning_calls == 2
    assert result.record.n_network_evaluations == 2 * 35
    # The second plan was computed from the observations available at its request.
    assert calls[1] == [cycle - 1, cycle]
    assert np.array_equal(result.last_command, commands[-1])


def test_replay_rule_executes_the_original_slice_late():
    env = ScriptedEnv()
    run_scripted(env, 3, "replay", max_steps=11)
    commands = np.array(env.commands)
    assert executed_slice_start(T_O, 3, "replay") == T_O - 1
    assert np.all(commands[:3] == 7.0)
    assert commands[3:, 0].tolist() == list(range(T_O - 1, T_O - 1 + T_A))


def test_latency_beyond_the_plan_is_a_configuration_error():
    with pytest.raises(ValueError, match="T_o - 1 \\+ L \\+ T_a <= T_p"):
        run_scripted(ScriptedEnv(), 8, "skip")
    env = ScriptedEnv()
    run_scripted(env, 7, "skip", max_steps=15)  # L = 7 is the largest allowed
    assert len(env.commands) == 15
    env = ScriptedEnv()
    run_scripted(env, 8, "replay", max_steps=16)  # replay never reads past the plan
    assert len(env.commands) == 16
    with pytest.raises(ValueError, match="stale_rule"):
        run_scripted(ScriptedEnv(), 1, "drop")
    with pytest.raises(ValueError, match="hold_action"):
        rollout_with_latency(
            ScriptedEnv(),
            scripted_plan([]),
            [{}, {}],
            T_O,
            T_P,
            T_A,
            10,
            THRESHOLD,
            torch.Generator(),
            latency_steps=1,
        )


def test_termination_during_a_hold_stops_at_once():
    # Cycle length 3 + 8 = 11; step 13 is the second hold step of cycle 1.
    env = ScriptedEnv(terminate_at=13)
    calls: list = []
    result = run_scripted(env, 3, "skip", max_steps=100, calls=calls)
    record = result.record
    assert len(env.commands) == 13 and record.n_steps == 13
    assert record.success and record.success_step == 13
    assert record.n_planning_calls == 2  # the plan of cycle 1 was never executed
    assert len(calls) == 2
    # The last command sent was a held one: plan 0's last executed entry.
    assert env.commands[-1][0] == T_O - 1 + 3 + T_A - 1
    assert record.trace[-1] == (13, 0.99)


def test_step_budget_stops_inside_a_hold_and_inside_a_chunk():
    env = ScriptedEnv()
    result = run_scripted(env, 3, "skip", max_steps=12)  # one cycle plus one hold step
    assert len(env.commands) == 12 and result.record.n_steps == 12
    assert result.record.n_planning_calls == 2
    env = ScriptedEnv()
    result = run_scripted(env, 3, "skip", max_steps=5)
    assert [c[0] for c in env.commands] == [7.0, 7.0, 7.0, 4.0, 5.0]
    assert not result.record.success and result.record.success_step is None


@pytest.mark.parametrize(
    "latency_s, expected", [(0.001, 1), (0.1, 1), (0.1001, 2), (0.0, 0), (0.45, 5)]
)
def test_latency_steps_rounds_up_to_whole_control_periods(latency_s, expected):
    assert latency_steps(latency_s, 0.1) == expected


def test_latency_steps_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        latency_steps(-0.1, 0.1)
    with pytest.raises(ValueError):
        latency_steps(0.1, 0.0)
    check_control_period(0.1)  # Push-T is controlled at 10 Hz
    with pytest.raises(ValueError, match="control period"):
        check_control_period(0.05)


def test_timed_region_ends_after_the_copy_to_the_host():
    events: list[str] = []
    # Simulated seconds spent inside each planning call; two warm-up calls first.
    durations = iter([9.0, 9.0, 0.010, 0.030, 0.020, 0.250])
    now = [0.0]

    def clock():
        events.append("clock")
        return now[0]

    def synchronize():
        events.append("sync")

    def plan(history, rng):
        events.append(f"plan:{history}")
        now[0] += next(durations)  # device work followed by the copy to the host
        events.append("host_copy")
        return np.zeros((T_P, 2))

    result = measure_latency(
        plan, ["h0", "h1", "h2"], torch.Generator(), 2, 4, 0.1, synchronize, clock
    )
    # Two untimed warm-up calls, then for every measurement: synchronize, read the
    # clock, plan (ending with the host copy), read the clock.
    assert events[:4] == ["plan:h0", "host_copy", "plan:h1", "host_copy"]
    timed = events[4:]
    assert timed[:5] == ["sync", "clock", "plan:h0", "host_copy", "clock"]
    assert [e for e in timed if e.startswith("plan")] == [
        "plan:h0",
        "plan:h1",
        "plan:h2",
        "plan:h0",
    ]
    assert result["samples_s"] == pytest.approx([0.010, 0.030, 0.020, 0.250])
    assert result["median_s"] == pytest.approx(0.025)
    assert result["mean_s"] == pytest.approx(0.0775)
    assert result["p95_s"] == pytest.approx(np.percentile([0.01, 0.03, 0.02, 0.25], 95))
    assert result["latency_steps"] == 1
    assert result["rounding_slack_s"] == pytest.approx(0.075)
    assert (result["n_warmup"], result["n_measure"], result["n_histories"]) == (2, 4, 3)


def test_timed_call_must_return_the_plan_on_the_host():
    def device_plan(history, rng):
        return torch.zeros(T_P, 2)

    with pytest.raises(TypeError, match="on the host"):
        measure_latency(device_plan, ["h"], torch.Generator(), 0, 1, 0.1, lambda: None)
    with pytest.raises(ValueError):
        measure_latency(device_plan, [], torch.Generator(), 0, 1, 0.1, lambda: None)
    device_synchronizer("cpu")()  # a no-op on the CPU


def test_measure_latency_on_a_real_planning_call():
    policy = build_arm_policy(
        "T-1", tiny_teacher(), env_normalizers(), tiny_config(), "cpu"
    )
    rng = np.random.default_rng(0)
    history = [
        {
            "image": rng.random((3, 96, 96), dtype=np.float32),
            "agent_pos": rng.uniform(0, 512, size=2),
        }
        for _ in range(T_O)
    ]
    result = measure_latency(
        policy.plan,
        [history],
        torch.Generator().manual_seed(0),
        1,
        3,
        0.1,
        device_synchronizer("cpu"),
    )
    assert result["median_s"] > 0 and result["latency_steps"] >= 1
    assert result["p95_s"] >= result["median_s"]


# ----- stage-4 review regression: latency provenance before live trials ---------------
STUDY_PERIOD_S = 0.1
TEACHER_SHA, STUDENT_SHA, SNAPSHOT_SHA = "teacher-sha", "student-sha", "snapshot-sha"
STUDY_HARDWARE = {
    "device": "cuda",
    "torch_num_threads": 8,
    "cuda_device_name": "TITAN RTX",
}


def latency_file(tmp_path, **changes):
    """A latency file as ``run_latency`` writes it; ``changes`` edit entries.

    Keys of the form ``"arm:<name>:<field>"`` edit one arm's measurement, other
    keys replace top-level entries.
    """
    payload = {
        "timestamp": "2026-12-01T00:00:00+00:00",
        "git_hash": "abc",
        "teacher_checkpoint": {"path": "t.pt", "sha256": TEACHER_SHA},
        "student_checkpoint": {"path": "s.pt", "sha256": STUDENT_SHA},
        "snapshots": {"path": "snap", "sha256": SNAPSHOT_SHA},
        "hardware": dict(STUDY_HARDWARE),
        "batch_size": 1,
        "dtype": "float32",
        "arms": {
            "T-H18": {
                "median_s": 0.41,
                "p95_s": 0.45,
                "mean_s": 0.42,
                "control_period_s": STUDY_PERIOD_S,
                "latency_steps": 5,
                "rounding_slack_s": 0.09,
                "samples_s": [0.40, 0.41, 0.42],
                "sampler_kind": "heun",
                "num_steps": 18,
                "nfe": 35,
            },
            "S-1": {
                "median_s": 0.012,
                "control_period_s": STUDY_PERIOD_S,
                "latency_steps": 1,
                "sampler_kind": "student",
                "num_steps": 1,
                "nfe": 1,
            },
        },
    }
    for key, value in changes.items():
        if key.startswith("arm:"):
            _, arm, field = key.split(":")
            payload["arms"][arm][field] = value
        else:
            payload[key] = value
    path = tmp_path / "latency.json"
    path.write_text(json.dumps(payload))
    return path


def checked(path, arm="T-H18", **study):
    """Validate ``arm`` of the file against the default study, edited by ``study``."""
    teacher_arm = arm != "S-1"
    arguments = {
        "control_period_s": STUDY_PERIOD_S,
        "teacher_sha256": TEACHER_SHA,
        "student_sha256": None if teacher_arm else STUDENT_SHA,
        "sampler_kind": "heun" if teacher_arm else "student",
        "num_steps": 18 if teacher_arm else 1,
        "nfe": 35 if teacher_arm else 1,
        "hardware": dict(STUDY_HARDWARE),
        "snapshots_sha256": SNAPSHOT_SHA,
    }
    arguments.update(study)
    return checked_latency_measurement(load_latency_file(path), path, arm, **arguments)


def test_valid_latency_measurement_is_returned_with_its_provenance(tmp_path):
    path = latency_file(tmp_path)
    record = checked(path)
    assert record["latency_steps"] == 5 == latency_steps(0.41, STUDY_PERIOD_S)
    assert record["median_s"] == 0.41 and record["control_period_s"] == STUDY_PERIOD_S
    assert record["source"] == str(path) and len(record["source_sha256"]) == 64
    assert record["teacher_checkpoint_sha256"] == TEACHER_SHA
    assert record["student_checkpoint_sha256"] == STUDENT_SHA
    assert record["snapshots_sha256"] == SNAPSHOT_SHA
    assert record["same_snapshots_as_study"] is True
    assert record["hardware"] == STUDY_HARDWARE
    assert (record["batch_size"], record["dtype"]) == (1, "float32")
    assert record["measured_at"] == "2026-12-01T00:00:00+00:00"
    assert "samples_s" not in record  # the raw samples stay in the latency file
    assert checked(path, arm="S-1")["latency_steps"] == 1


def test_foreign_latency_file_is_refused(tmp_path):
    # The reviewer's probe: unrelated checkpoints and a median of 0.41 s stored
    # as L = 1 under a 1 s control period; at the study's 0.1 s it needs L = 5.
    path = latency_file(
        tmp_path,
        teacher_checkpoint={"sha256": "someone-else"},
        **{"arm:T-H18:control_period_s": 1.0, "arm:T-H18:latency_steps": 1},
    )
    with pytest.raises(ValueError) as error:
        checked(path)
    message = str(error.value)
    assert "control_period_s: measured with 1.0 s, study uses 0.1 s" in message
    assert "latency_steps: stored L = 1" in message and "= 5" in message
    assert "teacher_checkpoint.sha256: measured someone-else" in message


def test_stored_latency_steps_must_follow_from_the_median(tmp_path):
    path = latency_file(tmp_path, **{"arm:T-H18:latency_steps": 4})
    with pytest.raises(ValueError, match="latency_steps: stored L = 4"):
        checked(path)
    for bad_median in (0.0, -0.1, float("nan"), float("inf")):
        path = latency_file(tmp_path, **{"arm:T-H18:median_s": bad_median})
        with pytest.raises(ValueError, match="median_s"):
            checked(path)


def test_latency_must_be_measured_with_the_checkpoints_of_the_study(tmp_path):
    path = latency_file(tmp_path)
    with pytest.raises(ValueError, match=r"teacher_checkpoint\.sha256"):
        checked(path, teacher_sha256="other-teacher")
    with pytest.raises(ValueError, match=r"student_checkpoint\.sha256"):
        checked(path, arm="S-1", student_sha256="other-student")
    # A file measured before the student existed cannot supply the student's L ...
    teacher_only = latency_file(tmp_path, student_checkpoint=None)
    with pytest.raises(ValueError, match=r"student_checkpoint\.sha256: measured None"):
        checked(teacher_only, arm="S-1")
    # ... but it does supply a teacher arm's, whose policy involves no student.
    assert checked(teacher_only)["student_checkpoint_sha256"] is None
    assert checked(teacher_only)["latency_steps"] == 5


@pytest.mark.parametrize(
    "study, field",
    [
        ({"sampler_kind": "euler"}, "sampler_kind: measured heun, study runs euler"),
        ({"num_steps": 8}, "num_steps: measured 18, study runs 8"),
        ({"nfe": 15}, "nfe: measured 35, study runs 15"),
    ],
)
def test_latency_must_be_measured_with_the_sampler_of_the_arm(tmp_path, study, field):
    with pytest.raises(ValueError, match=field):
        checked(latency_file(tmp_path), **study)


def test_latency_must_be_measured_on_the_device_of_the_study(tmp_path):
    path = latency_file(tmp_path)
    with pytest.raises(ValueError, match="hardware: measured on"):
        checked(path, hardware={"device": "cpu", "torch_num_threads": 8})
    other_gpu = {**STUDY_HARDWARE, "cuda_device_name": "A100"}
    with pytest.raises(ValueError, match="hardware: measured on"):
        checked(path, hardware=other_gpu)
    # The device index and the thread count are provenance, not identity.
    same_gpu = {**STUDY_HARDWARE, "device": "cuda:0", "torch_num_threads": 2}
    assert checked(path, hardware=same_gpu)["latency_steps"] == 5
    assert same_device({"device": "cpu"}, {"device": "cpu", "torch_num_threads": 4})
    for key, value in (("batch_size", 8), ("dtype", "float16")):
        with pytest.raises(ValueError, match=f"{key}: measured {value}"):
            checked(latency_file(tmp_path, **{key: value}))


def test_other_snapshot_file_is_recorded_but_not_an_error(tmp_path):
    # L is a fixed integer per policy; the snapshot set may grow (final Sec. 7).
    record = checked(latency_file(tmp_path), snapshots_sha256="larger-set")
    assert record["same_snapshots_as_study"] is False
    assert record["snapshots_sha256"] == SNAPSHOT_SHA and record["latency_steps"] == 5


def test_incomplete_latency_file_is_refused(tmp_path):
    path = latency_file(tmp_path)
    with pytest.raises(ValueError, match="no measurement of arm T-H8"):
        checked(path, arm="T-H8")
    payload = json.loads(path.read_text())
    del payload["hardware"]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="lacks the entries \\['hardware'\\]"):
        checked(path)
    payload = json.loads(latency_file(tmp_path).read_text())
    del payload["arms"]["T-H18"]["control_period_s"]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="lacks the entries \\['control_period_s'\\]"):
        checked(path)


# ----- several latency files for one study (final Sec. 10, steps 4 and 6) -------------
def latency_file_with_arms(directory, arms, **changes):
    """A latency file under ``directory`` that measures only ``arms``."""
    directory.mkdir()
    path = latency_file(directory, **changes)
    payload = json.loads(path.read_text())
    payload["arms"] = {arm: payload["arms"][arm] for arm in arms}
    path.write_text(json.dumps(payload))
    return path, payload


def test_each_live_arm_takes_its_latency_from_the_one_file_that_measures_it(tmp_path):
    # The teacher is measured before the student exists, the student afterwards.
    teacher_file = latency_file_with_arms(
        tmp_path / "step4", ["T-H18"], student_checkpoint=None
    )
    student_file = latency_file_with_arms(tmp_path / "step6", ["S-1"])
    for files in ([teacher_file, student_file], [student_file, teacher_file]):
        path, payload = select_latency_file("T-H18", files)
        assert path == teacher_file[0] and payload == teacher_file[1]
        path, payload = select_latency_file("S-1", files)
        assert path == student_file[0] and payload == student_file[1]
    # Each selected measurement is validated as before and keeps its own source.
    teacher_record = checked(
        select_latency_file("T-H18", [teacher_file, student_file])[0]
    )
    student_record = checked(
        select_latency_file("S-1", [teacher_file, student_file])[0], arm="S-1"
    )
    assert teacher_record["source"] == str(teacher_file[0])
    assert student_record["source"] == str(student_file[0])
    assert teacher_record["source_sha256"] != student_record["source_sha256"]
    assert (teacher_record["latency_steps"], student_record["latency_steps"]) == (5, 1)
    assert teacher_record["student_checkpoint_sha256"] is None
    # A single file with both arms keeps working.
    both = latency_file_with_arms(tmp_path / "both", ["T-H18", "S-1"])
    assert select_latency_file("T-H18", [both])[0] == both[0]
    assert select_latency_file("S-1", [both])[0] == both[0]


def test_arm_measured_in_two_files_is_refused_not_chosen(tmp_path):
    first = latency_file_with_arms(tmp_path / "a", ["T-H18"])
    second = latency_file_with_arms(
        tmp_path / "b", ["T-H18", "S-1"], **{"arm:T-H18:median_s": 0.39}
    )
    for files in ([first, second], [second, first]):
        with pytest.raises(
            ValueError, match="more than one supplied latency file"
        ) as error:
            select_latency_file("T-H18", files)
        assert str(first[0]) in str(error.value) and str(second[0]) in str(error.value)
    # An arm measured once is still selected from the same set of files.
    assert select_latency_file("S-1", [first, second])[0] == second[0]
    # The same file given twice is two measurements of the arm as well.
    with pytest.raises(ValueError, match="more than one supplied latency file"):
        select_latency_file("T-H18", [first, first])


def test_arm_measured_in_no_file_is_refused(tmp_path):
    teacher_file = latency_file_with_arms(tmp_path / "a", ["T-H18"])
    with pytest.raises(ValueError, match="none of the supplied latency files") as error:
        select_latency_file("S-1", [teacher_file])
    assert str(teacher_file[0]) in str(error.value)
    with pytest.raises(ValueError, match="needs its measured latency"):
        select_latency_file("S-1", [])
    broken = (tmp_path / "broken.json", {"hardware": {}})
    with pytest.raises(ValueError, match="lacks the entries \\['arms'\\]"):
        select_latency_file("S-1", [teacher_file, broken])
