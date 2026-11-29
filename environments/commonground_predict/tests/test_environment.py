from __future__ import annotations

import asyncio
import json
from itertools import permutations
from math import inf, isclose, nan
from pathlib import Path
from typing import Any

import pytest
import verifiers as legacy_vf
import verifiers.v1 as vf
from commonground_predict import (
    PredictionJsonParser,
)
from commonground_predict import (
    load_environment as load_legacy_environment,
)
from commonground_predict import (
    load_taskset as load_environment,
)
from commonground_predict.environment import (
    BUNDLED_CE_DEMO_PATH,
    BUNDLED_EVAL_PATH,
    BUNDLED_TRAIN_PATH,
    DATA_ENV_VAR,
    TRAIN_DATA_ENV_VAR,
    CommonGroundPredictTaskset,
    PredictionHarness,
    PredictionTask,
    apply_masked_vote_count,
    brier,
    coerce_probability_vote,
    original_snapshot_visible_prior_brier_loss,
    probability_reward,
    render_prompt,
    snapshot_visible_class_prior,
    vote_accuracy,
)
from verifiers.types import State
from verifiers.v1.harnesses.null import NullHarness
from verifiers.v1.utils.loaders import (
    default_harness_id,
    harness_class,
    taskset_class,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "commonground_predict" / "data"
CANONICAL_TASK_COLUMNS = ("prompt", "answer", "info", "example_id")


def test_legacy_hosted_eval_loader_returns_full_environment() -> None:
    env = legacy_vf.load_environment("commonground-predict", split="eval")

    assert isinstance(env, legacy_vf.SingleTurnEnv)
    assert isinstance(load_legacy_environment(), legacy_vf.SingleTurnEnv)
    assert env.env_id == "commonground-predict"
    assert env.env_args["split"] == "eval"
    assert len(env.get_eval_dataset()) == 100
    assert all(
        callable(getattr(env, method))
        for method in ("set_kwargs", "start_server", "evaluate", "stop_server")
    )

    row = dict(env.get_eval_dataset()[0])
    answer = json.loads(row["answer"])
    state = score_legacy_row(env, row, answer)
    assert state["reward"] == 1.0
    assert state["metrics"]["vote_accuracy"] == 1.0
    assert state["metrics"]["original_snapshot_visible_prior_brier"] == pytest.approx(
        original_snapshot_visible_prior_brier_loss(
            answer,
            json.loads(row["info"])["snapshot_visible_prior"],
        )
    )
    assert "held_out" not in json.loads(row["snapshot"])


def test_legacy_env_args_capture_environment_variable_path(monkeypatch: Any) -> None:
    data_path = DATA_DIR / "eval_ce_demo.jsonl"
    monkeypatch.setenv(DATA_ENV_VAR, str(data_path))

    env = load_legacy_environment(masked_vote_count=3, split="train")

    assert Path(env.env_args["data_path"]) == data_path
    assert len(env.get_eval_dataset()) == 1
    # The eval override must not leak into the training rows.
    assert env.env_args["train_data_path"] == str(BUNDLED_TRAIN_PATH)
    assert len(env.get_dataset()) == 200

    monkeypatch.setenv(TRAIN_DATA_ENV_VAR, str(data_path))
    env = load_legacy_environment(masked_vote_count=3)

    assert Path(env.env_args["train_data_path"]) == data_path
    assert len(env.get_dataset()) == 1

    env = load_legacy_environment(
        masked_vote_count=3, train_data_path=BUNDLED_TRAIN_PATH
    )

    assert env.env_args["train_data_path"] == str(BUNDLED_TRAIN_PATH)
    assert len(env.get_dataset()) == 200


def test_legacy_eval_does_not_depend_on_train_rows(tmp_path: Path) -> None:
    env = load_legacy_environment(train_data_path=tmp_path / "missing.jsonl")

    assert len(env.get_eval_dataset()) == 100
    with pytest.raises(FileNotFoundError):
        env.get_dataset()


def test_legacy_adapter_trains_on_train_split_not_eval_rows() -> None:
    env = load_legacy_environment()
    train_prompts = {row["prompt"][0]["content"] for row in env.get_dataset()}
    eval_prompts = {row["prompt"][0]["content"] for row in env.get_eval_dataset()}

    assert env.env_args["train_data_path"] == str(BUNDLED_TRAIN_PATH)
    assert len(env.get_dataset()) == 200
    assert len(env.get_eval_dataset()) == 100
    assert train_prompts.isdisjoint(eval_prompts)

    train_split_env = load_legacy_environment(split="train")

    assert dataset_rows_bytes(train_split_env.get_eval_dataset()) == dataset_rows_bytes(
        env.get_dataset()
    )


def test_legacy_load_controls_apply_to_train_and_eval_rows() -> None:
    env = load_legacy_environment(
        masked_vote_count=3, min_cluster_count=3, prompt_mode="text-only"
    )

    for dataset, expected_rows in (
        (env.get_dataset(), 100),
        (env.get_eval_dataset(), 48),
    ):
        infos = [json.loads(row["info"]) for row in dataset]
        assert len(infos) == expected_rows
        assert all(
            (info["masked_vote_count"], info["cluster_count"], info["prompt_mode"])
            == (3, 3, "text-only")
            for info in infos
        )

    reloaded = load_legacy_environment(**env.env_args)

    assert dataset_rows_bytes(reloaded.get_dataset()) == dataset_rows_bytes(
        env.get_dataset()
    )
    assert dataset_rows_bytes(reloaded.get_eval_dataset()) == dataset_rows_bytes(
        env.get_eval_dataset()
    )


def test_native_plugin_resolution_preserves_taskset_and_pure_chat_harness() -> None:
    assert taskset_class("commonground-predict") is CommonGroundPredictTaskset
    assert default_harness_id("commonground-predict") == "commonground-predict"
    assert harness_class("commonground-predict") is PredictionHarness
    assert issubclass(PredictionHarness, NullHarness)


def test_load_environment_builds_bundled_split() -> None:
    env = load_environment()

    assert isinstance(env, CommonGroundPredictTaskset)
    assert isinstance(env, vf.Taskset)
    assert env.config.id == "commonground-predict"
    assert len(list(env)) == 100
    assert all(isinstance(task, PredictionTask) for task in env)


@pytest.mark.parametrize(
    ("split", "expected_path", "expected_rows", "masked_vote_count"),
    [
        ("eval", BUNDLED_EVAL_PATH, 100, None),
        ("train", BUNDLED_TRAIN_PATH, 200, None),
        ("ce-demo", BUNDLED_CE_DEMO_PATH, 1, 3),
    ],
)
def test_named_bundled_splits_resolve_to_packaged_rows(
    split: str,
    expected_path: Path,
    expected_rows: int,
    masked_vote_count: int | None,
) -> None:
    env = load_environment(split=split, masked_vote_count=masked_vote_count)

    assert env.config.split == split
    assert env.config.data_path is None
    assert expected_path.is_file()
    assert len(list(env)) == expected_rows


def test_named_eval_split_rows_are_byte_identical_to_default() -> None:
    default_env = load_environment()
    named_env = load_environment(split="eval")
    legacy_path_env = load_environment(data_path=BUNDLED_EVAL_PATH)

    assert dataset_rows_bytes(task_rows(named_env)) == dataset_rows_bytes(
        task_rows(default_env)
    )
    assert dataset_rows_bytes(task_rows(named_env)) == dataset_rows_bytes(
        task_rows(legacy_path_env)
    )


def test_full_prompt_mode_is_the_default_and_preserves_task_identity() -> None:
    default_task = next(iter(load_environment()))
    explicit_task = next(iter(load_environment(prompt_mode="full")))

    assert default_task.data.prompt == explicit_task.data.prompt
    assert default_task.data.idx == explicit_task.data.idx
    assert default_task.data.name == explicit_task.data.name
    assert default_task.data.answer == explicit_task.data.answer
    assert default_task.data.snapshot == explicit_task.data.snapshot
    assert explicit_task.data.info["prompt_mode"] == "full"


def test_prompt_states_the_exact_raw_json_envelope() -> None:
    prompt = next(iter(load_environment())).data.prompt

    assert "entire response must begin with { and end with }" in prompt
    assert "Do not use Markdown code fences or explanatory prose" in prompt


@pytest.mark.parametrize(
    "prompt_mode",
    ["full", "matrix-only", "text-only", "shuffled-text"],
)
def test_prompt_modes_are_threaded_through_native_and_legacy_loaders(
    prompt_mode: str,
) -> None:
    native = load_environment(prompt_mode=prompt_mode)  # type: ignore[arg-type]
    legacy = load_legacy_environment(prompt_mode=prompt_mode)  # type: ignore[arg-type]
    native_task = next(iter(native))
    legacy_row = dict(legacy.get_eval_dataset()[0])

    assert legacy.env_args["prompt_mode"] == prompt_mode
    assert native_task.data.info["prompt_mode"] == prompt_mode
    assert legacy_row["prompt"][0]["content"] == native_task.data.prompt
    assert json.loads(legacy_row["answer"]) == native_task.data.answer
    assert legacy_row["example_id"] == native_task.data.idx
    assert native_task.data.name == native_task.data.snapshot["session_id"]


def test_prompt_ablation_views_are_deterministic_and_keep_answers_fixed(
    tmp_path: Path,
) -> None:
    snapshot = orientation_snapshot()
    data_path = write_snapshot_jsonl(tmp_path, snapshot)
    tasks = {
        mode: next(
            iter(
                load_environment(
                    data_path=data_path,
                    prompt_mode=mode,
                )
            )
        )
        for mode in ("full", "matrix-only", "text-only", "shuffled-text")
    }
    reference = tasks["full"].data

    for mode, task in tasks.items():
        assert task.data.idx == reference.idx
        assert task.data.name == reference.name
        assert task.data.answer == reference.answer
        assert task.data.snapshot == reference.snapshot
        assert task.data.info["prompt_mode"] == mode

    full_prompt = reference.prompt
    matrix_only_prompt = tasks["matrix-only"].data.prompt
    text_only_prompt = tasks["text-only"].data.prompt
    shuffled_prompt = tasks["shuffled-text"].data.prompt

    assert "Statement A" in full_prompt
    assert "Statement A" not in matrix_only_prompt
    assert "[policy text withheld for matrix-only ablation]" in matrix_only_prompt
    assert "Visible vote matrix:" not in text_only_prompt
    assert "p00:" not in text_only_prompt
    assert "Statement A" in text_only_prompt
    assert render_prompt(snapshot, prompt_mode="shuffled-text") == shuffled_prompt
    shuffled_texts = prompt_statement_texts(shuffled_prompt)
    full_texts = prompt_statement_texts(full_prompt)
    assert all(
        shuffled_text != full_text
        for shuffled_text, full_text in zip(
            shuffled_texts,
            full_texts,
            strict=True,
        )
    )
    assert sorted(shuffled_texts) == sorted(full_texts)


def test_prompt_mode_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="prompt_mode"):
        load_environment(prompt_mode="unknown")  # type: ignore[arg-type]


def test_explicit_data_path_takes_precedence_over_split() -> None:
    env = load_environment(data_path=BUNDLED_EVAL_PATH, split="train")

    assert env.config.data_path == BUNDLED_EVAL_PATH
    assert len(list(env)) == 100


def test_unknown_split_lists_valid_names() -> None:
    with pytest.raises(ValueError) as exc_info:
        list(load_environment(split="unknown"))

    message = str(exc_info.value)
    assert "unknown split 'unknown'" in message
    assert "valid splits: eval, train, ce-demo" in message


def test_server_state_path_binds_answer_for_correct_and_incorrect() -> None:
    env = load_environment()
    row = task_rows(env)[0]
    answer = row["answer"]
    incorrect = {cell_id: wrong_vote(vote) for cell_id, vote in answer.items()}

    correct_state = score_row(env, row, answer)
    incorrect_state = score_row(env, row, incorrect)

    assert correct_state["reward"] == 1.0
    assert correct_state["rewards"]["probability_reward"] == 1.0
    assert correct_state["metrics"]["vote_accuracy"] == 1.0
    assert correct_state["metrics"]["original_snapshot_visible_prior_brier"] > 0.0
    assert incorrect_state["reward"] == 0.0
    assert incorrect_state["rewards"]["probability_reward"] == 0.0
    assert incorrect_state["metrics"]["vote_accuracy"] == 0.0
    assert (
        incorrect_state["metrics"]["original_snapshot_visible_prior_brier"]
        == correct_state["metrics"]["original_snapshot_visible_prior_brier"]
    )
    assert correct_state["task"]["answer"] == answer
    assert "held_out" not in correct_state["task"]["snapshot"]


def test_all_built_rows_use_standard_answer_contract() -> None:
    env = load_environment()

    for task in env:
        row = task.data.model_dump(mode="json")
        answer = row["answer"]
        info = row["info"]
        snapshot = row["snapshot"]

        assert "held_out" not in snapshot
        assert info["masked_vote_count"] == len(answer)
        assert all(
            snapshot["votes"][participant_index][statement_index] is None
            for participant_index, statement_index in snapshot["masked_cells"]
        )


def test_bundled_eval_path_is_inside_import_package() -> None:
    import commonground_predict.environment as environment_module

    expected = (
        Path(environment_module.__file__).resolve().parent
        / "data"
        / "eval_synthetic.jsonl"
    )

    assert expected == BUNDLED_EVAL_PATH
    assert BUNDLED_EVAL_PATH.is_file()


def test_load_environment_builds_ce_demo_split_from_env(monkeypatch: Any) -> None:
    data_path = DATA_DIR / "eval_ce_demo.jsonl"
    monkeypatch.setenv(DATA_ENV_VAR, str(data_path))

    env = load_environment(masked_vote_count=3, split="train")
    row = task_rows(env)[0]
    held_out = row["answer"]
    info = row["info"]
    snapshot = row["snapshot"]

    assert len(list(env)) == 1
    assert info["synthetic"] is True
    assert snapshot["meta"]["source"] == "ce-demo-authored"
    assert info["cluster_count"] == 2
    assert len(snapshot["participants"]) == 62
    assert len(snapshot["statements"]) == 30
    assert len(snapshot["votes"]) == 62
    assert {len(row) for row in snapshot["votes"]} == {30}
    assert len(held_out) == 3
    assert env.config.data_path is None
    state = score_row(env, row, held_out)
    assert state["reward"] == 1.0
    assert state["rewards"]["probability_reward"] == 1.0
    assert state["metrics"]["vote_accuracy"] == 1.0
    assert state["metrics"]["original_snapshot_visible_prior_brier"] > 0.0


def test_ce_demo_task_snapshots_omit_values_derived_from_unmasked_votes() -> None:
    source = json.loads(BUNDLED_CE_DEMO_PATH.read_text(encoding="utf-8"))
    assert "stats" in source
    assert all(cluster["center"] for cluster in source["clusters"])

    native_row = task_rows(load_environment(split="ce-demo", masked_vote_count=8))[0]
    legacy_row = load_legacy_environment(split="ce-demo", masked_vote_count=8)
    legacy_snapshot = json.loads(legacy_row.get_eval_dataset()[0]["snapshot"])

    assert len(native_row["answer"]) == 8
    for snapshot in (native_row["snapshot"], legacy_snapshot):
        assert "stats" not in snapshot
        assert [cluster["center"] for cluster in snapshot["clusters"]] == [[], []]
        assert [cluster["member_indices"] for cluster in snapshot["clusters"]] == [
            cluster["member_indices"] for cluster in source["clusters"]
        ]


def test_load_environment_rejects_unmasked_ce_demo_by_default() -> None:
    data_path = DATA_DIR / "eval_ce_demo.jsonl"

    with pytest.raises(ValueError) as exc_info:
        list(load_environment(data_path=data_path))

    message = str(exc_info.value)
    assert str(data_path) in message
    assert "masked_vote_count=N" in message
    assert "pre-masked data" in message


def test_load_environment_keeps_unicode_line_separators_inside_rows(
    tmp_path: Path,
) -> None:
    snapshot = orientation_snapshot()
    snapshot["statements"][0]["text"] = "Statement\u2028A\u2029B\u0085C"
    data_path = tmp_path / "separators.jsonl"
    data_path.write_text(
        json.dumps(snapshot, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    row = task_rows(load_environment(data_path=data_path))[0]

    assert row["snapshot"]["statements"][0]["text"] == "Statement\u2028A\u2029B\u0085C"


def test_load_environment_rejects_transposed_votes(tmp_path: Path) -> None:
    snapshot = orientation_snapshot()
    snapshot["votes"] = [
        list(statement_votes)
        for statement_votes in zip(*snapshot["votes"], strict=True)
    ]
    data_path = write_snapshot_jsonl(tmp_path, snapshot)

    with pytest.raises(ValueError) as exc_info:
        list(load_environment(data_path=data_path))

    message = str(exc_info.value)
    assert "invalid snapshot dimensions" in message
    assert "session_id=orientation-test" in message
    assert "votes rows=3 participants=2" in message
    assert "votes row_lengths=0:2,1:2,2:2 statements=3" in message


def test_load_environment_rejects_nonpositional_statement_indices(
    tmp_path: Path,
) -> None:
    snapshot = orientation_snapshot()
    snapshot["statements"][1]["index"] = 2
    snapshot["statements"][2]["index"] = 1
    data_path = write_snapshot_jsonl(tmp_path, snapshot)

    with pytest.raises(ValueError) as exc_info:
        list(load_environment(data_path=data_path))

    message = str(exc_info.value)
    assert f"{data_path}:1" in message
    assert "session_id=orientation-test" in message
    assert "statements indices=1:2,2:1 expected positional" in message


def test_load_environment_rejects_cluster_assignment_length_mismatch(
    tmp_path: Path,
) -> None:
    snapshot = orientation_snapshot()
    snapshot["clusters"] = [0]
    data_path = write_snapshot_jsonl(tmp_path, snapshot)

    with pytest.raises(ValueError) as exc_info:
        list(load_environment(data_path=data_path))

    assert "clusters=1 participants=2" in str(exc_info.value)


@pytest.mark.parametrize(
    ("mutate", "expected_message"),
    [
        (
            lambda snapshot: snapshot["masked_cells"].__setitem__(0, [99, 1]),
            "out-of-bounds masked cell",
        ),
        (
            lambda snapshot: snapshot["masked_cells"].__setitem__(0, [0.0, 1]),
            "masked cell indices must be integers",
        ),
        (
            lambda snapshot: snapshot["held_out"].__setitem__("0,1", 1.9),
            "invalid held-out vote",
        ),
        (
            lambda snapshot: snapshot["votes"][0].__setitem__(0, True),
            "invalid vote at 0,0",
        ),
        (
            lambda snapshot: snapshot["votes"][0].__setitem__(1, 0),
            "masked vote 0,1 must be null",
        ),
        (
            lambda snapshot: snapshot["clusters"].__setitem__(0, 0.5),
            "cluster assignments must be integer or non-empty string IDs",
        ),
    ],
)
def test_load_environment_rejects_semantically_invalid_snapshots(
    tmp_path: Path,
    mutate: Any,
    expected_message: str,
) -> None:
    snapshot = orientation_snapshot()
    mutate(snapshot)
    data_path = write_snapshot_jsonl(tmp_path, snapshot)

    with pytest.raises(ValueError, match=expected_message):
        list(load_environment(data_path=data_path))


def test_load_environment_rejects_mask_label_disagreement(tmp_path: Path) -> None:
    snapshot = orientation_snapshot()
    snapshot["held_out"] = {"1,2": 0}
    data_path = write_snapshot_jsonl(tmp_path, snapshot)

    with pytest.raises(ValueError, match="held_out must match masked_cells"):
        list(load_environment(data_path=data_path))


def test_custom_human_path_validates_then_applies_deterministic_masking(
    tmp_path: Path,
) -> None:
    data_path = write_snapshot_jsonl(tmp_path, human_snapshot())

    rows = task_rows(load_environment(data_path=data_path, masked_vote_count=2))

    assert len(rows) == 1
    assert rows[0]["info"]["synthetic"] is False
    assert len(rows[0]["answer"]) == 2
    assert len(rows[0]["snapshot"]["masked_cells"]) == 2


@pytest.mark.parametrize(
    "claim", ["synthetic-flag", "respelled-source", "governance-fields"]
)
def test_rows_claiming_context_engine_origin_get_human_checks(
    tmp_path: Path, claim: str
) -> None:
    snapshot = human_snapshot()
    snapshot["meta"]["synthetic"] = True
    if claim == "respelled-source":
        # Only the source names Context Engine; no governance field is present.
        snapshot["meta"] = {
            "synthetic": True,
            "source": " Context_Engine_Session",
            "k_anonymity": 5,
            "seed": 42,
        }
    elif claim == "governance-fields":
        snapshot["meta"]["source"] = "seeded-generator"
    data_path = write_snapshot_jsonl(tmp_path, snapshot)

    with pytest.raises(ValueError, match="human snapshot governance validation failed"):
        list(load_environment(data_path=data_path, masked_vote_count=1))


def test_loader_rejects_rows_with_repeated_json_keys(tmp_path: Path) -> None:
    snapshot = human_snapshot()
    synthetic_meta = json.dumps({"synthetic": True, "k_anonymity": 5})
    data_path = tmp_path / "duplicate.jsonl"
    data_path.write_text(
        json.dumps(snapshot)[:-1] + ',"meta":' + synthetic_meta + "}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate JSON key 'meta'"):
        list(load_environment(data_path=data_path, masked_vote_count=1))


def test_custom_human_path_enforces_shared_governance_metadata(
    tmp_path: Path,
) -> None:
    snapshot = human_snapshot()
    snapshot["meta"]["redistribution_rights_approved"] = False
    data_path = write_snapshot_jsonl(tmp_path, snapshot)

    with pytest.raises(ValueError) as exc_info:
        list(load_environment(data_path=data_path, masked_vote_count=1))

    message = str(exc_info.value)
    assert f"{data_path}:1" in message
    assert "human snapshot governance validation failed" in message
    assert "redistribution_rights_approved must be true" in message


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"predictions":{"0,1":1,"2,3":0}}\n```\n',
        '```\n{"predictions":{"0,1":1,"2,3":0}}\n```',
        '```JSON\n{"predictions":{"0,1":1,"2,3":0}}```',
    ],
)
def test_parser_accepts_one_fenced_json_object(text: str) -> None:
    parsed = PredictionJsonParser().parse(text)

    assert parsed == {"predictions": {"0,1": 1, "2,3": 0}}


@pytest.mark.parametrize(
    "text",
    [
        'Here you go:\n```json\n{"predictions":{"0,1":1}}\n```',
        '```json\n{"predictions":{"0,1":1}}\n```\nDone.',
        '```json\n{"predictions":{"0,1":1}}\n```\n```json\n{"predictions":{}}\n```',
        '```python\n{"predictions":{"0,1":1}}\n```',
        '```j\u017fon\n{"predictions":{"0,1":1}}\n```',
    ],
)
def test_parser_rejects_fences_with_prose_or_extra_blocks(text: str) -> None:
    assert PredictionJsonParser().parse(text) == {}


def test_parser_strips_unicode_whitespace_inside_a_fence() -> None:
    text = '```json\n\u00a0{"predictions":{"0,1":1}}\u3000\n```'

    assert PredictionJsonParser().parse(text) == {"predictions": {"0,1": 1}}


def test_one_fenced_exact_forecast_scores_like_raw_json() -> None:
    env = load_environment()
    row = task_rows(env)[0]

    raw = score_row(env, row, row["answer"])
    fenced = score_row(env, row, row["answer"], fence=True)

    assert fenced["reward"] == raw["reward"] == 1.0


def test_parser_rejects_prose_wrapped_object() -> None:
    parser = PredictionJsonParser()

    parsed = parser.parse(
        'I considered {} first. Final answer: {"predictions":{"0,1":1}}'
    )

    assert parsed == {}


def test_parser_rejects_multiple_json_objects() -> None:
    parser = PredictionJsonParser()

    parsed = parser.parse('{"draft":true} then {"final":true}')

    assert parsed == {}


def test_parser_rejects_excessive_json_nesting_without_crashing() -> None:
    parser = PredictionJsonParser()
    completion = '{"predictions":' + "[" * 10_000 + "]" * 10_000 + "}"

    assert parser.parse(completion) == {}


def test_parser_rejects_oversized_completion() -> None:
    parser = PredictionJsonParser()
    completion = "x" * 70_000 + '{"predictions":{"0,1":1}}'

    assert parser.parse(completion) == {}


def test_parser_accepts_valid_127_cell_probability_response() -> None:
    parser = PredictionJsonParser()
    labels = (1, -1, 0)
    answer = {f"0,{index}": labels[index % len(labels)] for index in range(127)}
    predictions = probability_predictions(answer)
    completion = json.dumps({"predictions": predictions}, sort_keys=True)

    assert parser.parse(completion) == {"predictions": predictions}
    assert score_probability_predictions(predictions, answer) == 1.0
    assert (
        asyncio.run(
            probability_reward(
                [{"role": "assistant", "content": completion}], answer, parser
            )
        )
        == 1.0
    )


def test_cell_keys_ignore_whitespace_for_point_and_brier_scores() -> None:
    parser = PredictionJsonParser()
    completion = [
        {
            "role": "assistant",
            "content": json.dumps(
                {"predictions": {"0, 5": {"agree": 1.0, "disagree": 0.0, "pass": 0.0}}}
            ),
        }
    ]

    accuracy = asyncio.run(vote_accuracy(completion, {"0,5": 1}, parser))
    brier_score = asyncio.run(brier(completion, {"0,5": 1}, parser))
    reward = asyncio.run(probability_reward(completion, {"0,5": 1}, parser))

    assert accuracy == 1.0
    assert brier_score == 0.0
    assert reward == 1.0


def test_rubric_scores_perfect_completion_at_one() -> None:
    env = load_environment()
    row = task_rows(env)[0]
    held_out = row["answer"]

    state = score_row(env, row, held_out)

    assert state["reward"] == 1.0
    assert state["rewards"]["probability_reward"] == 1.0
    assert state["metrics"]["vote_accuracy"] == 1.0
    assert state["metrics"]["brier"] == 0.0
    assert state["metrics"]["original_snapshot_visible_prior_brier"] > 0.0


def test_rubric_scores_all_wrong_completion_at_zero() -> None:
    env = load_environment()
    row = task_rows(env)[0]
    held_out = row["answer"]
    wrong_predictions = {
        cell_id: wrong_vote(vote) for cell_id, vote in held_out.items()
    }

    state = score_row(env, row, wrong_predictions)

    assert state["reward"] == 0.0
    assert state["rewards"]["probability_reward"] == 0.0
    assert state["metrics"]["vote_accuracy"] == 0.0
    assert state["metrics"]["brier"] == 1.0
    assert state["metrics"]["original_snapshot_visible_prior_brier"] > 0.0


def test_snapshot_visible_prior_brier_matches_reference_forecast_loss() -> None:
    env = load_environment()
    row = task_rows(env)[0]
    held_out = row["answer"]
    prior = row["info"]["snapshot_visible_prior"]
    reference_predictions = {cell_id: prior for cell_id in held_out}

    assert prior == snapshot_visible_class_prior(row["snapshot"])
    state = score_row(env, row, reference_predictions)
    assert state["metrics"]["brier"] == pytest.approx(
        state["metrics"]["original_snapshot_visible_prior_brier"]
    )


def test_hard_label_response_is_rejected_by_probability_contract() -> None:
    env = load_environment()
    row = task_rows(env)[0]
    task = next(task for task in env if task.data.idx == row["idx"])
    trace = vf.Trace(
        task=vf.TraceTask(type=type(task).__name__, data=task.data),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=[
            vf.MessageNode(
                message=vf.AssistantMessage(
                    content=json.dumps({"predictions": row["answer"]})
                ),
                sampled=True,
            )
        ],
    )

    asyncio.run(task.score(trace))

    assert trace.reward == 0.0
    assert trace.metrics["vote_accuracy"] == 0.0
    assert trace.metrics["brier"] == 1.0
    assert trace.metrics["original_snapshot_visible_prior_brier"] > 0.0


def test_brier_scores_correct_probability_vector() -> None:
    score = score_brier_prediction({"agree": 0.8, "disagree": 0.1, "pass": 0.1})

    assert isclose(score, 0.03, abs_tol=1e-12)


def test_brier_scores_perfect_one_hot_probability_vector() -> None:
    score = score_brier_prediction({"agree": 1.0, "disagree": 0.0, "pass": 0.0})

    assert score == 0.0


def test_brier_scores_uniform_probability_vector() -> None:
    score = score_brier_prediction({"agree": 1 / 3, "disagree": 1 / 3, "pass": 1 / 3})

    # The conventional 2/3 multiclass score is divided by two.
    assert isclose(score, 1 / 3, abs_tol=1e-12)


def test_brier_invalid_probability_mapping_fails_the_response_contract() -> None:
    score = score_brier_prediction({"agree": 0.8, "disagree": -0.1, "pass": 0.3})

    assert score == 1.0


@pytest.mark.parametrize(
    "invalid_value",
    ["0.8", True, None, [], {}, 10**4000, nan, inf],
    ids=(
        "numeric-string",
        "boolean",
        "null",
        "array",
        "object",
        "huge-integer",
        "nan",
        "infinity",
    ),
)
def test_probability_contract_rejects_malformed_numeric_values(
    invalid_value: object,
) -> None:
    prediction = {"agree": invalid_value, "disagree": 0.1, "pass": 0.1}

    assert score_probability_predictions({"0,1": prediction}, {"0,1": 1}) == 0.0
    assert score_brier_prediction(prediction) == 1.0


def test_probability_contract_rejects_finite_components_with_nonfinite_total() -> None:
    prediction = {"agree": 1e308, "disagree": 1e308, "pass": 1e308}

    assert score_probability_predictions({"0,1": prediction}, {"0,1": 1}) == 0.0
    assert score_brier_prediction(prediction) == 1.0


def test_probability_argmax_ties_use_canonical_order_not_mapping_order() -> None:
    for label_order in permutations(("agree", "disagree", "pass")):
        prediction = {label: 1.0 for label in label_order}

        assert coerce_probability_vote(prediction) == 1


def test_primary_reward_prefers_better_calibration_with_same_argmax() -> None:
    answer = {"0,1": 1}
    confident = {"0,1": {"agree": 0.8, "disagree": 0.1, "pass": 0.1}}
    uncertain = {"0,1": {"agree": 0.4, "disagree": 0.3, "pass": 0.3}}

    confident_reward = score_probability_predictions(confident, answer)
    uncertain_reward = score_probability_predictions(uncertain, answer)

    assert confident_reward == pytest.approx(0.97)
    assert confident_reward > uncertain_reward


@pytest.mark.parametrize(
    "predictions",
    [
        {"0,1": {"agree": 1.0, "disagree": 0.0, "pass": 0.0}},
        {
            "0,1": {"agree": 1.0, "disagree": 0.0, "pass": 0.0},
            "1,2": {"agree": 0.0, "disagree": 1.0, "pass": 0.0},
            "9,9": {"agree": 0.0, "disagree": 0.0, "pass": 1.0},
        },
        {
            "0,1": {"agree": 1.0, "disagree": 0.0, "pass": 0.0},
            "0, 1": {"agree": 1.0, "disagree": 0.0, "pass": 0.0},
            "1,2": {"agree": 0.0, "disagree": 1.0, "pass": 0.0},
        },
    ],
    ids=("missing", "extra", "duplicate-normalized-key"),
)
def test_primary_reward_requires_exact_prediction_key_set(
    predictions: dict[str, Any],
) -> None:
    answer = {"0,1": 1, "1,2": -1}

    assert score_probability_predictions(predictions, answer) == 0.0


@pytest.mark.parametrize(
    "completion_text",
    [
        (
            '{"predictions":{"0,1":{"agree":0,"disagree":1,"pass":0}},'
            '"predictions":{"0,1":{"agree":1,"disagree":0,"pass":0}}}'
        ),
        (
            '{"predictions":{"0,1":{"agree":0,"disagree":1,"pass":0},'
            '"0,1":{"agree":1,"disagree":0,"pass":0}}}'
        ),
        ('{"predictions":{"0,1":{"agree":0,"agree":1,"disagree":0,"pass":0}}}'),
    ],
    ids=("duplicate-root-key", "duplicate-cell-key", "duplicate-class-key"),
)
def test_probability_contract_rejects_duplicate_raw_json_keys(
    completion_text: str,
) -> None:
    completion = [{"role": "assistant", "content": completion_text}]
    parser = PredictionJsonParser()

    assert asyncio.run(probability_reward(completion, {"0,1": 1}, parser)) == 0.0
    assert asyncio.run(brier(completion, {"0,1": 1}, parser)) == 1.0


def test_probability_contract_rejects_extra_top_level_keys() -> None:
    completion = [
        {
            "role": "assistant",
            "content": (
                '{"predictions":{"0,1":{"agree":1,"disagree":0,"pass":0}},'
                '"unscored_metadata":true}'
            ),
        }
    ]
    parser = PredictionJsonParser()

    assert asyncio.run(probability_reward(completion, {"0,1": 1}, parser)) == 0.0
    assert asyncio.run(brier(completion, {"0,1": 1}, parser)) == 1.0


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_probability_contract_rejects_nonstandard_json_constants(
    constant: str,
) -> None:
    completion = [
        {
            "role": "assistant",
            "content": (
                '{"predictions":{"0,1":{"agree":'
                f'{constant},"disagree":0,"pass":0}}}}'
            ),
        }
    ]
    parser = PredictionJsonParser()

    assert asyncio.run(probability_reward(completion, {"0,1": 1}, parser)) == 0.0
    assert asyncio.run(brier(completion, {"0,1": 1}, parser)) == 1.0


def test_masked_vote_count_knob_changes_held_out_count() -> None:
    env = load_environment(masked_vote_count=3, min_cluster_count=2)
    row = task_rows(env)[0]

    assert len(row["answer"]) == 3


def test_masked_vote_selection_is_repeatable() -> None:
    data_path = DATA_DIR / "eval_ce_demo.jsonl"

    first = load_environment(data_path=data_path, masked_vote_count=8)
    second = load_environment(data_path=data_path, masked_vote_count=8)

    first_snapshot = task_rows(first)[0]["snapshot"]
    second_snapshot = task_rows(second)[0]["snapshot"]
    assert first_snapshot["masked_cells"] == second_snapshot["masked_cells"]


def test_masked_vote_selection_spreads_across_participants() -> None:
    data_path = DATA_DIR / "eval_ce_demo.jsonl"
    source = json.loads(data_path.read_text(encoding="utf-8").splitlines()[0])
    first_eight_sorted = [
        [participant_index, statement_index]
        for participant_index, row in enumerate(source["votes"])
        for statement_index, vote in enumerate(row)
        if vote in {-1, 0, 1}
    ][:8]

    env = load_environment(data_path=data_path, masked_vote_count=8)
    snapshot = task_rows(env)[0]["snapshot"]
    selected = snapshot["masked_cells"]

    assert len({participant_index for participant_index, _ in selected}) > 1
    assert selected != first_eight_sorted


def test_masked_vote_count_zero_masks_no_cells_and_scores() -> None:
    env = load_environment(masked_vote_count=0, min_cluster_count=2)
    assert_env_rows_have_no_masks(env)

    row = task_rows(env)[0]
    state = score_row(env, row, {})

    assert state["reward"] == 0.0
    assert state["rewards"]["probability_reward"] == 0.0
    assert state["metrics"]["vote_accuracy"] == 0.0
    assert state["metrics"]["brier"] == 0.0


def test_masked_vote_count_negative_masks_no_cells() -> None:
    env = load_environment(masked_vote_count=-10, min_cluster_count=2)

    assert_env_rows_have_no_masks(env)


def test_masked_vote_count_huge_caps_at_candidate_pool() -> None:
    masked = apply_masked_vote_count(mask_count_snapshot(), 1_000)

    assert len(masked["held_out"]) == 4
    assert set(masked["held_out"]) == {"0,0", "0,1", "1,0", "1,1"}
    assert {tuple(cell) for cell in masked["masked_cells"]} == {
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    }
    assert all(vote is None for row in masked["votes"] for vote in row)


def test_file_masked_cells_keep_selection_precedence() -> None:
    masked = apply_masked_vote_count(mask_count_snapshot(), 1)

    assert masked["masked_cells"] == [[0, 1]]
    assert masked["held_out"] == {"0,1": -1}


def score_row(
    env: CommonGroundPredictTaskset,
    row: dict[str, Any],
    predictions: dict[str, Any],
    *,
    fence: bool = False,
) -> dict[str, Any]:
    task = next(task for task in env if task.data.idx == row["idx"])
    content = json.dumps(
        {"predictions": probability_predictions(predictions)}, sort_keys=True
    )
    if fence:
        content = f"```json\n{content}\n```"
    trace = vf.Trace(
        task=vf.TraceTask(type=type(task).__name__, data=task.data),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=[
            vf.MessageNode(
                message=vf.AssistantMessage(content=content),
                sampled=True,
            )
        ],
    )
    asyncio.run(task.score(trace))
    return {
        "reward": trace.reward,
        "rewards": {
            name: reward.score
            for name, reward in trace.rewards.items()
            if reward is not None
        },
        "metrics": trace.metrics,
        "task": trace.task.data.model_dump(mode="json"),
    }


def score_legacy_row(
    env: legacy_vf.SingleTurnEnv,
    row: dict[str, Any],
    predictions: dict[str, Any],
) -> State:
    task = {key: row[key] for key in CANONICAL_TASK_COLUMNS if key in row}
    state = State.for_task(task)
    state["completion"] = [
        {
            "role": "assistant",
            "content": json.dumps(
                {"predictions": probability_predictions(predictions)}, sort_keys=True
            ),
        }
    ]
    asyncio.run(env.rubric.score_rollout(state))
    return state


def score_brier_prediction(prediction: dict[Any, Any]) -> float:
    completion = [
        {
            "role": "assistant",
            "content": json.dumps({"predictions": {"0,1": prediction}}, sort_keys=True),
        }
    ]
    return asyncio.run(brier(completion, {"0,1": 1}, PredictionJsonParser()))


def score_probability_predictions(
    predictions: dict[str, Any], answer: dict[str, int]
) -> float:
    completion = [
        {
            "role": "assistant",
            "content": json.dumps({"predictions": predictions}, sort_keys=True),
        }
    ]
    return asyncio.run(probability_reward(completion, answer, PredictionJsonParser()))


def probability_predictions(predictions: dict[str, Any]) -> dict[str, Any]:
    """Convert point-label test fixtures to the 0.3.0 probability contract."""

    labels = {1: "agree", -1: "disagree", 0: "pass"}
    converted: dict[str, Any] = {}
    for cell_id, prediction in predictions.items():
        if isinstance(prediction, dict):
            converted[cell_id] = prediction
            continue
        label = labels[int(prediction)]
        converted[cell_id] = {
            candidate: float(candidate == label)
            for candidate in ("agree", "disagree", "pass")
        }
    return converted


def prompt_statement_texts(prompt: str) -> list[str]:
    """Extract the indexed statement text block from a rendered prompt."""

    statement_block = prompt.split("Statements:\n", 1)[1].split("\n\n", 1)[0]
    return [line.split(": ", 1)[1] for line in statement_block.splitlines()]


def assert_env_rows_have_no_masks(env: CommonGroundPredictTaskset) -> None:
    for row in task_rows(env):
        snapshot = row["snapshot"]
        info = row["info"]

        assert row["answer"] == {}
        assert "held_out" not in snapshot
        assert snapshot["masked_cells"] == []
        assert info["masked_vote_count"] == 0


def mask_count_snapshot() -> dict[str, Any]:
    return {
        "session_id": "mask-count-test",
        "statements": [
            {"index": 0, "text": "Statement A"},
            {"index": 1, "text": "Statement B"},
        ],
        "votes": [
            [1, None],
            [0, -1],
        ],
        "masked_cells": [[0, 1]],
        "held_out": {"0,1": -1},
        "clusters": [0, 1],
        "meta": {"synthetic": True},
    }


def orientation_snapshot() -> dict[str, Any]:
    return {
        "session_id": "orientation-test",
        "statements": [
            {"index": 0, "text": "Statement A"},
            {"index": 1, "text": "Statement B"},
            {"index": 2, "text": "Statement C"},
        ],
        "participants": ["p0", "p1"],
        "votes": [
            [1, None, -1],
            [-1, 1, 0],
        ],
        "masked_cells": [[0, 1]],
        "held_out": {"0,1": 0},
        "clusters": [0, 1],
        "meta": {"synthetic": True},
    }


def human_snapshot() -> dict[str, Any]:
    participants = [f"p{index:03d}" for index in range(10)]
    votes = [[1, -1] if index % 2 == 0 else [-1, 1] for index in range(10)]
    return {
        "session_id": "reviewed-session",
        "statements": [
            {"index": 0, "text": "Fund the pilot."},
            {"index": 1, "text": "Publish the aggregate results."},
        ],
        "participants": participants,
        "votes": votes,
        "masked_cells": [],
        "held_out": {},
        "clusters": [
            {
                "id": 0,
                "members": participants[:5],
                "member_indices": list(range(5)),
                "center": [],
            },
            {
                "id": 1,
                "members": participants[5:],
                "member_indices": list(range(5, 10)),
                "center": [],
            },
        ],
        "stats": {
            "comment": [
                {
                    "commentIndex": index,
                    "agrees": 5,
                    "disagrees": 5,
                    "unsure": 0,
                    "total": 10,
                    "responded": 10,
                    "extremity": None,
                    "divisiveness": None,
                }
                for index in range(2)
            ]
        },
        "meta": {
            "synthetic": False,
            "k_anonymity": 5,
            "source": "context-engine-session",
            "seed": 42,
            "consent_scope": "public-benchmark",
            "redistribution_rights_approved": True,
            "schema_version": "commonground-human-snapshot-v2",
            "exporter_version": "1.2.0",
            "source_commit": "a" * 40,
            "privacy_review": {
                "attested": True,
                "reviewed_at": "2026-08-26",
                "checks": [
                    "direct-identifiers",
                    "free-text",
                    "participant-pseudonyms",
                ],
            },
        },
    }


def write_snapshot_jsonl(tmp_path: Path, snapshot: dict[str, Any]) -> Path:
    data_path = tmp_path / "snapshot.jsonl"
    data_path.write_text(json.dumps(snapshot, sort_keys=True) + "\n", encoding="utf-8")
    return data_path


def dataset_rows_bytes(dataset: Any) -> bytes:
    """Serialize dataset rows canonically for byte-level comparisons."""

    lines = [
        json.dumps(dict(row), sort_keys=True, separators=(",", ":")) for row in dataset
    ]
    return ("\n".join(lines) + "\n").encode()


def task_rows(env: CommonGroundPredictTaskset) -> list[dict[str, Any]]:
    return [task.data.model_dump(mode="json") for task in env]


def wrong_vote(vote: int) -> int:
    if vote == 1:
        return -1
    return 1
