from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from agent_memory_benchmark.benchmark import runner
from agent_memory_benchmark.benchmark.models import (
    AnswerRecord,
    ExperimentMetadata,
    append_jsonl,
    read_jsonl,
)
from agent_memory_benchmark.datasets.models import (
    ContextMessage,
    DatasetExample,
    QAPair,
    Session,
)
from agent_memory_benchmark.memory import QueryResult, TokenUsage


def _answer(**overrides: Any) -> AnswerRecord:
    values = {
        "example_idx": 2,
        "question_id": "q-2",
        "dataset": "LongMemEval",
        "split": "oracle",
        "provider": "fake",
        "question": "Where?",
        "ground_truth": "Home",
        "predicted_answer": "At home",
        "prompt": [{"role": "user", "content": "Where?"}],
        "question_type": "single-session-user",
        "metadata": {"source": "fixture"},
        "token_usage": {"total_tokens": 3},
    }
    values.update(overrides)
    return AnswerRecord(**values)


def test_result_jsonl_roundtrip_preserves_nested_metadata(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    record = _answer(metadata={"nested": {"values": [1, "two"]}})
    second = _answer(question_id="q-3", example_idx=3)

    append_jsonl(path, record)
    append_jsonl(path, second)
    loaded = read_jsonl(path, AnswerRecord)

    assert loaded == [record, second]
    assert json.loads(path.read_text().splitlines()[0])["metadata"]["nested"][
        "values"
    ] == [1, "two"]


@pytest.mark.parametrize(
    "contents",
    [
        '{"not": "closed"\n',
        '{"example_idx": 1, "unexpected": true}\n',
        "\n" + json.dumps({"example_idx": 1}) + "\n",
    ],
)
def test_result_jsonl_rejects_invalid_rows_with_line_number(
    tmp_path: Path, contents: str
) -> None:
    path = tmp_path / "answers.jsonl"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=r"answers\.jsonl:[12]"):
        read_jsonl(path, AnswerRecord)


def test_experiment_metadata_save_load_is_atomic_and_complete(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    metadata = ExperimentMetadata(
        run_name="local",
        benchmark="longmemeval-v1",
        provider="fake",
        benchmark_config={"split": "oracle"},
        provider_params={"threshold": 0.5},
        provider_metadata={"version": "test"},
    )

    metadata.save(path)
    loaded = ExperimentMetadata.load(path)

    assert loaded == metadata
    assert not path.with_suffix(".json.tmp").exists()
    assert json.loads(path.read_text())["provider_metadata"] == {"version": "test"}


class FakeStore:
    constructed: ClassVar[list[str]] = []
    queried: ClassVar[list[str]] = []
    ingested: ClassVar[list[list[Session]]] = []
    resets: ClassVar[int] = 0

    def __init__(self, *, user_id: str, **kwargs: Any) -> None:
        self.user_id = user_id
        self.kwargs = kwargs
        self.usage = TokenUsage()
        self.constructed.append(user_id)

    async def __aenter__(self) -> FakeStore:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def reset(self) -> None:
        type(self).resets += 1
        self.usage = TokenUsage()

    async def ingest(self, sessions: list[Session]) -> None:
        self.ingested.append(sessions)

    async def wait_for_extraction(self) -> list[str]:
        return ["fixture memory"]

    async def query(
        self, question: str, *, question_date: str | None = None
    ) -> QueryResult:
        self.queried.append(question)
        self.usage.query_llm_prompt_tokens += 2
        return QueryResult(
            answer=f"answer for {question}",
            prompt=[{"role": "user", "content": question}],
            retrieval_latency_ms=1.5,
            llm_prompt_tokens=2,
            llm_completion_tokens=1,
        )

    def get_token_usage(self) -> TokenUsage:
        return self.usage

    def get_store_metadata(self) -> dict[str, str]:
        return {"kind": "fake"}


def _examples() -> list[DatasetExample]:
    session = Session(
        label="local",
        messages=[ContextMessage("user", "Remember this")],
    )
    return [
        DatasetExample(
            sessions=[session],
            qa_pairs=[
                QAPair(
                    question=f"question {index}",
                    answer=f"truth {index}",
                    question_id=f"q-{index}",
                )
            ],
            metadata={"question_date": "2026-01-01"},
        )
        for index in range(2)
    ]


def _resume_export(root: Path) -> None:
    runner._prepare_run(
        run_name="run",
        results_root=root,
        benchmark="longmemeval-v1",
        provider="fake",
        benchmark_config={},
        provider_params={},
    )


def test_resume_export_preserves_equivalent_rows(tmp_path: Path) -> None:
    run = tmp_path / "run"
    append_jsonl(run / "answers.jsonl", _answer())
    export = run / "hypotheses.jsonl"
    # Whitespace, field order and Windows line endings are not data loss.
    original = b'{"hypothesis":"At home","question_id":"q-2"}\r\n'
    export.write_bytes(original)
    before = export.stat()
    _resume_export(tmp_path)
    assert export.read_bytes() == original
    assert export.stat().st_ino == before.st_ino


@pytest.mark.parametrize("case", ["changed", "extra", "empty_answers", "corrupt"])
def test_resume_export_rejects_conflicts_without_replacing_data(
    tmp_path: Path, case: str
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    answers = run / "answers.jsonl"
    if case == "empty_answers":
        answers.touch()
    else:
        append_jsonl(answers, _answer())
    export = run / "hypotheses.jsonl"
    append_jsonl(export, {"question_id": "q-2", "hypothesis": "At home"})
    if case == "changed":
        export.write_bytes(export.read_bytes().replace(b"At home", b"redacted"))
    elif case == "extra":
        append_jsonl(export, {"question_id": "q-3", "hypothesis": "another"})
    elif case == "corrupt":
        export.write_bytes(b'{"unexpected":')
    before = export.read_bytes()
    with pytest.raises(ValueError, match="hypotheses.jsonl"):
        _resume_export(tmp_path)
    assert export.read_bytes() == before


def test_resume_export_repairs_split_utf8_and_preserves_permissions(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    append_jsonl(run / "answers.jsonl", _answer(predicted_answer="茶"))
    export = run / "hypotheses.jsonl"
    append_jsonl(export, {"question_id": "q-2", "hypothesis": "茶"})
    complete = export.read_bytes()
    export.write_bytes(complete[: complete.index("茶".encode()) + 1])
    export.chmod(0o600)
    mode = export.stat().st_mode
    unrelated = run / "hypotheses.jsonl.tmp"
    unrelated.write_bytes(b"unrelated")
    _resume_export(tmp_path)
    assert export.read_bytes() == complete
    assert export.stat().st_mode == mode
    assert unrelated.read_bytes() == b"unrelated"


def test_resume_export_preserves_original_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    append_jsonl(run / "answers.jsonl", _answer())
    export = run / "hypotheses.jsonl"
    export.write_bytes(b'{"question_id":')
    replace = Path.replace

    def interrupt(path: Path, target: Path) -> Path:
        if target == export:
            raise OSError("interrupted repair")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted repair"):
        _resume_export(tmp_path)
    assert export.read_bytes() == b'{"question_id":'
    assert {p.name for p in run.iterdir()} == {
        "answers.jsonl",
        "hypotheses.jsonl",
        "metadata.json",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "export", ["intact", "missing", "one_behind", "truncated", "no_separator"]
)
async def test_v1_runner_resumes_and_skips_completed_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, export: str
) -> None:
    class FakeAdapter:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def load(self) -> list[DatasetExample]:
            return _examples()

    FakeStore.constructed.clear()
    FakeStore.queried.clear()
    FakeStore.ingested.clear()
    FakeStore.resets = 0
    monkeypatch.setitem(runner.STORES, "fake", FakeStore)
    monkeypatch.setattr(runner, "LongMemEvalAdapter", FakeAdapter)

    kwargs = {
        "provider": "fake",
        "split": "oracle",
        "results_root": tmp_path,
        "run_name": "resume-me",
        "provider_params": {"mode": "local"},
        "retries": 1,
    }
    out_dir = await runner.run_longmemeval_v1(**kwargs)
    first_records = read_jsonl(out_dir / "answers.jsonl", AnswerRecord)
    path = out_dir / "hypotheses.jsonl"
    if export == "missing":
        path.unlink()
    elif export == "one_behind":
        # Interrupted after the second answer but before its hypothesis.
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    elif export == "no_separator":
        path.write_bytes(path.read_bytes().splitlines()[0])
    elif export == "truncated":
        path.write_bytes(path.read_bytes()[:-4])
    await runner.run_longmemeval_v1(**kwargs)
    resumed_records = read_jsonl(out_dir / "answers.jsonl", AnswerRecord)

    assert len(first_records) == 2
    assert resumed_records == first_records
    hypotheses = [
        json.loads(line)
        for line in (out_dir / "hypotheses.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert hypotheses == [
        {
            "question_id": record.question_id,
            "hypothesis": record.predicted_answer,
        }
        for record in first_records
    ]
    assert sorted(FakeStore.queried) == ["question 0", "question 1"]
    assert len(FakeStore.constructed) == 2
    assert all(record.memories == ["fixture memory"] for record in first_records)
    assert all(record.token_usage["total_tokens"] == 2 for record in first_records)
    metadata = ExperimentMetadata.load(out_dir / "metadata.json")
    assert metadata.num_answers == 2
    assert metadata.completed_at is not None
    assert metadata.provider_metadata == {"kind": "fake"}
    metadata.duration_seconds = 12.5
    metadata.save(out_dir / "metadata.json")
    await runner.run_longmemeval_v1(**kwargs)
    resumed_meta = ExperimentMetadata.load(out_dir / "metadata.json")
    assert resumed_meta.duration_seconds is not None
    assert resumed_meta.duration_seconds >= 12.5


@pytest.mark.asyncio
async def test_v1_runner_keeps_per_example_user_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeAdapter:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def load(self) -> list[DatasetExample]:
            return _examples()[:1]

    FakeStore.constructed.clear()
    monkeypatch.setitem(runner.STORES, "fake", FakeStore)
    monkeypatch.setattr(runner, "LongMemEvalAdapter", FakeAdapter)
    await runner.run_longmemeval_v1(
        provider="fake",
        split="oracle",
        results_root=tmp_path,
        run_name="isolated",
        provider_params={"user_id": "shared-user", "mode": "local"},
        retries=1,
    )
    assert FakeStore.constructed == ["benchmark-isolated-0"]


@pytest.mark.asyncio
async def test_v1_runner_resets_before_each_ingest_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FlakyStore(FakeStore):
        ingest_calls = 0

        async def ingest(self, sessions: list[Session]) -> None:
            type(self).ingest_calls += 1
            if type(self).ingest_calls == 1:
                raise RuntimeError("partial ingest")
            await super().ingest(sessions)

    class FakeAdapter:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def load(self) -> list[DatasetExample]:
            return _examples()[:1]

    async def no_sleep(*_args: object, **_kwargs: object) -> None:
        return None

    FakeStore.constructed.clear()
    FakeStore.resets = 0
    FlakyStore.ingest_calls = 0
    FlakyStore.resets = 0
    monkeypatch.setitem(runner.STORES, "fake", FlakyStore)
    monkeypatch.setattr(runner, "LongMemEvalAdapter", FakeAdapter)
    monkeypatch.setattr(runner.asyncio, "sleep", no_sleep)
    out_dir = await runner.run_longmemeval_v1(
        provider="fake",
        split="oracle",
        results_root=tmp_path,
        run_name="retry-ingest",
        retries=2,
    )
    assert FlakyStore.ingest_calls == 2
    assert FlakyStore.resets == 3
    assert read_jsonl(out_dir / "answers.jsonl", AnswerRecord)


@pytest.mark.asyncio
async def test_v1_runner_does_not_mark_complete_when_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class DirtyResetStore(FakeStore):
        fail_cleanup = True

        async def reset(self) -> None:
            type(self).resets += 1
            if type(self).fail_cleanup and type(self).resets >= 2:
                type(self).fail_cleanup = False
                raise RuntimeError("cleanup failed")
            self.usage = TokenUsage()

    class FakeAdapter:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def load(self) -> list[DatasetExample]:
            return _examples()[:1]

    FakeStore.constructed.clear()
    FakeStore.queried.clear()
    DirtyResetStore.resets = 0
    DirtyResetStore.fail_cleanup = True
    monkeypatch.setitem(runner.STORES, "fake", DirtyResetStore)
    monkeypatch.setattr(runner, "LongMemEvalAdapter", FakeAdapter)
    kwargs = {
        "provider": "fake",
        "split": "oracle",
        "results_root": tmp_path,
        "run_name": "cleanup-fail",
        "retries": 1,
    }
    first = await runner.run_longmemeval_v1(**kwargs)
    assert not (first / "answers.jsonl").exists()
    errors = (first / "errors.jsonl").read_text()
    assert "cleanup failed" in errors
    await runner.run_longmemeval_v1(**kwargs)
    assert read_jsonl(first / "answers.jsonl", AnswerRecord)


@pytest.mark.asyncio
async def test_v1_runner_rejects_resume_with_different_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class EmptyAdapter:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def load(self) -> list[DatasetExample]:
            return []

    monkeypatch.setitem(runner.STORES, "fake", FakeStore)
    monkeypatch.setattr(runner, "LongMemEvalAdapter", EmptyAdapter)
    await runner.run_longmemeval_v1(
        provider="fake",
        split="oracle",
        results_root=tmp_path,
        run_name="fixed",
        retries=1,
    )

    with pytest.raises(ValueError, match="different configuration"):
        await runner.run_longmemeval_v1(
            provider="fake",
            split="oracle",
            results_root=tmp_path,
            run_name="fixed",
            limit=1,
            retries=1,
        )


@pytest.mark.asyncio
async def test_memories_skips_inherited_extraction_wait() -> None:
    class SyncStore:
        listed = 0

        async def wait_for_extraction(self, **_kwargs: object) -> list[str]:
            return await self.list_memories()

        async def list_memories(self) -> list[str]:
            type(self).listed += 1
            return ["ready"]

    assert await runner._memories(SyncStore()) == ["ready"]
    assert SyncStore.listed == 1
