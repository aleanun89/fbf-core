"""Restoring a deleted study, using studies made by ``build_study_plan``.

The experiment row holds only representative policies, so it cannot prove that the
deleted plans belong to the incoming study. They must stay deleted.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from fbf.core.datasets import load_canonical_dataset
from fbf.core.domain.model.dataset import Dataset
from fbf.core.domain.model.money import Currency, Money
from fbf.core.execution import ExecutionOptions, execute_study_plan
from fbf.core.persistence.studies.sqlite import (
    AllocationPolicyCodec,
    DuplicateStudyError,
    ExperimentIdentity,
    PersistenceReconstructionContext,
    PlanNotFoundError,
    ResultsNotFoundError,
    SimulationResultCodec,
    SQLiteRepository,
    StudyNotFoundError,
    WithdrawalPolicyCodec,
    sqlite_repository,
)
from fbf.core.study import BuiltStudy, StudyConfiguration, build_study_plan

_DATA_DIR = Path("data/inputs/ern")
_IDENTITY = ExperimentIdentity(name="restore", revision="1.0")


@dataclass(frozen=True)
class _Loader:
    dataset: Dataset

    def load(self) -> Dataset:
        return self.dataset


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return load_canonical_dataset(_DATA_DIR)


@pytest.fixture(scope="module")
def context(dataset: Dataset) -> PersistenceReconstructionContext:
    return PersistenceReconstructionContext(
        dataset_loader=_Loader(dataset),
        policy_codecs={
            ("allocation", "AllocationPolicy"): AllocationPolicyCodec(),
            ("withdrawal", "WithdrawalPolicy"): WithdrawalPolicyCodec(),
        },
        simulation_result_codec=SimulationResultCodec(),
    )


def _study(
    dataset: Dataset, *, rates: tuple[float, ...] = (0.03,), **sections: Any
) -> BuiltStudy:
    config: dict[str, Any] = {
        "metadata": {"name": "restore", "version": "1.0", "description": "d"},
        "cohorts": {
            "horizon_years": [1],
            "start_date": "1990-01",
            "end_date": "1990-02",
        },
        "allocation_policy": {
            "type": "ConstantAllocationPolicy",
            "equity_allocation": [0.75],
        },
        "withdrawal_policy": {
            "type": "FixedRealWithdrawalPolicy",
            "withdrawal_rate": list(rates),
        },
        "final_value_target": [0.0],
        "expense_ratio": 0.0005,
        **sections,
    }
    return build_study_plan(
        StudyConfiguration.from_yaml(config),
        str(_DATA_DIR),
        Money(Decimal("1000000"), Currency.EUR),
        dataset=dataset,
    )


def _part52_study(dataset: Dataset, borrow_pct: float) -> BuiltStudy:
    return _study(
        dataset,
        withdrawal_policy={
            "type": "Part52WithdrawalPolicy",
            "withdrawal_rate": [0.03],
        },
        debt={
            "interest_rate": 0.004,
            "ltv_limit": 0.5,
            "ltv_enforcement": False,
            "borrow_pct": [borrow_pct],
            "drawdown_threshold": [0.2],
        },
    )


def _save_plan(
    repo: SQLiteRepository, study: BuiltStudy, context: PersistenceReconstructionContext
) -> tuple[str, str, str]:
    """Save and execute as every consumer does; return experiment, plan, result."""
    experiment_id = repo.save_experiment(
        _IDENTITY, study.experiment_definition, context
    )
    plan_id = repo.save_plan(study.plan, experiment_id, context)
    result = execute_study_plan(study, options=ExecutionOptions())
    result_id = repo.save_execution_result(plan_id, result, context, 1.0)
    return experiment_id, plan_id, result_id


def _parameters(plan: Any) -> list[tuple[Any, ...]]:
    """What tells the studies below apart, for a built or a loaded plan."""
    return [
        (
            unit.cohort.start_date,
            Decimal(str(unit.withdrawal_policy.withdrawal_rate)),
            unit.parameter_config.values.get("borrow_pct"),
            unit.expense_ratio,
        )
        for unit in plan.units
    ]


_StudyPair = Callable[[Dataset], tuple[BuiltStudy, BuiltStudy]]


@pytest.mark.parametrize(
    "build_pair",
    (
        lambda data: (
            _study(data, rates=(0.03, 0.04)),
            _study(data, rates=(0.03, 0.05)),
        ),
        lambda data: (_study(data), _study(data, expense_ratio=0.01)),
        lambda data: (_part52_study(data, 0.2), _part52_study(data, 0.4)),
        lambda data: (_study(data), _study(data)),
    ),
    ids=("later-withdrawal-rate", "expense-ratio", "part52-borrow-pct", "identical"),
)
def test_restore_lists_only_the_plan_saved_afterwards(
    tmp_path: Path,
    dataset: Dataset,
    context: PersistenceReconstructionContext,
    build_pair: _StudyPair,
) -> None:
    saved, incoming = build_pair(dataset)
    repo = SQLiteRepository(str(tmp_path / "r.db"))
    experiment_id, old_plan_id, _ = _save_plan(repo, saved, context)
    repo.logical_delete_experiment(_IDENTITY)

    restored_id = repo.save_experiment(
        _IDENTITY, incoming.experiment_definition, context
    )

    assert restored_id == experiment_id
    assert repo.list_plans_for_experiment(experiment_id) == []
    assert repo.find_plan_by_experiment(experiment_id) is None
    assert repo.get_export_data(experiment_id) is None
    assert [row["status"] for row in repo.list_experiments_with_plans()] == [None]

    plan_id = repo.save_plan(incoming.plan, experiment_id, context)
    result = execute_study_plan(incoming, options=ExecutionOptions())
    result_id = repo.save_execution_result(plan_id, result, context, 1.0)

    assert plan_id != old_plan_id
    listed = [row["plan_id"] for row in repo.list_plans_for_experiment(experiment_id)]
    assert listed == [plan_id]
    assert repo.find_plan_by_experiment(experiment_id) == plan_id
    assert repo.find_result_by_plan(plan_id) == result_id
    assert _parameters(repo.load_plan(plan_id, context)) == _parameters(incoming.plan)
    loaded = repo.load_execution_result(plan_id, context)
    assert [r.statistics for r in loaded.experiment_result.simulation_results] == [
        r.statistics for r in result.experiment_result.simulation_results
    ]


@pytest.mark.parametrize("restored", (False, True), ids=("deleted", "restored"))
def test_deleted_plan_is_hidden_from_every_query(
    tmp_path: Path,
    dataset: Dataset,
    context: PersistenceReconstructionContext,
    restored: bool,
) -> None:
    study = _study(dataset)
    repo = SQLiteRepository(str(tmp_path / "r.db"))
    experiment_id, plan_id, result_id = _save_plan(repo, study, context)
    running_plan_id = repo.save_plan(study.plan, experiment_id, context)
    running = repo.begin_execution(running_plan_id, len(study.plan.units), context)
    assert repo.get_cohort_horizon_grid(result_id, 0.75, 0.03) is not None

    repo.logical_delete_experiment(_IDENTITY)
    if restored:
        repo.save_experiment(_IDENTITY, study.experiment_definition, context)

    assert repo.list_plans_for_experiment(experiment_id) == []
    assert repo.find_plan_by_experiment(experiment_id) is None
    assert repo.get_export_data(experiment_id) is None
    with pytest.raises(StudyNotFoundError):
        repo.load_plan(plan_id, context)
    assert repo.find_result_by_plan(plan_id) is None
    assert repo.find_plan_by_result(result_id) is None
    assert repo.get_execution_result_metadata(plan_id) is None
    for identifier in (plan_id, result_id):
        with pytest.raises(ResultsNotFoundError):
            repo.load_execution_result(identifier, context)
    assert repo.get_result_statistics(result_id) is None
    assert repo.get_result_trajectory_percentiles(result_id) is None
    assert repo.get_available_parameters(result_id) is None
    assert repo.get_cohort_horizon_grid(result_id, 0.75, 0.03) is None
    assert repo.get_execution_attempt(running.result_id) is None
    assert repo.list_incomplete_executions() == []


def test_concurrent_restore_is_a_duplicate(
    tmp_path: Path,
    dataset: Dataset,
    context: PersistenceReconstructionContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another writer restores the study after this one saw it as deleted."""
    experiment = _study(dataset).experiment_definition
    path = str(tmp_path / "r.db")
    repo = SQLiteRepository(path)
    experiment_id = repo.save_experiment(_IDENTITY, experiment, context)
    repo.logical_delete_experiment(_IDENTITY)

    original = sqlite_repository._experiment_snapshot_from_object
    winners: list[str] = []

    def _lose_the_race(*args: Any) -> dict[str, Any]:
        monkeypatch.setattr(
            sqlite_repository, "_experiment_snapshot_from_object", original
        )
        other = SQLiteRepository(path)
        winners.append(other.save_experiment(_IDENTITY, experiment, context))
        return original(*args)

    monkeypatch.setattr(
        sqlite_repository, "_experiment_snapshot_from_object", _lose_the_race
    )

    with pytest.raises(DuplicateStudyError, match="already exists"):
        repo.save_experiment(_IDENTITY, experiment, context)

    assert winners == [experiment_id]


def _delete_before_next_write(
    repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Let another writer delete the study just before the next transaction."""
    connect = repo._connect_immediate

    def _delete_first() -> Any:
        monkeypatch.setattr(repo, "_connect_immediate", connect)
        SQLiteRepository(repo.db_path).logical_delete_experiment(_IDENTITY)
        return connect()

    monkeypatch.setattr(repo, "_connect_immediate", _delete_first)


def test_plan_is_not_attached_to_a_study_deleted_meanwhile(
    tmp_path: Path,
    dataset: Dataset,
    context: PersistenceReconstructionContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study = _study(dataset)
    repo = SQLiteRepository(str(tmp_path / "r.db"))
    experiment_id = repo.save_experiment(
        _IDENTITY, study.experiment_definition, context
    )
    _delete_before_next_write(repo, monkeypatch)

    with pytest.raises(StudyNotFoundError):
        repo.save_plan(study.plan, experiment_id, context)

    repo.save_experiment(_IDENTITY, study.experiment_definition, context)
    assert repo.list_plans_for_experiment(experiment_id) == []


@pytest.mark.parametrize("meanwhile", (False, True), ids=("before", "meanwhile"))
@pytest.mark.parametrize("streaming", (False, True), ids=("whole", "streaming"))
def test_deleted_plan_accepts_no_new_execution(
    tmp_path: Path,
    dataset: Dataset,
    context: PersistenceReconstructionContext,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    meanwhile: bool,
) -> None:
    study = _study(dataset)
    repo = SQLiteRepository(str(tmp_path / "r.db"))
    experiment_id = repo.save_experiment(
        _IDENTITY, study.experiment_definition, context
    )
    plan_id = repo.save_plan(study.plan, experiment_id, context)
    result = execute_study_plan(study, options=ExecutionOptions())
    if meanwhile:
        _delete_before_next_write(repo, monkeypatch)
    else:
        repo.logical_delete_experiment(_IDENTITY)

    with pytest.raises(PlanNotFoundError):
        if streaming:
            repo.begin_execution(plan_id, len(study.plan.units), context)
        else:
            repo.save_execution_result(plan_id, result, context, 1.0)

    with sqlite3.connect(repo.db_path) as conn:
        stored = conn.execute("SELECT COUNT(*) FROM execution_results").fetchone()[0]
    assert stored == 0


def test_execution_in_progress_can_finish_after_deletion(
    tmp_path: Path, dataset: Dataset, context: PersistenceReconstructionContext
) -> None:
    study = _study(dataset)
    repo = SQLiteRepository(str(tmp_path / "r.db"))
    experiment_id = repo.save_experiment(
        _IDENTITY, study.experiment_definition, context
    )
    plan_id = repo.save_plan(study.plan, experiment_id, context)
    results = execute_study_plan(
        study, options=ExecutionOptions()
    ).experiment_result.simulation_results
    attempt = repo.begin_execution(plan_id, len(results), context)
    repo.logical_delete_experiment(_IDENTITY)

    repo.append_execution_slice(
        attempt.result_id, attempt.attempt_id, 0, results, context
    )
    completed = repo.complete_execution(attempt.result_id, attempt.attempt_id, 1.0)

    assert completed.status == "completed"
    assert repo.find_result_by_plan(plan_id) is None
