"""Lossless persistence of policies and plan units, and strict study restoration.

Every test reads back through a repository reopened on the same file, so nothing
can be satisfied by in-memory state.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import sqlite3
from collections.abc import Iterator, Mapping
from dataclasses import MISSING, fields, replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

import fbf.core
from fbf.core.domain.model.asset import AssetClass
from fbf.core.domain.model.cash_flow import ExternalCashFlowSchedule
from fbf.core.domain.model.dataset import Dataset
from fbf.core.domain.model.market_snapshot import MarketSnapshot
from fbf.core.domain.model.money import Currency, Money
from fbf.core.domain.model.portfolio import AssetHolding, Portfolio
from fbf.core.domain.policies import (
    AllocationPolicy,
    AllocationPolicyType,
    BuyAndHoldAllocationPolicy,
    ConstantAllocationPolicy,
    ConstantWithdrawalPolicy,
    EscalatingWithdrawalPolicy,
    FixedRealWithdrawalPolicy,
    GlidepathAllocationPolicy,
    GlidepathCadence,
    Part49WithdrawalPolicy,
    WithdrawalFrequency,
    WithdrawalPolicy,
    WithdrawalPolicyType,
)
from fbf.core.domain.policies.part52_withdrawal import Part52WithdrawalPolicy
from fbf.core.execution.executor import ResearchExecutor
from fbf.core.execution.pipeline.simulation import (
    SimulationResult,
    SimulationStatistics,
    SimulationTimeline,
)
from fbf.core.execution.pipeline.simulation_context import SimulationContext
from fbf.core.persistence.studies.sqlite import (
    AllocationPolicyCodec,
    DuplicateStudyError,
    ExperimentIdentity,
    PersistenceReconstructionContext,
    SimulationResultCodec,
    SQLiteRepository,
    StudyNotFoundError,
    UnsupportedSerializationError,
    WithdrawalPolicyCodec,
)
from fbf.core.study.internal.cohort.specification import CohortSpecification
from fbf.core.study.internal.experiment.definition import ExperimentDefinition
from fbf.core.study.internal.parameter.configuration import ParameterConfiguration
from fbf.core.persistence.studies.sqlite.sqlite_repository import PolicyKind
from fbf.core.study.plan import PlannedSimulationUnit, ResearchPlan

_EQUITY = AssetClass(id="equity", name="Equity", description="Stocks")
_BOND = AssetClass(id="bond", name="Bond", description="Treasuries")
_START = date(2000, 1, 1)
_HORIZON = 13
_IDENTITY = ExperimentIdentity(name="lossless", revision="v1")

_CONSTANT = ConstantAllocationPolicy(Decimal("0.6"))
_FIXED_REAL = FixedRealWithdrawalPolicy(Decimal("0.04"))


def _snapshot(index: int) -> MarketSnapshot:
    return MarketSnapshot(
        date=date(2000 + index // 12, index % 12 + 1, 1),
        index_levels={
            _EQUITY: Decimal("100") + index,
            _BOND: Decimal("50") + index,
        },
        inflation=Decimal("0.001"),
        inflation_cumulative=Decimal("0.01"),
        is_ath=True,
        is_underwater=False,
        running_ath=Decimal("100") + index,
        cape=Decimal("21.5"),
    )


_DATASET = Dataset(snapshots=tuple(_snapshot(i) for i in range(24)), frequency="monthly")


def _context(dataset: Dataset = _DATASET) -> PersistenceReconstructionContext:
    class _Loader:
        def load(self) -> Dataset:
            return dataset

    return PersistenceReconstructionContext(
        dataset_loader=_Loader(),
        policy_codecs={
            ("allocation", "AllocationPolicy"): AllocationPolicyCodec(),
            ("withdrawal", "WithdrawalPolicy"): WithdrawalPolicyCodec(),
        },
        simulation_result_codec=SimulationResultCodec(),
    )


def _experiment(
    *,
    allocations: tuple[AllocationPolicy, ...] = (_CONSTANT,),
    withdrawals: tuple[WithdrawalPolicy, ...] = (_FIXED_REAL,),
    dataset: Dataset = _DATASET,
) -> ExperimentDefinition:
    return ExperimentDefinition(
        name=_IDENTITY.name,
        description="lossless persistence",
        dataset=dataset,
        horizon_months=_HORIZON,
        initial_wealth=Money(Decimal("1000000"), Currency.EUR),
        cohorts=(CohortSpecification(start_date=_START),),
        allocation_policies=allocations,
        withdrawal_policies=withdrawals,
    )


def _unit(
    allocation: AllocationPolicy = _CONSTANT,
    withdrawal: WithdrawalPolicy = _FIXED_REAL,
    parameters: Mapping[str, Any] | None = None,
) -> PlannedSimulationUnit:
    return PlannedSimulationUnit(
        cohort=CohortSpecification(start_date=_START),
        parameter_config=ParameterConfiguration(
            dict(parameters or {"withdrawal_rate": 0.04})
        ),
        allocation_policy=allocation,
        withdrawal_policy=withdrawal,
        initial_portfolio=Portfolio(
            (
                AssetHolding(_EQUITY, Decimal("6000.123456789")),
                AssetHolding(_BOND, Decimal("8000")),
            )
        ),
        dataset=_DATASET.slice(_START, _HORIZON),
        horizon_months=_HORIZON,
    )


def _save_and_reopen(
    db: Path, experiment: ExperimentDefinition
) -> tuple[SQLiteRepository, str]:
    experiment_id = SQLiteRepository(str(db)).save_experiment(
        _IDENTITY, experiment, _context()
    )
    return SQLiteRepository(str(db)), experiment_id


def _count(db: Path, table: str) -> int:
    with sqlite3.connect(str(db)) as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

# Every constructor parameter is spelled out, using values that differ from the
# constructor default and whose Decimal exponent a numeric conversion would lose.
_ALLOCATION_SAMPLES: tuple[tuple[type[AllocationPolicy], dict[str, Any]], ...] = (
    (
        ConstantAllocationPolicy,
        {"equity_allocation": Decimal("0.60"), "allocations": None},
    ),
    (
        ConstantAllocationPolicy,
        {
            "equity_allocation": None,
            "allocations": (
                ("bond", Decimal("0.3")),
                ("equity", Decimal("0.50")),
                ("gold", Decimal("0.2")),
            ),
        },
    ),
    (BuyAndHoldAllocationPolicy, {"equity_allocation": Decimal("0.750")}),
    (
        GlidepathAllocationPolicy,
        {
            "start_equity": Decimal("0.40"),
            "end_equity": Decimal("0.80"),
            "slope": Decimal("0.0033333333333333333333333333"),
            "mode": "active",
            "cadence": GlidepathCadence.MONTHLY,
        },
    ),
    (
        GlidepathAllocationPolicy,
        {
            "start_equity": Decimal("0.4"),
            "end_equity": Decimal("0.8"),
            "slope": Decimal("0.04"),
            "mode": "passive",
            "cadence": GlidepathCadence.ANNUAL,
        },
    ),
)

_WITHDRAWAL_SAMPLES: tuple[tuple[type[WithdrawalPolicy], dict[str, Any]], ...] = (
    (
        FixedRealWithdrawalPolicy,
        {"withdrawal_rate": Decimal("0.0350"), "frequency": WithdrawalFrequency.ANNUAL},
    ),
    (
        ConstantWithdrawalPolicy,
        {"withdrawal_rate": Decimal("0.0350"), "frequency": WithdrawalFrequency.ANNUAL},
    ),
    (
        Part49WithdrawalPolicy,
        {"withdrawal_rate": Decimal("0.0350"), "frequency": WithdrawalFrequency.ANNUAL},
    ),
    (
        Part52WithdrawalPolicy,
        {
            "withdrawal_rate": Decimal("0.0391"),
            "borrow_pct": Decimal("0.4108"),
            "drawdown_threshold": Decimal("0.20"),
            "frequency": WithdrawalFrequency.ANNUAL,
        },
    ),
    (
        EscalatingWithdrawalPolicy,
        {
            "withdrawal_rate": Decimal("0.035"),
            "escalation_rate": Decimal("0.030"),
            "frequency": WithdrawalFrequency.MONTHLY,
        },
    ),
)


def _build(policy_class: type[Any], parameters: Mapping[str, Any]) -> Any:
    arguments = dict(parameters)
    if arguments.get("allocations") is not None:
        arguments["allocations"] = dict(arguments["allocations"])
    return policy_class(**arguments)


def _sample_id(value: object) -> str | None:
    return value.__name__ if isinstance(value, type) else None


def _assert_same_policy(
    loaded: Any, policy_class: type[Any], parameters: Mapping[str, Any]
) -> None:
    assert loaded.policy_type == policy_class.__name__
    # repr() also compares the Decimal exponent: Decimal("0.6") == Decimal("0.60").
    assert repr(dict(loaded.parameters)) == repr(dict(parameters))


@pytest.mark.parametrize(
    ("policy_class", "parameters"), _ALLOCATION_SAMPLES, ids=_sample_id
)
def test_allocation_policy_round_trip(
    tmp_path: Path, policy_class: type[Any], parameters: dict[str, Any]
) -> None:
    policy = _build(policy_class, parameters)
    experiment = _experiment(allocations=(policy,))
    repo, experiment_id = _save_and_reopen(tmp_path / "p.db", experiment)
    plan_id = repo.save_plan(
        ResearchPlan(experiment, (_unit(allocation=policy),)), experiment_id, _context()
    )

    loaded = repo.load_plan(plan_id, _context())

    _assert_same_policy(
        loaded.experiment_definition.allocation_policies[0], policy_class, parameters
    )
    _assert_same_policy(loaded.units[0].allocation_policy, policy_class, parameters)


@pytest.mark.parametrize(
    ("policy_class", "parameters"), _WITHDRAWAL_SAMPLES, ids=_sample_id
)
def test_withdrawal_policy_round_trip(
    tmp_path: Path, policy_class: type[Any], parameters: dict[str, Any]
) -> None:
    policy = _build(policy_class, parameters)
    experiment = _experiment(withdrawals=(policy,))
    repo, experiment_id = _save_and_reopen(tmp_path / "p.db", experiment)
    plan_id = repo.save_plan(
        ResearchPlan(experiment, (_unit(withdrawal=policy),)), experiment_id, _context()
    )

    loaded = repo.load_plan(plan_id, _context())

    _assert_same_policy(
        loaded.experiment_definition.withdrawal_policies[0], policy_class, parameters
    )
    _assert_same_policy(loaded.units[0].withdrawal_policy, policy_class, parameters)


def _concrete_policy_classes() -> set[type[Any]]:
    """Every production policy class, found by importing all of ``fbf.core``."""
    for module in pkgutil.walk_packages(fbf.core.__path__, "fbf.core."):
        importlib.import_module(module.name)

    def _descendants(base: type[Any]) -> Iterator[type[Any]]:
        for subclass in base.__subclasses__():
            yield subclass
            yield from _descendants(subclass)

    return {
        policy_class
        for base in (AllocationPolicy, WithdrawalPolicy)
        for policy_class in _descendants(base)
        if policy_class.__module__.startswith("fbf.core.")
        and not policy_class.__module__.startswith("fbf.core.persistence.")
    }


def test_every_concrete_policy_type_and_parameter_has_codec_support() -> None:
    from fbf.core.persistence.studies.sqlite.policy_data import POLICY_FIELDS

    concrete = _concrete_policy_classes()
    assert set(POLICY_FIELDS) == concrete
    assert {cls for cls, _ in (*_ALLOCATION_SAMPLES, *_WITHDRAWAL_SAMPLES)} == concrete
    for policy_class, policy_fields in POLICY_FIELDS.items():
        constructor = set(inspect.signature(policy_class).parameters)
        assert set(policy_fields) == constructor, policy_class.__name__

    declared = {member.yaml_name for member in AllocationPolicyType} | {
        member.yaml_name for member in WithdrawalPolicyType
    }
    assert declared == {policy_class.__name__ for policy_class in concrete}


def _glidepath(start: str = "0.4", end: str = "0.8") -> GlidepathAllocationPolicy:
    return GlidepathAllocationPolicy(
        Decimal(start), Decimal(end), Decimal("0.004"), "passive"
    )


def _escalating(escalation: str = "0.02") -> EscalatingWithdrawalPolicy:
    return EscalatingWithdrawalPolicy(Decimal("0.035"), Decimal(escalation))


def test_distinct_policies_stay_distinct(tmp_path: Path) -> None:
    allocations = (
        _glidepath(end="0.8"),
        _glidepath(end="1.0"),
        ConstantAllocationPolicy(Decimal("0.6")),
        BuyAndHoldAllocationPolicy(Decimal("0.6")),
    )
    rate = Decimal("0.035")
    withdrawals = (
        _escalating("0.02"),
        _escalating("0.03"),
        FixedRealWithdrawalPolicy(rate),
        ConstantWithdrawalPolicy(rate),
        Part49WithdrawalPolicy(rate),
    )
    repo, experiment_id = _save_and_reopen(
        tmp_path / "p.db", _experiment(allocations=allocations, withdrawals=withdrawals)
    )

    loaded: Any = repo.load_experiment(experiment_id, _context())

    assert [p.policy_type for p in loaded.allocation_policies] == [
        type(p).__name__ for p in allocations
    ]
    assert [p.policy_type for p in loaded.withdrawal_policies] == [
        type(p).__name__ for p in withdrawals
    ]
    assert [p.parameters["end_equity"] for p in loaded.allocation_policies[:2]] == [
        Decimal("0.8"),
        Decimal("1.0"),
    ]
    assert [
        p.parameters["escalation_rate"] for p in loaded.withdrawal_policies[:2]
    ] == [Decimal("0.02"), Decimal("0.03")]


def test_repeated_policy_keeps_every_position(tmp_path: Path) -> None:
    experiment = _experiment(allocations=(_CONSTANT, _glidepath(), _CONSTANT))
    repo, experiment_id = _save_and_reopen(tmp_path / "p.db", experiment)

    loaded: Any = repo.load_experiment(experiment_id, _context())

    assert [p.policy_type for p in loaded.allocation_policies] == [
        "ConstantAllocationPolicy",
        "GlidepathAllocationPolicy",
        "ConstantAllocationPolicy",
    ]


def test_loaded_experiment_can_be_saved_again(tmp_path: Path) -> None:
    repo, experiment_id = _save_and_reopen(
        tmp_path / "p.db",
        _experiment(allocations=(_glidepath(),), withdrawals=(_escalating("0.03"),)),
    )
    first: Any = repo.load_experiment(experiment_id, _context())

    copy_id = repo.save_experiment(
        ExperimentIdentity(name="copy", revision="v1"), first, _context()
    )
    second: Any = repo.load_experiment(copy_id, _context())

    assert (
        second.allocation_policies[0].parameters
        == first.allocation_policies[0].parameters
    )
    assert (
        second.withdrawal_policies[0].parameters
        == first.withdrawal_policies[0].parameters
    )


class _UnknownAllocation(ConstantAllocationPolicy):
    """A subclass may carry state the codec cannot see, so it is not supported."""


class _UnknownWithdrawal(FixedRealWithdrawalPolicy):
    """See ``_UnknownAllocation``."""


@pytest.mark.parametrize(
    "experiment",
    (
        _experiment(allocations=(_UnknownAllocation(Decimal("0.6")),)),
        _experiment(withdrawals=(_UnknownWithdrawal(Decimal("0.04")),)),
    ),
    ids=("allocation", "withdrawal"),
)
def test_unsupported_experiment_policy_is_rejected(
    tmp_path: Path, experiment: ExperimentDefinition
) -> None:
    db = tmp_path / "p.db"
    repo = SQLiteRepository(str(db))

    with pytest.raises(UnsupportedSerializationError, match="_Unknown"):
        repo.save_experiment(_IDENTITY, experiment, _context())

    assert _count(db, "experiments") == 0


def test_unsupported_unit_policy_is_rejected(tmp_path: Path) -> None:
    db = tmp_path / "p.db"
    experiment = _experiment()
    repo, experiment_id = _save_and_reopen(db, experiment)
    unit = _unit(allocation=_UnknownAllocation(Decimal("0.6")))

    with pytest.raises(UnsupportedSerializationError, match="_UnknownAllocation"):
        repo.save_plan(ResearchPlan(experiment, (unit,)), experiment_id, _context())

    assert _count(db, "research_plans") == 0


@pytest.mark.parametrize(
    "payload",
    (
        {},
        {"equity_allocation": "0.6"},
        {"type": "NoSuchPolicy"},
        {"type": "FixedRealWithdrawalPolicy", "withdrawal_rate": "0.04"},
        {"type": "ConstantAllocationPolicy"},
        {"type": "ConstantAllocationPolicy", "equity_allocation": "abc"},
        {"type": "BuyAndHoldAllocationPolicy", "equity_allocation": "0.6", "x": "1"},
        {
            "type": "GlidepathAllocationPolicy",
            "start_equity": "0.4",
            "end_equity": "0.8",
            "slope": "0.004",
            "mode": "passive",
        },
    ),
)
def test_incomplete_policy_payload_is_never_completed_with_defaults(
    payload: dict[str, str],
) -> None:
    with pytest.raises(UnsupportedSerializationError):
        AllocationPolicyCodec().load(payload)


# ---------------------------------------------------------------------------
# Plan units
# ---------------------------------------------------------------------------
class _CustomCodec:
    policy_type = "_UnknownAllocation"
    policy_kind = PolicyKind.ALLOCATION

    def dump(self, policy: Any) -> dict[str, Any]:
        if type(policy) is not _UnknownAllocation:
            raise UnsupportedSerializationError(type(policy).__name__)
        return {"equity": str(policy.equity_allocation)}

    def load(self, parameters: Mapping[str, Any]) -> _UnknownAllocation:
        return _UnknownAllocation(Decimal(parameters["equity"]))


def _context_with_custom_codec(*, custom_first: bool) -> PersistenceReconstructionContext:
    context = _context()
    custom: dict[tuple[str, str], Any] = {
        ("allocation", _CustomCodec.policy_type): _CustomCodec()
    }
    built_in = dict(context.policy_codecs)
    codecs = {**custom, **built_in} if custom_first else {**built_in, **custom}
    return replace(context, policy_codecs=codecs)


@pytest.mark.parametrize("custom_first", (False, True), ids=("last", "first"))
def test_custom_codec_is_found_in_any_registration_order(
    tmp_path: Path, custom_first: bool
) -> None:
    context = _context_with_custom_codec(custom_first=custom_first)
    custom = _UnknownAllocation(Decimal("0.60"))
    experiment = _experiment(allocations=(custom, _CONSTANT))
    repo = SQLiteRepository(str(tmp_path / "p.db"))
    experiment_id = repo.save_experiment(_IDENTITY, experiment, context)
    plan_id = repo.save_plan(
        ResearchPlan(experiment, (_unit(allocation=custom),)), experiment_id, context
    )

    loaded: Any = repo.load_plan(plan_id, context)

    first, second = loaded.experiment_definition.allocation_policies
    for policy in (first, loaded.units[0].allocation_policy):
        assert type(policy) is _UnknownAllocation
        assert repr(policy.equity_allocation) == repr(custom.equity_allocation)
    assert second.policy_type == "ConstantAllocationPolicy"


def test_policy_no_codec_accepts_is_rejected(tmp_path: Path) -> None:
    class _Other(ConstantAllocationPolicy):
        pass

    repo = SQLiteRepository(str(tmp_path / "p.db"))

    with pytest.raises(UnsupportedSerializationError, match="_Other"):
        repo.save_experiment(
            _IDENTITY,
            _experiment(allocations=(_Other(Decimal("0.6")),)),
            _context_with_custom_codec(custom_first=False),
        )



# One non-default value per optional unit field. ``horizon_months`` is set by
# ``_unit`` because it also defines the persisted dataset window.
_UNIT_OPTIONS: dict[str, Any] = {
    "final_value_target": Decimal("0.250"),
    "withdrawal_base": Money(Decimal("900000.10"), Currency.EUR),
    "external_cash_flow_schedule": ExternalCashFlowSchedule(
        start_period=2,
        end_period=12,
        monthly_amount=Money(Decimal("-1500.50"), Currency.EUR),
        horizon_transitions=12,
    ),
    "interest_rate": Decimal("0.0040"),
    "interest_rate_schedule": (
        Decimal("0.0010"),
        Decimal("0.0033333333333333333333333333"),
    ),
    "ltv_limit": Decimal("0.50"),
    "ltv_enforcement": False,
    "loan_draw_rate": Decimal("0.010"),
    "expense_ratio": Decimal("0.0005"),
    "debt_interest_rate_is_real": True,
}


_RESULT = SimulationResult(
    timeline=SimulationTimeline(monthly_results=()),
    statistics=SimulationStatistics(
        final_wealth=Money(Decimal("1"), Currency.EUR),
        max_drawdown=None,
        success=True,
        failure_month=None,
        failure_state=None,
        months_simulated=_HORIZON,
    ),
)


def _round_trip_unit(db: Path, unit: PlannedSimulationUnit) -> PlannedSimulationUnit:
    experiment = _experiment()
    repo, experiment_id = _save_and_reopen(db, experiment)
    plan_id = repo.save_plan(
        ResearchPlan(experiment, (unit,)), experiment_id, _context()
    )
    return SQLiteRepository(str(db)).load_plan(plan_id, _context()).units[0]


def _assert_same_unit(
    loaded: PlannedSimulationUnit, original: PlannedSimulationUnit
) -> None:
    for field in fields(PlannedSimulationUnit):
        if field.name in ("allocation_policy", "withdrawal_policy"):
            continue  # covered by the policy tests; restored as data-only carriers
        expected = getattr(original, field.name)
        actual = getattr(loaded, field.name)
        assert actual == expected, field.name
        if field.name in _UNIT_OPTIONS:
            assert repr(actual) == repr(expected), field.name


def test_unit_round_trips_every_field(tmp_path: Path) -> None:
    optional = {
        field.name
        for field in fields(PlannedSimulationUnit)
        if field.default is not MISSING
    }
    assert set(_UNIT_OPTIONS) == optional - {"horizon_months"}
    unit = replace(_unit(), **_UNIT_OPTIONS)

    _assert_same_unit(_round_trip_unit(tmp_path / "u.db", unit), unit)


def test_unit_round_trips_absent_options(tmp_path: Path) -> None:
    unit = _unit()

    _assert_same_unit(_round_trip_unit(tmp_path / "u.db", unit), unit)


def test_unit_distinguishes_zero_and_empty_from_absent(tmp_path: Path) -> None:
    unit = replace(
        _unit(),
        final_value_target=Decimal("0"),
        interest_rate=Decimal("0"),
        interest_rate_schedule=(),
        ltv_limit=Decimal("0"),
        loan_draw_rate=Decimal("0"),
        expense_ratio=Decimal("0"),
        external_cash_flow_schedule=ExternalCashFlowSchedule(
            0, 1, Money(Decimal("0"), Currency.EUR)
        ),
    )

    _assert_same_unit(_round_trip_unit(tmp_path / "u.db", unit), unit)


def test_loaded_result_has_the_context_that_was_executed(tmp_path: Path) -> None:
    """Every ``SimulationContext`` field must match what ``ResearchExecutor`` built."""
    cohort = CohortSpecification(start_date=_START, id="custom-cohort")
    unit = replace(_unit(), cohort=cohort, **_UNIT_OPTIONS)
    # The unit's own horizon must win over the experiment's.
    experiment = replace(
        _experiment(), cohorts=(cohort,), horizon_months=_HORIZON + 1
    )
    executed = ResearchExecutor(Mock())._create_context_for_unit(experiment, unit)
    for field in fields(SimulationContext):
        # A default value here would let a forgotten field pass unnoticed.
        assert getattr(executed, field.name) != field.default, field.name

    repo, experiment_id = _save_and_reopen(tmp_path / "c.db", experiment)
    context = _context()
    plan_id = repo.save_plan(ResearchPlan(experiment, (unit,)), experiment_id, context)
    attempt = repo.begin_execution(plan_id, 1, context)
    repo.append_execution_slice(
        attempt.result_id, attempt.attempt_id, 0, (_RESULT,), context
    )
    repo.complete_execution(attempt.result_id, attempt.attempt_id, 1.0)

    result = repo.load_execution_result(plan_id, context)
    (loaded,) = result.experiment_result.definition.simulation_contexts

    different = [
        field.name
        for field in fields(SimulationContext)
        if field.name not in ("allocation_policy", "withdrawal_policy")
        and getattr(loaded, field.name) != getattr(executed, field.name)
    ]
    assert different == []
    # Policies come back as data-only carriers, the same ones the plan holds.
    assert loaded.allocation_policy is result.plan.units[0].allocation_policy
    assert loaded.withdrawal_policy is result.plan.units[0].withdrawal_policy


# ---------------------------------------------------------------------------
# Restore after delete
# ---------------------------------------------------------------------------


def _changed_dataset() -> Dataset:
    changed = replace(_DATASET.snapshots[5], inflation=Decimal("0.0011"))
    return Dataset(
        snapshots=(*_DATASET.snapshots[:5], changed, *_DATASET.snapshots[6:]),
        frequency="monthly",
    )


def _renamed_asset_dataset() -> Dataset:
    renamed = AssetClass(id="bond", name="Bond", description="Corporate")
    return Dataset(
        snapshots=tuple(
            replace(
                snapshot,
                index_levels={
                    _EQUITY: snapshot.index_levels[_EQUITY],
                    renamed: snapshot.index_levels[_BOND],
                },
            )
            for snapshot in _DATASET
        ),
        frequency="monthly",
    )


_SAVED = _experiment(allocations=(_glidepath(),), withdrawals=(_escalating(),))


@pytest.mark.parametrize(
    "different",
    (
        replace(_SAVED, allocation_policies=(_glidepath(end="0.9"),)),
        replace(_SAVED, withdrawal_policies=(_escalating("0.03"),)),
        replace(_SAVED, dataset=_changed_dataset()),
        replace(_SAVED, dataset=_renamed_asset_dataset()),
        replace(_SAVED, dataset=_DATASET.slice(_START, 23)),
    ),
    ids=("glidepath", "escalation", "inflation", "asset-metadata", "dataset-length"),
)
def test_different_study_is_not_restored(
    tmp_path: Path, different: ExperimentDefinition
) -> None:
    db = tmp_path / "r.db"
    repo, experiment_id = _save_and_reopen(db, _SAVED)
    plan_id = repo.save_plan(
        ResearchPlan(_SAVED, (_unit(_glidepath(), _escalating()),)),
        experiment_id,
        _context(),
    )
    repo.logical_delete_experiment(_IDENTITY)

    with pytest.raises(DuplicateStudyError, match="Refusing to restore"):
        SQLiteRepository(str(db)).save_experiment(_IDENTITY, different, _context())

    with pytest.raises(StudyNotFoundError):
        repo.load_experiment(experiment_id, _context())
    with sqlite3.connect(str(db)) as conn:
        deleted = conn.execute(
            "SELECT deleted_at FROM research_plans WHERE plan_id = ?", (plan_id,)
        ).fetchone()[0]
    assert deleted is not None


def test_identical_study_is_restored_with_its_plans(tmp_path: Path) -> None:
    db = tmp_path / "r.db"
    repo, experiment_id = _save_and_reopen(db, _SAVED)
    plan = ResearchPlan(_SAVED, (_unit(_glidepath(), _escalating()),))
    plan_ids = {repo.save_plan(plan, experiment_id, _context()) for _ in range(2)}
    repo.logical_delete_experiment(_IDENTITY)
    assert repo.list_plans_for_experiment(experiment_id) == []

    # Equal content held by separately built objects, dataset included.
    same = _experiment(
        allocations=(_glidepath(),),
        withdrawals=(_escalating(),),
        dataset=Dataset(
            snapshots=tuple(_snapshot(i) for i in range(24)), frequency="monthly"
        ),
    )
    restored = SQLiteRepository(str(db)).save_experiment(_IDENTITY, same, _context())

    assert restored == experiment_id
    plans = repo.list_plans_for_experiment(experiment_id)
    assert {row["plan_id"] for row in plans} == plan_ids


def test_study_with_repeated_policy_is_restored(tmp_path: Path) -> None:
    experiment = _experiment(allocations=(_CONSTANT, _CONSTANT))
    repo, experiment_id = _save_and_reopen(tmp_path / "r.db", experiment)
    repo.logical_delete_experiment(_IDENTITY)

    assert repo.save_experiment(_IDENTITY, experiment, _context()) == experiment_id


def test_restore_is_atomic(tmp_path: Path) -> None:
    db = tmp_path / "r.db"
    repo, experiment_id = _save_and_reopen(db, _SAVED)
    repo.save_plan(
        ResearchPlan(_SAVED, (_unit(_glidepath(), _escalating()),)),
        experiment_id,
        _context(),
    )
    repo.logical_delete_experiment(_IDENTITY)
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            "CREATE TRIGGER block_plans BEFORE UPDATE ON research_plans "
            "BEGIN SELECT RAISE(ABORT, 'blocked'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="blocked"):
        repo.save_experiment(_IDENTITY, _SAVED, _context())

    with pytest.raises(StudyNotFoundError):
        repo.load_experiment(experiment_id, _context())


# ---------------------------------------------------------------------------
# Selector query APIs
# ---------------------------------------------------------------------------


def test_selector_queries_never_invent_a_glidepath_equity_allocation(
    tmp_path: Path,
) -> None:
    """The selectors read the unit parameter configuration, not the policy."""
    constant = _unit(
        parameters={
            "equity_allocation": 0.6,
            "withdrawal_rate": 0.04,
            "horizon_years": 1,
        }
    )
    glidepath = _unit(
        allocation=_glidepath(),
        parameters={
            "glidepath_start": 0.4,
            "glidepath_end": 0.8,
            "glidepath_slope": 0.004,
            "glidepath_mode": "passive",
            "withdrawal_rate": 0.04,
            "horizon_years": 1,
        },
    )
    experiment = _experiment()
    repo, experiment_id = _save_and_reopen(tmp_path / "q.db", experiment)

    def _execute(*units: PlannedSimulationUnit) -> str:
        context = _context()
        plan_id = repo.save_plan(
            ResearchPlan(experiment, units), experiment_id, context
        )
        attempt = repo.begin_execution(plan_id, len(units), context)
        repo.append_execution_slice(
            attempt.result_id, attempt.attempt_id, 0, (_RESULT,) * len(units), context
        )
        repo.complete_execution(attempt.result_id, attempt.attempt_id, 1.0)
        return attempt.result_id

    mixed = _execute(constant, glidepath)
    assert repo.get_available_parameters(mixed) == [
        {"equity_allocation": 0.6, "withdrawal_rate": 0.04}
    ]
    grid = repo.get_cohort_horizon_grid(mixed, 0.6, 0.04)
    assert grid is not None
    assert grid["total_units"] == 1

    only_glidepath = _execute(glidepath)
    assert repo.get_available_parameters(only_glidepath) == []
    assert repo.get_cohort_horizon_grid(only_glidepath, 0.4, 0.04) is None
