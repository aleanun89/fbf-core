"""Lossless policy payloads and the data-only carriers rebuilt from them.

``POLICY_FIELDS`` lists every supported policy type with all of its constructor
parameters. Only those exact types can be persisted: a policy missing from the
table is rejected instead of being stored with part of its parameters.

Persisted policies preserve their type and parameters but deliberately do not
carry executable behaviour. Executing one is an explicit error: callers must
reload the original study configuration instead of treating a persisted row as
a runnable policy.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from decimal import Decimal
from enum import Enum
from typing import Any

from fbf.core.domain.model.decision_context import DecisionContext
from fbf.core.domain.policies.allocation_policy import AllocationPolicy
from fbf.core.domain.policies.concrete import (
    BuyAndHoldAllocationPolicy,
    ConstantAllocationPolicy,
    ConstantWithdrawalPolicy,
    FixedRealWithdrawalPolicy,
)
from fbf.core.domain.policies.decisions import AllocationDecision, WithdrawalDecision
from fbf.core.domain.policies.escalating_withdrawal import EscalatingWithdrawalPolicy
from fbf.core.domain.policies.frequency import WithdrawalFrequency
from fbf.core.domain.policies.glidepath import (
    GlidepathAllocationPolicy,
    GlidepathCadence,
)
from fbf.core.domain.policies.part49_withdrawal import Part49WithdrawalPolicy
from fbf.core.domain.policies.part52_withdrawal import Part52WithdrawalPolicy
from fbf.core.domain.policies.withdrawal_policy import WithdrawalPolicy

from .errors import PersistedPolicyNotExecutableError, UnsupportedSerializationError

_NOT_EXECUTABLE_MESSAGE = (
    "Persisted policy data is not executable. Reload the original study "
    "configuration to obtain a runnable policy."
)


def _decode_allocations(value: Mapping[str, str]) -> dict[str, Decimal]:
    return {asset_id: Decimal(weight) for asset_id, weight in value.items()}


# Constructor parameter -> decoder of its stored value, per policy type.
POLICY_FIELDS: dict[type[Any], dict[str, Callable[[Any], Any]]] = {
    ConstantAllocationPolicy: {
        "equity_allocation": Decimal,
        "allocations": _decode_allocations,
    },
    BuyAndHoldAllocationPolicy: {"equity_allocation": Decimal},
    GlidepathAllocationPolicy: {
        "start_equity": Decimal,
        "end_equity": Decimal,
        "slope": Decimal,
        "mode": str,
        "cadence": GlidepathCadence,
    },
    FixedRealWithdrawalPolicy: {
        "withdrawal_rate": Decimal,
        "frequency": WithdrawalFrequency,
    },
    ConstantWithdrawalPolicy: {
        "withdrawal_rate": Decimal,
        "frequency": WithdrawalFrequency,
    },
    Part49WithdrawalPolicy: {
        "withdrawal_rate": Decimal,
        "frequency": WithdrawalFrequency,
    },
    Part52WithdrawalPolicy: {
        "withdrawal_rate": Decimal,
        "borrow_pct": Decimal,
        "drawdown_threshold": Decimal,
        "frequency": WithdrawalFrequency,
    },
    EscalatingWithdrawalPolicy: {
        "withdrawal_rate": Decimal,
        "escalation_rate": Decimal,
        "frequency": WithdrawalFrequency,
    },
}


class PersistedAllocationPolicy(AllocationPolicy):
    """Data-only allocation policy reconstructed from persisted parameters.

    ``policy_type`` names the original policy class and ``parameters`` holds its
    constructor parameters as domain values. ``equity_allocation`` and
    ``allocations`` expose the stored strings and are ``None`` when the policy
    has no such parameter.
    """

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.payload = dict(payload)
        self.policy_type, self.parameters = _decode(payload, AllocationPolicy)
        self.equity_allocation: str | None = payload.get("equity_allocation")
        self.allocations: dict[str, str] | None = payload.get("allocations")

    def decide(self, context: DecisionContext) -> AllocationDecision:
        raise PersistedPolicyNotExecutableError(_NOT_EXECUTABLE_MESSAGE)


class PersistedWithdrawalPolicy(WithdrawalPolicy):
    """Data-only withdrawal policy reconstructed from persisted parameters.

    ``policy_type`` names the original policy class and ``parameters`` holds its
    constructor parameters as domain values. ``withdrawal_rate`` exposes the
    stored string.
    """

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.payload = dict(payload)
        self.policy_type, self.parameters = _decode(payload, WithdrawalPolicy)
        super().__init__(frequency=self.parameters["frequency"])
        self.withdrawal_rate = str(payload["withdrawal_rate"])

    def decide(self, context: DecisionContext) -> WithdrawalDecision:
        raise PersistedPolicyNotExecutableError(_NOT_EXECUTABLE_MESSAGE)


def allocation_policy_to_parameters(policy: Any) -> dict[str, Any]:
    """Encode an allocation policy, or raise ``UnsupportedSerializationError``."""
    if isinstance(policy, PersistedAllocationPolicy):
        return dict(policy.payload)
    return _encode(policy, AllocationPolicy)


def withdrawal_policy_to_parameters(policy: Any) -> dict[str, Any]:
    """Encode a withdrawal policy, or raise ``UnsupportedSerializationError``."""
    if isinstance(policy, PersistedWithdrawalPolicy):
        return dict(policy.payload)
    return _encode(policy, WithdrawalPolicy)


def allocation_policy_from_parameters(
    parameters: Mapping[str, Any],
) -> PersistedAllocationPolicy:
    """Build a data-only allocation policy from stored parameters."""
    return PersistedAllocationPolicy(parameters)


def withdrawal_policy_from_parameters(
    parameters: Mapping[str, Any],
) -> PersistedWithdrawalPolicy:
    """Build a data-only withdrawal policy from stored parameters."""
    return PersistedWithdrawalPolicy(parameters)


def _encode(policy: Any, base: type[Any]) -> dict[str, Any]:
    """Return the class name and every parameter, omitting ``None`` values."""
    policy_class = type(policy)
    fields = POLICY_FIELDS.get(policy_class)
    if fields is None or not issubclass(policy_class, base):
        raise UnsupportedSerializationError(
            f"Unsupported {base.__name__} type: {policy_class.__name__}. "
            "Persistence would lose its parameters."
        )
    payload: dict[str, Any] = {"type": policy_class.__name__}
    for name in fields:
        value = getattr(policy, name)
        if value is None:
            continue
        if isinstance(value, Enum):
            payload[name] = value.value
        elif name == "allocations":
            payload[name] = {asset_id: str(weight) for asset_id, weight in value}
        else:
            payload[name] = str(value)
    return payload


def _decode(
    payload: Mapping[str, Any], base: type[Any]
) -> tuple[str, dict[str, Any]]:
    """Return the policy type name and its parameters as domain values.

    The original class validates the values. Encoding the result again must give
    the stored payload, so a missing or unknown parameter is an error rather
    than being replaced by a constructor default.
    """
    policy_type = payload.get("type")
    policy_class = next(
        (
            candidate
            for candidate in POLICY_FIELDS
            if candidate.__name__ == policy_type and issubclass(candidate, base)
        ),
        None,
    )
    if policy_class is None:
        raise UnsupportedSerializationError(
            f"Unsupported persisted {base.__name__} type: {policy_type!r}"
        )
    fields = POLICY_FIELDS[policy_class]
    try:
        policy = policy_class(
            **{
                name: decoder(payload[name])
                for name, decoder in fields.items()
                if name in payload
            }
        )
    except (ArithmeticError, AttributeError, TypeError, ValueError) as exc:
        raise UnsupportedSerializationError(
            f"Invalid persisted {policy_type} parameters: {exc!r}"
        ) from exc
    if _encode(policy, base) != dict(payload):
        raise UnsupportedSerializationError(
            f"Incomplete or unknown persisted {policy_type} parameters: "
            f"{sorted(payload)}"
        )
    return policy_class.__name__, {name: getattr(policy, name) for name in fields}
