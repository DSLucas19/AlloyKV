"""Validated JSONL events. Timestamps order arrivals; M0 does not model queues."""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from .types import Block, BlockKey, name, nonnegative


@dataclass(frozen=True)
class Event:
    t_ms: float
    op: str
    session: str
    block: str
    namespace: str = "default"
    bytes: int | None = None
    recompute_ms: float | None = None

    @property
    def key(self) -> BlockKey:
        return BlockKey(self.namespace, self.block)

    def __post_init__(self) -> None:
        nonnegative(self.t_ms, "t_ms")
        name(self.session, "session")
        self.key  # validate both identity fields
        if self.op not in ("insert", "acquire", "release"):
            raise ValueError(f"unknown operation: {self.op}")
        if self.op == "insert":
            Block(self.key, self.bytes, self.recompute_ms)
        elif self.bytes is not None or self.recompute_ms is not None:
            raise ValueError("bytes and recompute_ms are insert-only fields")

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


def read_trace(path: str | Path) -> list[Event]:
    events: list[Event] = []
    with open(path, encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("event must be a JSON object")
                event = Event(**payload)
                if events and event.t_ms < events[-1].t_ms:
                    raise ValueError("timestamps must be nondecreasing; ties keep file order")
                events.append(event)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not events:
        raise ValueError("trace must contain at least one event")
    return events


def generate_trace(*, seed: int = 0, blocks: int = 32, requests: int = 200,
                   block_bytes: int = 262144, pattern: str = "hotcold") -> list[Event]:
    if type(blocks) is not int or blocks < 1 or type(requests) is not int or requests < 1:
        raise ValueError("blocks and requests must be positive integers")
    if pattern not in ("scan", "uniform", "hotcold"):
        raise ValueError("pattern must be scan, uniform or hotcold")
    rng = random.Random(seed)
    events = [Event(i, "insert", "producer", f"b{i}", bytes=block_bytes,
                    recompute_ms=2.0 + i % 5) for i in range(blocks)]
    for i in range(requests):
        if pattern == "scan":
            index = i % blocks
        elif pattern == "uniform":
            index = rng.randrange(blocks)
        else:
            index = rng.randrange(max(1, blocks // 5)) if rng.random() < 0.8 else rng.randrange(blocks)
        t = blocks + 2 * i
        session = f"s{i % 4}"
        events.extend((Event(t, "acquire", session, f"b{index}"),
                       Event(t + 1, "release", session, f"b{index}")))
    return events


def write_trace(events: list[Event], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e.as_dict(), sort_keys=True) + "\n" for e in events), encoding="utf-8")
