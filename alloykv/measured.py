"""Measured directional lookup costs; linear interpolation, never extrapolation.

Replay using these costs remains a model, not measured end-to-end GPU latency.
"""
from dataclasses import dataclass, field
from copy import deepcopy
from math import isfinite


@dataclass(frozen=True)
class MeasuredCost:
    points: tuple[tuple[int, float], ...]
    provenance: dict
    lane: dict
    cost_source: str = field(default="measured", init=False)

    def milliseconds(self, size_bytes: int) -> float:
        if type(size_bytes) is not int or not self.points[0][0] <= size_bytes <= self.points[-1][0]:
            raise ValueError(f"unsupported measured size: {size_bytes!r}")
        for size, elapsed in self.points:
            if size_bytes == size:
                return elapsed
        for (lo, a), (hi, b) in zip(self.points, self.points[1:]):
            if lo < size_bytes < hi:
                return a + (b - a) * (size_bytes - lo) / (hi - lo)
        raise ValueError("unsupported measured size")


@dataclass(frozen=True)
class MeasuredProfile:
    gpu_to_cpu: MeasuredCost
    cpu_to_gpu: MeasuredCost
    metadata: dict

    @classmethod
    def from_dict(cls, data: dict) -> "MeasuredProfile":
        try:
            if (data["schema_version"] != 1 or data["status"] != "ok"
                    or data["cost_source"] != "measured" or data["metric"] != "host_median_ms"
                    or data["interpolation"] != "linear"
                    or not isinstance(data["provenance"], dict) or not data["provenance"]):
                raise ValueError("profile requires successful measurements and provenance")
            lane = data["lane"]
            if lane["host_memory"] not in ("pinned", "pageable") or lane["layout"] not in ("packed", "chunked"):
                raise ValueError("profile must select one explicit memory/layout lane")
            chunk = lane["chunk_bytes"]
            if ((lane["layout"] == "packed" and chunk is not None) or
                    (lane["layout"] == "chunked" and (type(chunk) is not int or chunk <= 0))):
                raise ValueError("invalid chunk_bytes")
            def cost(direction):
                points = []
                for p in data["directions"][direction]:
                    size, elapsed = p["size_bytes"], p["milliseconds"]
                    if (type(size) is not int or size <= 0 or type(elapsed) not in (int, float)
                            or not isfinite(elapsed) or elapsed <= 0):
                        raise ValueError("measured points require positive integer bytes and positive finite milliseconds")
                    points.append((size, float(elapsed)))
                if not points or any(a[0] >= b[0] for a, b in zip(points, points[1:])):
                    raise ValueError("measured sizes must be nonempty and strictly increasing")
                return MeasuredCost(tuple(points), deepcopy(data["provenance"]), deepcopy(lane))
            return cls(cost("d2h"), cost("h2d"), deepcopy(data))
        except (KeyError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError(f"invalid measured profile: {exc}") from exc
