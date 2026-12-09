"""Exact whole-prefix KV snapshots (not independently reusable blocks).

Torch/Transformers are lazy optional dependencies. CPU results demonstrate
mechanics only, never GPU offload speedups.
"""
from dataclasses import dataclass
import json
import gc
import time
import platform


def _layers(cache):
    if hasattr(cache, "to_legacy_cache"):
        return cache.to_legacy_cache()
    return tuple(tuple(layer) for layer in cache)


def _cache(layers, model):
    from transformers import DynamicCache
    # Older architectures such as GPT-2 still consume legacy tuples.
    if model.config.model_type in {"gpt2", "gpt_neo", "gptj"}:
        return layers
    return DynamicCache.from_legacy_cache(layers)


def _timed(device, operation):
    synchronize(device)
    start = time.perf_counter()
    value = operation()
    synchronize(device)
    return value, time.perf_counter() - start


def _continuation(model, cache, suffix, steps):
    """All reference outputs leave the device before restoration."""
    import torch
    logits, tokens = [], []
    current = suffix
    for _ in range(steps):
        output = model(input_ids=current, past_key_values=cache, use_cache=True)
        last = output.logits[:, -1, :]
        current = last.argmax(dim=-1, keepdim=True)
        logits.append(output.logits.detach().cpu().clone())
        tokens.append(int(current.item()))
        cache = output.past_key_values
    return torch.cat(logits, dim=1), tokens


def run_experiment(*, device="cpu", model= None, revision=None, random_model=False,
                   prefix_lengths=(8, 32), repeats=3, new_tokens=4, seed=0,
                   local_files_only=False, threads=1, atol=1e-5, rtol=1e-5):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no GPU measurements performed")
    if repeats < 1 or new_tokens < 1 or not prefix_lengths or any(n < 1 for n in prefix_lengths):
        raise ValueError("prefix lengths, repeats and new_tokens must be positive")
    if threads < 1 or atol < 0 or rtol < 0:
        raise ValueError("invalid threads or tolerances")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
    name = model or DEFAULT_MODEL
    requested_revision = resolve_revision(name, revision)
    if random_model:
        config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=2048,
                             attention_dropout=0.0)
        config._attn_implementation = "eager"
        network = Qwen2ForCausalLM(config)
        name, resolved_revision = "random-tiny-Qwen2", f"seed-{seed}"
    else:
        network = AutoModelForCausalLM.from_pretrained(
            name, revision=requested_revision, local_files_only=local_files_only,
            torch_dtype=torch.float32, attn_implementation="eager", trust_remote_code=False)
        resolved_revision = getattr(network.config, "_commit_hash", None) or requested_revision
    network = network.to(device=device, dtype=torch.float32).eval()
    config_dict = network.config.to_dict()
    result = dict(schema_version=1, status="ok", model=name,
                  model_source="random-init" if random_model else "pretrained",
                  requested_revision=requested_revision, resolved_revision=resolved_revision,
                  device=device, dtype="float32", attention_implementation="eager",
                  measurement_scope="cpu-mechanics-only" if device == "cpu" else "cuda-whole-prefix-roundtrip",
                  seed=seed, threads=threads, atol=atol, rtol=rtol, model_config=config_dict,
                  memory_notes="CPU reference KV and logits are retained; production device KV and continuation cache are dropped before restore. Byte fields distinguish storage and copy payloads, not total process peak. CUDA reference KV uses a D2H temporary followed by a CPU clone. Logits use CPU copies/clones plus concatenation; model parameters, activations, allocator reserve and growing continuation KV are not included in KV byte fields.",
                  versions=dict(python=platform.python_version(), torch=torch.__version__,
                                transformers=transformers.__version__),
                  prefix_input="deterministic synthetic token IDs, not natural-language quality evidence",
                  timing_notes="raw synchronized wall seconds; no warmup exclusion; resident hit includes setup and continuation; restore includes H2D, unpack and cache setup but not continuation; prefill is recompute only",
                  trials=[])
    with torch.inference_mode():
        for length in prefix_lengths:
            ids = (torch.arange(length, device=device).reshape(1, -1) %
                   (network.config.vocab_size - 3)) + 3
            suffix = torch.tensor([[3, 4]], device=device)
            identity = CacheIdentity.create(model=name, revision=resolved_revision,
                                            dtype="float32", position_config=config_dict,
                                            prefix_tokens=ids[0].tolist())
            for repeat in range(repeats):
                prefill, prefill_s = _timed(device, lambda: network(input_ids=ids, use_cache=True))
                layers = _layers(prefill.past_key_values)
                # Independent CPU reference only: no reference KV remains on GPU.
                reference_kv = tuple(tuple(t.detach().cpu().clone() for t in layer) for layer in layers)
                snapshot, capture_s = _timed(device, lambda: HostSnapshot.capture(layers, identity))
                (reference_logits, reference_tokens), hit_s = _timed(
                    device, lambda: _continuation(network, _cache(layers, network), suffix, new_tokens))
                del prefill, layers
                gc.collect()
                synchronize(device)
                if device == "cuda":
                    torch.cuda.empty_cache()
                def restore():
                    restored_layers = snapshot.restore(identity, device)
                    return restored_layers, _cache(restored_layers, network)
                (restored, cache), restore_s = _timed(device, restore)
                kv_equal = all(torch.equal(a, b.cpu()) for ref, actual in zip(reference_kv, restored)
                               for a, b in zip(ref, actual))
                (actual_logits, actual_tokens), continuation_s = _timed(
                    device, lambda: _continuation(network, cache, suffix, new_tokens))
                error = (actual_logits - reference_logits).abs()
                close = bool(torch.isfinite(actual_logits).all() and
                             torch.isfinite(reference_logits).all() and
                             torch.allclose(actual_logits, reference_logits, atol=atol, rtol=rtol))
                nbytes = snapshot.nbytes
                trial = dict(prefix_length=length, repeat=repeat, prefix_tokens=identity.prefix_tokens,
                             suffix_tokens=[3, 4], kv_equal=kv_equal, logits_close=close,
                             logit_positions_compared=reference_logits.shape[1],
                             greedy_equal=actual_tokens == reference_tokens,
                             max_abs_error=float(error.max()) if bool(torch.isfinite(error).all()) else None,
                             max_relative_error=float((error / reference_logits.abs().clamp_min(1e-12)).max()) if bool(torch.isfinite(error).all()) else None,
                             reference_tokens=reference_tokens, restored_tokens=actual_tokens,
                             recompute_prefill_s=prefill_s, snapshot_pack_d2h_s=capture_s,
                             resident_hit_s=hit_s, restore_unpack_setup_s=restore_s,
                             restored_continuation_s=continuation_s,
                             bytes=dict(kv_payload=nbytes, snapshot_host=nbytes,
                                        reference_kv_cpu=nbytes, pack_device_temporary=nbytes,
                                        restore_device_staging=nbytes, restored_kv=nbytes,
                                        pack_copy=nbytes, unpack_copy=nbytes,
                                        d2h=nbytes if device == "cuda" else 0,
                                        h2d=nbytes if device == "cuda" else 0,
                                        cpu_capture_copy=nbytes if device == "cpu" else 0,
                                        cpu_restore_copy=nbytes if device == "cpu" else 0,
                                        reference_kv_copy=nbytes,
                                        reference_kv_d2h=nbytes if device == "cuda" else 0,
                                        reference_kv_cpu_temporary=nbytes if device == "cuda" else 0,
                                        equality_validation_d2h=nbytes if device == "cuda" else 0,
                                        reference_logits_cpu=reference_logits.numel() * reference_logits.element_size(),
                                        restored_logits_cpu=actual_logits.numel() * actual_logits.element_size()),
                             host_pinned=bool(snapshot.packed.is_pinned()))
                trial["failure_reasons"] = [reason for passed, reason in
                                            [(kv_equal, "kv_mismatch"), (close, "logits_mismatch"),
                                             (trial["greedy_equal"], "greedy_mismatch")] if not passed]
                result["trials"].append(trial)
                if not (kv_equal and close and trial["greedy_equal"]):
                    result["status"] = "failed"
                del restored, cache, snapshot, reference_kv
    return result

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"
DEFAULT_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def resolve_revision(model, revision):
    return revision if revision is not None else (DEFAULT_REVISION if model == DEFAULT_MODEL else None)


@dataclass(frozen=True)
class CacheIdentity:
    model: str
    revision: str
    dtype: str
    position_config: str
    prefix_tokens: tuple[int, ...]

    @classmethod
    def create(cls, *, model, revision, dtype, position_config, prefix_tokens):
        return cls(model, revision, dtype,
                   json.dumps(position_config, sort_keys=True, separators=(",", ":")),
                   tuple(prefix_tokens))


def require_identity(expected, actual):
    if expected != actual:
        raise ValueError("complete-prefix cache identity mismatch")


def synchronize(device):
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


@dataclass
class HostSnapshot:
    identity: CacheIdentity
    packed: object
    shapes: tuple
    sizes: tuple
    nbytes: int

    @classmethod
    def capture(cls, layers, identity):
        import torch
        tensors = [t.detach() for layer in layers for t in layer]
        if not tensors or any(t.dtype != tensors[0].dtype for t in tensors):
            raise ValueError("snapshot requires nonempty uniform-dtype KV tensors")
        device = tensors[0].device
        sizes = tuple(t.numel() for t in tensors)
        # A single device packing allocation and a single host staging allocation.
        packed_device = torch.empty(sum(sizes), dtype=tensors[0].dtype, device=device)
        offset = 0
        for tensor, size in zip(tensors, sizes):
            # Shape the destination, not the possibly noncontiguous source:
            # source.reshape(-1) may allocate an unaccounted full-payload copy.
            packed_device[offset:offset + size].view(tensor.shape).copy_(tensor)
            offset += size
        host = torch.empty(packed_device.numel(), dtype=packed_device.dtype,
                           device="cpu", pin_memory=device.type == "cuda")
        host.copy_(packed_device, non_blocking=device.type == "cuda")
        synchronize(device)
        return cls(identity, host, tuple(tuple(t.shape) for t in tensors), sizes,
                   host.numel() * host.element_size())

    def restore(self, identity, device):
        import torch
        require_identity(self.identity, identity)
        packed_device = torch.empty(self.packed.numel(), dtype=self.packed.dtype, device=device)
        packed_device.copy_(self.packed, non_blocking=str(device).startswith("cuda"))
        # Clone to independent production tensors: account for unpack copy separately.
        tensors = [part.reshape(shape).clone() for part, shape in
                   zip(packed_device.split(self.sizes), self.shapes)]
        synchronize(device)
        return tuple((tensors[i], tensors[i + 1]) for i in range(0, len(tensors), 2))


def main(argv=None):
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="default Qwen revision is pinned; custom model defaults to its current revision, recorded in output")
    parser.add_argument("--random-model", action="store_true", help="seeded tiny real Qwen2, random-init mechanics only")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prefix-lengths", type=int, nargs="+", default=[8, 32])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--new-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--output", required=True)
    arguments = vars(parser.parse_args(argv))
    target = Path(arguments.pop("output"))
    try:
        result = run_experiment(**arguments)
    except Exception as exc:
        result = dict(schema_version=1, status="blocked", device=arguments["device"],
                      model_source="random-init" if arguments["random_model"] else "pretrained",
                      error=f"{type(exc).__name__}: {exc}", trials=[])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
