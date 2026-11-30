"""Dev evaluation for the live V4.7 Windows Transformers trainer."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import random
import json
import os
from pathlib import Path
import time
import uuid

from scripts.neral_v47_data import jsonl
from scripts.neral_v47_regression import read_frozen_plan

SETTINGS = dict(do_sample=False, enable_thinking=False, max_new_tokens=384, context_limit=1536)


@contextmanager
def preserve_evaluation_rng():
    """Prevent greedy Dev generation or its helpers from perturbing Trainer RNG state."""
    python_state = random.getstate()
    try:
        import numpy as np
        numpy_state = np.random.get_state()
    except ImportError:
        np = None
        numpy_state = None
    import torch
    cpu_state = torch.random.get_rng_state().clone()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        if np is not None and numpy_state is not None:
            np.random.set_state(numpy_state)
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def paired_counts(baseline: dict[str, bool], current: dict[str, bool]) -> tuple[int, int]:
    if set(baseline) != set(current) or any(type(v) is not bool for v in (*baseline.values(), *current.values())):
        raise ValueError("Paired Dev evaluation must contain the same task IDs and boolean grades")
    return (sum(not baseline[k] and current[k] for k in baseline),
            sum(baseline[k] and not current[k] for k in baseline))


def confirm_dev75_after_dev25(receipt: dict) -> bool:
    return int(receipt.get("losses", -1)) > 0


def stop_on_confirmed_dev75(receipts: list[dict]) -> bool:
    return bool(receipts and receipts[-1].get("suite") == "dev_confirm"
                and int(receipts[-1].get("losses", 0)) > 0)


def generation_inputs(model, inputs):
    """Keep prompt IDs with a frozen CPU embedding; Accelerate stages activations."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if not getattr(base, "_neral_cpu_input_embedding", False):
        return inputs
    embedding = base.get_input_embeddings()
    if embedding.weight.device.type != "cpu" or embedding.weight.requires_grad:
        raise RuntimeError("Frozen CPU input embedding is not in its qualified state")
    prepared = dict(inputs)
    ids = prepared.get("input_ids")
    if ids is None:
        raise ValueError("Dev generation requires the actual prompt input_ids")
    # This model's input embedding is intentionally CPU-offloaded. Passing CUDA
    # input_ids/inputs_embeds bypassed its normal dispatch path and triggered a
    # bitsandbytes illegal-memory-access on Windows. Let generate() perform the
    # frozen embedding lookup on CPU; Accelerate's layer hooks stage activations.
    for key, value in tuple(prepared.items()):
        if hasattr(value, "to") and hasattr(value, "device"):
            prepared[key] = value.to(device=embedding.weight.device)
    return prepared


@contextmanager
def temporary_cuda_norms(model, device):
    """Move only small CPU-resident normalization layers for generation.

    The qualified profile keeps the large input embedding on CPU. Its small
    lookup output must be staged to the decoder device before the first NF4
    layer. Some Transformers/PEFT paths also leave FP32 Qwen RMSNorm weights on
    CPU; those small norms follow the activation device and are restored after
    evaluation. Any other CPU parameter is
    an unexpected placement and fails closed.
    """
    import torch

    device = torch.device(device)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    embedding = base.get_input_embeddings()
    moved = []
    moved_parameter_ids = set()
    hooks = []
    try:
        if getattr(base, "_neral_cpu_input_embedding", False):
            if embedding.weight.device.type != "cpu" or embedding.weight.requires_grad:
                raise RuntimeError("Frozen CPU input embedding is not in its qualified state")

            def stage_embedding_output(_module, _inputs, output):
                if not torch.is_tensor(output):
                    raise RuntimeError("Qwen input embedding returned a non-tensor output")
                return output if output.device == device else output.to(device=device)

            hooks.append(embedding.register_forward_hook(stage_embedding_output))

            def stage_decoder_inputs(_module, args, kwargs):
                positional_keys = ("input_ids", "attention_mask", "position_ids",
                                   "past_key_values", "inputs_embeds")
                staged_keys = {"attention_mask", "position_ids", "cache_position",
                               "token_type_ids", "inputs_embeds"}
                staged_args = list(args)
                for index, key in enumerate(positional_keys):
                    if key in staged_keys and index < len(staged_args):
                        value = staged_args[index]
                        if torch.is_tensor(value) and value.device != device:
                            staged_args[index] = value.to(device=device)
                for key in staged_keys:
                    value = kwargs.get(key)
                    if torch.is_tensor(value) and value.device != device:
                        kwargs[key] = value.to(device=device)
                return tuple(staged_args), kwargs

            hooks.append(base.model.register_forward_pre_hook(stage_decoder_inputs, with_kwargs=True))
        for name, module in base.named_modules():
            direct = list(module.parameters(recurse=False))
            if not direct or "norm" not in type(module).__name__.lower():
                continue
            devices = {parameter.device for parameter in direct}
            if len(devices) != 1:
                raise RuntimeError(f"Normalization module has mixed devices during Dev generation: {name}")
            original = next(iter(devices))
            if sum(parameter.numel() for parameter in direct) > 1_000_000:
                raise RuntimeError(f"Unexpectedly large normalization module during Dev generation: {name}")
            moved.append((module, original))
            moved_parameter_ids.update(id(parameter) for parameter in direct)

            def place_for_input(mod, args):
                if not args or not hasattr(args[0], "device"):
                    raise RuntimeError("Qwen normalization received no tensor input")
                target = args[0].device
                if any(parameter.device != target for parameter in mod.parameters(recurse=False)):
                    mod.to(device=target)
                if any(parameter.device != target for parameter in mod.parameters(recurse=False)):
                    raise RuntimeError("Qwen normalization could not follow its activation device")

            hooks.append(module.register_forward_pre_hook(place_for_input))
            if any(parameter.device.type == "cpu" for parameter in direct):
                module.to(device=device)
                if any(parameter.device != device for parameter in module.parameters(recurse=False)):
                    raise RuntimeError(f"Could not stage CPU normalization for Dev generation: {name}")
            if module is embedding:
                continue

        embedding_parameters = {id(parameter) for parameter in embedding.parameters()}
        unexpected = [name for name, parameter in base.named_parameters()
                      if parameter.device.type == "cpu"
                      and id(parameter) not in embedding_parameters
                      and id(parameter) not in moved_parameter_ids]
        if unexpected:
            raise RuntimeError("Unexpected CPU-resident model parameters during Dev generation: "
                               + ", ".join(unexpected[:12]))
        yield
    finally:
        for hook in reversed(hooks):
            hook.remove()
        for module, original in reversed(moved):
            module.to(device=original)


def activate_generation_cuda(device):
    """Select and touch the pinned CUDA device before quantized inference."""
    import torch

    device = torch.device(device)
    if device.type != "cuda":
        raise RuntimeError("V4.7 paired Dev generation requires the pinned CUDA device")
    torch.cuda.set_device(device)
    stream = torch.cuda.current_stream(device)
    with torch.cuda.device(device), torch.cuda.stream(stream):
        torch.empty(1, device=device).zero_()
    stream.synchronize()


def resolve_bnb_stream_device(requested_index, *, expected_index: int, current_index: int) -> int:
    """Resolve bitsandbytes' unindexed CUDA device to the pinned active GPU.

    bitsandbytes passes ``tensor.device.index`` to PyTorch's private raw-stream
    API. An unindexed ``cuda`` device yields ``None``, but that API requires an
    integer device index. Resolving None is safe only when the active CUDA
    device is the one pinned for this evaluation; all other cases fail closed.
    """
    if type(expected_index) is not int or expected_index < 0:
        raise RuntimeError("Pinned bitsandbytes CUDA device index is invalid")
    if type(current_index) is not int or current_index != expected_index:
        raise RuntimeError("Active CUDA device differs from the pinned Dev device")
    if requested_index is None:
        return current_index
    if type(requested_index) is not int or requested_index != expected_index:
        raise RuntimeError("bitsandbytes requested a different CUDA device")
    return requested_index


@contextmanager
def explicit_bnb_stream_device(device):
    """Adapt only bitsandbytes' raw-stream lookup for an unindexed CUDA tensor."""
    import torch
    import bitsandbytes.backends.cuda.ops as bnb_ops

    device = torch.device(device)
    if device.type != "cuda":
        raise RuntimeError("bitsandbytes stream adapter requires a CUDA device")
    expected = device.index if device.index is not None else torch.cuda.current_device()
    if torch.cuda.current_device() != expected:
        raise RuntimeError("Active CUDA device differs from the pinned Dev device")
    original = bnb_ops._get_raw_stream

    def get_raw_stream(requested_index):
        index = resolve_bnb_stream_device(
            requested_index, expected_index=expected,
            current_index=torch.cuda.current_device(),
        )
        return original(index)

    bnb_ops._get_raw_stream = get_raw_stream
    try:
        yield
    finally:
        bnb_ops._get_raw_stream = original


def evaluate_live_suite(model, tokenizer, *, suite: str, suites_dir: Path, train_path: Path,
                        baseline: dict[str, bool], observe_peak):
    """Grade base and current adapter in one loaded model to preserve the VRAM budget."""
    if suite not in ("dev25", "dev_confirm"):
        raise ValueError("Only sealed development suites may run during training")
    files = {name: Path(suites_dir) / f"{name}.jsonl" for name in
             ("dev25", "dev_confirm", "holdout")}
    plan = read_frozen_plan(Path(suites_dir) / "manifest.json", files, Path(train_path))
    rows = list(jsonl(files[suite]))
    members = plan["suites"][suite]["members"]
    if [dict(id=row["id"], domain=row["domain"]) for row in rows] != members:
        raise ValueError("Sealed development membership changed")
    ids = {row["id"] for row in rows}
    if set(baseline) != ids or any(type(value) is not bool for value in baseline.values()):
        raise ValueError(f"Missing exact paired baseline for {suite}")
    grader = Path(__file__).with_name("neral_v46_eval.py")
    from scripts.neral_v47_sources import sha_file
    if sha_file(grader) != plan["grader_sha256"]:
        raise ValueError("Frozen development grader fingerprint changed")
    from scripts.neral_v46_eval import grade

    encoded_rows = [tokenizer.apply_chat_template(
        row["messages"], tokenize=True, add_generation_prompt=True,
        enable_thinking=SETTINGS["enable_thinking"], return_dict=True) for row in rows]
    if any(len(item["input_ids"]) + SETTINGS["max_new_tokens"] > SETTINGS["context_limit"]
           for item in encoded_rows):
        raise ValueError("Development prompt exceeds the frozen context limit")

    import torch
    was_training = model.training
    was_cache = getattr(model.config, "use_cache", None)
    model.eval()
    model.config.use_cache = True
    results: dict[str, dict[str, bool]] = {"baseline": {}, "candidate": {}}
    records = []
    try:
        with preserve_evaluation_rng(), torch.inference_mode():
            arms = (("baseline", model.disable_adapter()), ("candidate", nullcontext()))
            for arm, adapter_context in arms:
                with adapter_context:
                    for row, encoded in zip(rows, encoded_rows, strict=True):
                        generation_device = torch.device("cuda", torch.cuda.current_device())
                        base = model.get_base_model() if hasattr(model, "get_base_model") else model
                        embed_device = base.get_input_embeddings().weight.device
                        input_device = (embed_device if getattr(base, "_neral_cpu_input_embedding", False)
                                        else generation_device)
                        inputs = {key: torch.tensor([values], device=input_device)
                                  for key, values in encoded.items()}
                        input_tokens = inputs["input_ids"].shape[1]
                        activate_generation_cuda(generation_device)
                        observe_peak()
                        started = time.monotonic()
                        with temporary_cuda_norms(model, generation_device), \
                             explicit_bnb_stream_device(generation_device):
                            generated = model.generate(**generation_inputs(model, inputs),
                                                       do_sample=SETTINGS["do_sample"],
                                                       max_new_tokens=SETTINGS["max_new_tokens"])[0, input_tokens:]
                        peak = observe_peak()
                        tokens = generated.tolist()
                        end = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
                        truncated = len(tokens) == SETTINGS["max_new_tokens"] and tokens[-1] not in end
                        correct = not truncated and grade(
                            row, tokenizer.decode(tokens, skip_special_tokens=True), plan["docker_image"])
                        results[arm][row["id"]] = bool(correct)
                        records.append(dict(arm=arm, id=row["id"], correct=bool(correct),
                                            truncated=truncated, vram_mib=int(peak),
                                            seconds=time.monotonic() - started))
    finally:
        if was_cache is not None:
            model.config.use_cache = was_cache
        if was_training:
            model.train()
    if results["baseline"] != baseline:
        raise ValueError("Live raw-base Dev baseline differs from the sealed launch baseline")
    gains, losses = paired_counts(baseline, results["candidate"])
    return dict(suite=suite, suite_sha256=plan["suites"][suite]["sha256"],
                grader_sha256=plan["grader_sha256"], baseline=results["baseline"],
                candidate=results["candidate"], gains=gains, losses=losses,
                passed=sum(results["candidate"].values()), records=records)


def normalize_dev_baselines(baselines):
    """Normalize JSON stringified and native integer Dev keys without weakening validation."""
    if not isinstance(baselines, dict):
        raise ValueError("Approved paired Dev baselines must be an object")
    normalized = {}
    for raw_key, values in baselines.items():
        if type(raw_key) is int:
            n = raw_key
        elif type(raw_key) is str and raw_key in ("25", "75"):
            n = int(raw_key)
        else:
            raise ValueError(f"Unsupported paired Dev baseline key: {raw_key!r}")
        if n not in (25, 75) or n in normalized:
            raise ValueError(f"Duplicate or unsupported paired Dev baseline key: {raw_key!r}")
        if (not isinstance(values, dict) or len(values) != n
                or any(type(task_id) is not str or type(correct) is not bool
                       for task_id, correct in values.items())):
            raise ValueError(f"Dev-{n} baseline must contain exactly {n} string IDs and boolean grades")
        normalized[n] = dict(values)
    if set(normalized) != {25, 75}:
        raise ValueError("Both approved Dev-25 and Dev-75 baselines are required")
    return normalized


def _atomic_json(path: Path, value: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_checkpoint_live(model, tokenizer, *, step: int, suites_dir: Path, train_path: Path,
                             baselines, output_dir: Path, observe_peak,
                             checkpoint: Path, expected_identity: dict,
                             evaluation_state_path: Path | None = None):
    """Evaluate only after verifying a complete checkpoint; keep failed evaluations resumable."""
    if type(step) is not int or step <= 0 or step % 100:
        raise ValueError("Integrated Dev evaluation requires a positive 100-step boundary")
    from scripts.neral_v47_pause import validate_checkpoint

    checkpoint = Path(checkpoint).resolve()
    validate_checkpoint(checkpoint, expected_identity)
    checkpoint_manifest = checkpoint / "pause_manifest.json"
    baseline_map = normalize_dev_baselines(baselines)
    baseline_sha = hashlib.sha256(json.dumps(
        {str(n): values for n, values in baseline_map.items()},
        sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    identity = {
        "step": step,
        "checkpoint": str(checkpoint),
        "checkpoint_manifest_sha256": _file_sha256(checkpoint_manifest),
        "dataset_sha256": _file_sha256(Path(train_path)),
        "baseline_sha256": baseline_sha,
    }
    state_path = Path(evaluation_state_path) if evaluation_state_path else (
        Path(output_dir) / f"evaluation-state-step-{step}.json")
    if state_path.is_symlink():
        raise ValueError("Evaluation state path cannot be a symlink")
    state = None
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("identity") != identity:
            raise ValueError("Pending Dev evaluation does not match this checkpoint, dataset, or baselines")
        if state.get("status") == "complete":
            result = state.get("result")
            if not isinstance(result, dict) or type(result.get("confirmed_regression")) is not bool:
                raise ValueError("Completed Dev evaluation receipt is malformed")
            return result, result["confirmed_regression"]
        if state.get("status") != "pending":
            raise ValueError("Dev evaluation state has an unknown status")
    attempts = int((state or {}).get("attempts", 0)) + 1
    state = {"identity": identity, "step": step, "status": "pending", "attempts": attempts,
             "completed_suites": list((state or {}).get("completed_suites", []))}
    _atomic_json(state_path, state)

    eval_root = Path(output_dir) / "integrated-evaluations"
    eval_root.mkdir(parents=True, exist_ok=True)
    attempt_dir = eval_root / f"step-{step:03d}-attempt-{attempts:03d}"
    if attempt_dir.exists() or attempt_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite Dev evaluation attempt {attempt_dir.name}")
    attempt_dir.mkdir()
    receipts = []
    try:
        for n, suite in ((25, "dev25"), (75, "dev_confirm")):
            receipt = evaluate_live_suite(model, tokenizer, suite=suite, suites_dir=suites_dir,
                train_path=train_path, baseline=baseline_map[n], observe_peak=observe_peak)
            receipt["step"] = step
            dest = attempt_dir / f"step-{step:03d}-dev{n}.json"
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False), encoding="utf-8")
            os.replace(temp, dest)
            receipts.append(receipt)
            state["completed_suites"] = [item["suite"] for item in receipts]
            state["receipt_paths"] = [str((attempt_dir / f"step-{step:03d}-dev{size}.json").resolve())
                                       for size in (25, 75) if size <= n]
            _atomic_json(state_path, state)
        stop = stop_on_confirmed_dev75(receipts)
        result = dict(step=step,
            suites=[{k: v for k, v in item.items() if k not in ("records", "candidate", "baseline")}
                    for item in receipts],
            confirmed_regression=stop)
        state.update(status="complete", result=result)
        _atomic_json(state_path, state)
        return result, stop
    except BaseException as exc:
        state["last_error"] = f"{type(exc).__name__}: {exc}"
        _atomic_json(state_path, state)
        raise
