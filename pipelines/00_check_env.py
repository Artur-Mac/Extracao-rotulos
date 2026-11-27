"""Stage 0: Environment, ROCm RX 9070 XT, Transformers v5, and smoke test -> Gate G0."""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from vereda_evidence.config import get_project_root, load_experiments
from vereda_evidence.models.transformer import (
    MaskedWeightedBCE,
    MultiLabelSequenceClassifier,
    detect_mixed_precision,
)


def main() -> None:
    root = get_project_root()
    exp_cfg = load_experiments()
    gate_dir = root / "artifacts" / "gates"
    gate_dir.mkdir(parents=True, exist_ok=True)

    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
    hip_ver = getattr(torch.version, "hip", None)
    precision = detect_mixed_precision(exp_cfg["models"]["xlmr_base"])

    # Verify Transformers v5 TrainingArguments API uses eval_strategy
    ta_params = set(inspect.signature(transformers.TrainingArguments.__init__).parameters.keys())
    has_eval_strategy = "eval_strategy" in ta_params

    # Run 1 forward + backward smoke test on FacebookAI/xlm-roberta-base (sdpa, bs=16, seq=256)
    bs = int(exp_cfg["training"]["batch_size"])
    seq_len = int(exp_cfg["training"]["max_length"])
    model_id = exp_cfg["models"]["xlmr_base"]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    sample_texts = [
        "Apartamento com 2 vagas de garagem cobertas, elevador social, portaria 24h e aceita pets."
    ] * bs
    enc = tokenizer(
        sample_texts,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="pt",
    )

    if cuda_avail:
        torch.cuda.reset_peak_memory_stats()

    clf = MultiLabelSequenceClassifier(
        backbone_name=model_id,
        loss_fn=MaskedWeightedBCE(),
    )
    device = "cuda" if cuda_avail else "cpu"
    clf.to(device)
    clf.train()

    optimizer = torch.optim.AdamW(clf.parameters(), lr=2e-5, weight_decay=0.01)
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)
    labels = torch.randint(0, 2, (bs, 6), device=device, dtype=torch.float32)
    mask = torch.ones((bs, 6), device=device, dtype=torch.float32)

    amp_dtype = torch.bfloat16 if precision["bf16"] else torch.float16
    use_amp = (precision["bf16"] or precision["fp16"]) and cuda_avail

    # Warmup step + timed 5 steps for empirical throughput
    losses = []
    t_steps = []
    for step in range(6):
        optimizer.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = clf(input_ids=input_ids, attention_mask=attn_mask, labels=labels, label_mask=mask)
                loss = out["loss"]
        else:
            out = clf(input_ids=input_ids, attention_mask=attn_mask, labels=labels, label_mask=mask)
            loss = out["loss"]
        loss.backward()
        optimizer.step()
        if cuda_avail:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        losses.append(float(loss.detach().cpu().item()))
        if step >= 1:
            t_steps.append(dt)

    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3) if cuda_avail else 0.0
    )
    mean_step_sec = float(np.mean(t_steps))
    throughput_samples_s = bs / mean_step_sec if mean_step_sec > 0 else 0.0
    loss_finite = all(np.isfinite(x) for x in losses)

    gate_checks = {
        "cuda_available": bool(cuda_avail),
        "rx_9070_xt_detected": ("9070" in device_name) or ("radeon" in device_name.lower()),
        "eval_strategy_supported": bool(has_eval_strategy),
        "loss_finite": bool(loss_finite),
        "vram_under_12gb": bool(peak_vram_gb < 12.0),
    }
    passed = all(gate_checks.values())

    report = {
        "gate": "G0",
        "passed": passed,
        "checks": gate_checks,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "hip_version": hip_ver,
        "transformers_version": transformers.__version__,
        "device_name": device_name,
        "precision": precision,
        "smoke_batch_size": bs,
        "smoke_seq_len": seq_len,
        "smoke_losses": [round(x, 4) for x in losses],
        "peak_vram_gb": round(peak_vram_gb, 3),
        "empirical_throughput_samples_per_sec": round(throughput_samples_s, 1),
    }
    (gate_dir / "gate_G0.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
