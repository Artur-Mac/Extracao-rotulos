"""ONNX FP32 export, INT8 dynamic quantization, numerical equivalence, and CPU latency benchmark."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

from vereda_evidence.calibration import stable_sigmoid
from vereda_evidence.models.transformer import MultiLabelSequenceClassifier


class _OnnxLogitsWrapper(torch.nn.Module):
    """Thin wrapper returning raw logits tensor for ONNX export."""

    def __init__(self, classifier: MultiLabelSequenceClassifier) -> None:
        super().__init__()
        self.classifier = classifier

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.classifier(input_ids=input_ids, attention_mask=attention_mask)
        return out["logits"]


def benchmark_cpu_equivalent(
    checkpoint_dir: str | Path,
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
    sample_texts: Sequence[str],
    max_length: int = 512,
    temperature_tau: float = 1.0,
    max_prob_diff_tolerance: float = 0.01,
    num_threads: int = 4,
    warmup_runs: int = 5,
) -> dict[str, Any]:
    """Benchmark PyTorch CPU, ONNX FP32, and ONNX INT8 under identical conditions.

    Matches thread count (intra-op = num_threads, inter-op = 1), batch_size = 1,
    identical warmup iterations, and reports tokenization latency separately.
    """
    ckpt = Path(checkpoint_dir)
    fp32_path = Path(fp32_onnx_path)
    int8_path = Path(int8_onnx_path)
    bench_texts = list(sample_texts[:50])

    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = MultiLabelSequenceClassifier.from_checkpoint(ckpt)
    model.eval()
    model.cpu()
    wrapper = _OnnxLogitsWrapper(model)
    wrapper.eval()

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(int(num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    try:
        # 1. Measure standalone tokenization latency (reported separately)
        t_tok = time.perf_counter()
        enc_padded = tokenizer(
            bench_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        tok_padded_ms = (time.perf_counter() - t_tok) * 1000.0 / len(bench_texts)

        t_tok_unpad = time.perf_counter()
        enc_unpadded = [
            tokenizer(
                txt,
                padding=False,
                truncation=True,
                max_length=max_length,
                return_tensors="np",
            )
            for txt in bench_texts
        ]
        tok_unpadded_ms = (time.perf_counter() - t_tok_unpad) * 1000.0 / len(bench_texts)
        unpadded_lens = [int(item["input_ids"].shape[1]) for item in enc_unpadded]

        ids_pad_np = enc_padded["input_ids"].astype(np.int64)
        mask_pad_np = enc_padded["attention_mask"].astype(np.int64)
        ids_pad_t = torch.tensor(ids_pad_np, dtype=torch.long)
        mask_pad_t = torch.tensor(mask_pad_np, dtype=torch.long)

        unpad_tensors = [
            (
                torch.tensor(item["input_ids"], dtype=torch.long),
                torch.tensor(item["attention_mask"], dtype=torch.long),
                item["input_ids"].astype(np.int64),
                item["attention_mask"].astype(np.int64),
            )
            for item in enc_unpadded
        ]

        # 2. PyTorch CPU (warmup + padded seq_len + unpadded natural seq_len)
        with torch.no_grad():
            for w_i in range(warmup_runs):
                wi = w_i % len(bench_texts)
                _ = wrapper(ids_pad_t[wi : wi + 1], mask_pad_t[wi : wi + 1])

            t0 = time.perf_counter()
            for i in range(len(bench_texts)):
                _ = wrapper(ids_pad_t[i : i + 1], mask_pad_t[i : i + 1])
            pt_padded_ms = (time.perf_counter() - t0) * 1000.0 / len(bench_texts)

            for w_i in range(warmup_runs):
                wi = w_i % len(bench_texts)
                _ = wrapper(unpad_tensors[wi][0], unpad_tensors[wi][1])

            t0_u = time.perf_counter()
            for i in range(len(bench_texts)):
                _ = wrapper(unpad_tensors[i][0], unpad_tensors[i][1])
            pt_unpadded_ms = (time.perf_counter() - t0_u) * 1000.0 / len(bench_texts)

            pt_logits = np.vstack([
                wrapper(unpad_tensors[i][0], unpad_tensors[i][1]).numpy()
                for i in range(len(bench_texts))
            ])
        pt_probs = stable_sigmoid(pt_logits / temperature_tau)

        # Also evaluate padded equivalence on full batch
        with torch.no_grad():
            pt_logits_padded = wrapper(ids_pad_t, mask_pad_t).numpy()
        pt_probs_padded = stable_sigmoid(pt_logits_padded / temperature_tau)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(num_threads)
        sess_opts.inter_op_num_threads = 1

        def _run_ort(onnx_file: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
            sess = ort.InferenceSession(str(onnx_file), sess_options=sess_opts, providers=["CPUExecutionProvider"])
            for w_i in range(warmup_runs):
                wi = w_i % len(bench_texts)
                _ = sess.run(
                    ["logits"],
                    {"input_ids": ids_pad_np[wi : wi + 1], "attention_mask": mask_pad_np[wi : wi + 1]},
                )

            t_start = time.perf_counter()
            for i in range(len(bench_texts)):
                _ = sess.run(
                    ["logits"],
                    {"input_ids": ids_pad_np[i : i + 1], "attention_mask": mask_pad_np[i : i + 1]},
                )
            padded_ms = (time.perf_counter() - t_start) * 1000.0 / len(bench_texts)

            for w_i in range(warmup_runs):
                wi = w_i % len(bench_texts)
                _ = sess.run(
                    ["logits"],
                    {"input_ids": unpad_tensors[wi][2], "attention_mask": unpad_tensors[wi][3]},
                )

            t_start_u = time.perf_counter()
            unpad_logits_list = []
            for i in range(len(bench_texts)):
                res = sess.run(
                    ["logits"],
                    {"input_ids": unpad_tensors[i][2], "attention_mask": unpad_tensors[i][3]},
                )[0]
                unpad_logits_list.append(res)
            unpadded_ms = (time.perf_counter() - t_start_u) * 1000.0 / len(bench_texts)

            padded_logits = sess.run(
                ["logits"],
                {"input_ids": ids_pad_np, "attention_mask": mask_pad_np},
            )[0]
            return (
                stable_sigmoid(padded_logits / temperature_tau),
                stable_sigmoid(np.vstack(unpad_logits_list) / temperature_tau),
                padded_ms,
                unpadded_ms,
            )

        fp32_probs_pad, fp32_probs_unpad, fp32_pad_ms, fp32_unpad_ms = _run_ort(fp32_path)
        int8_probs_pad, int8_probs_unpad, int8_pad_ms, int8_unpad_ms = _run_ort(int8_path)

        fp32_diff = float(np.max(np.abs(pt_probs_padded - fp32_probs_pad)))
        int8_diff = float(np.max(np.abs(pt_probs_padded - int8_probs_pad)))
        int8_mean_diff = float(np.mean(np.abs(pt_probs_padded - int8_probs_pad)))
        fp32_diff_unpad = float(np.max(np.abs(pt_probs - fp32_probs_unpad)))
        int8_diff_unpad = float(np.max(np.abs(pt_probs - int8_probs_unpad)))

        fp32_size_mb = fp32_path.stat().st_size / (1024 * 1024)
        fp32_data = Path(str(fp32_path) + ".data")
        if fp32_data.exists():
            fp32_size_mb += fp32_data.stat().st_size / (1024 * 1024)
        int8_size_mb = int8_path.stat().st_size / (1024 * 1024)

        int8_within_tol = int8_diff < max_prob_diff_tolerance
        recommended_artifact = str(int8_path if int8_within_tol else fp32_path)

        return {
            "checkpoint_dir": str(ckpt),
            "n_benchmark_listings": len(bench_texts),
            "benchmark_conditions": {
                "batch_size": 1,
                "threads_intra_op": int(num_threads),
                "threads_inter_op": 1,
                "warmup_runs": int(warmup_runs),
                "max_length": int(max_length),
                "padded_seq_len": int(ids_pad_np.shape[1]),
                "unpadded_seq_len_mean": round(float(np.mean(unpadded_lens)), 1),
                "unpadded_seq_len_median": int(np.median(unpadded_lens)),
                "unpadded_seq_len_max": int(np.max(unpadded_lens)),
                "tokenization_included_in_model_ms": False,
                "tokenization_padded_ms_per_listing": round(tok_padded_ms, 2),
                "tokenization_unpadded_ms_per_listing": round(tok_unpadded_ms, 2),
            },
            "fp32_onnx_path": str(fp32_path),
            "int8_onnx_path": str(int8_path),
            "fp32_size_mb": round(fp32_size_mb, 2),
            "int8_size_mb": round(int8_size_mb, 2),
            "pytorch_cpu_ms_per_listing": round(pt_padded_ms, 2),
            "onnx_fp32_cpu_ms_per_listing": round(fp32_pad_ms, 2),
            "onnx_int8_cpu_ms_per_listing": round(int8_pad_ms, 2),
            "pytorch_cpu_unpadded_ms_per_listing": round(pt_unpadded_ms, 2),
            "onnx_fp32_cpu_unpadded_ms_per_listing": round(fp32_unpad_ms, 2),
            "onnx_int8_cpu_unpadded_ms_per_listing": round(int8_unpad_ms, 2),
            "max_prob_diff_fp32_vs_pytorch": round(fp32_diff, 6),
            "max_prob_diff_int8_vs_pytorch": round(int8_diff, 6),
            "max_prob_diff_fp32_vs_pytorch_unpadded": round(fp32_diff_unpad, 6),
            "max_prob_diff_int8_vs_pytorch_unpadded": round(int8_diff_unpad, 6),
            "mean_prob_diff_int8_vs_pytorch": round(int8_mean_diff, 6),
            "tolerance": max_prob_diff_tolerance,
            "int8_within_tolerance": bool(int8_within_tol),
            "fallback_f6_triggered": bool(not int8_within_tol),
            "recommended_production_artifact": recommended_artifact,
        }
    finally:
        torch.set_num_threads(prev_threads)


def export_and_benchmark_onnx(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    sample_texts: Sequence[str],
    max_length: int = 256,
    temperature_tau: float = 1.0,
    max_prob_diff_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Export trained classifier to ONNX FP32 + INT8 and benchmark CPU latency & fidelity."""
    ckpt = Path(checkpoint_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = MultiLabelSequenceClassifier.from_checkpoint(ckpt)
    model.eval()
    model.cpu()

    wrapper = _OnnxLogitsWrapper(model)
    wrapper.eval()

    dummy = tokenizer(
        list(sample_texts[:2]),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    fp32_path = out_dir / "vereda_winner_fp32.onnx"
    int8_path = out_dir / "vereda_winner_int8.onnx"

    torch.onnx.export(
        wrapper,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=18,
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    return benchmark_cpu_equivalent(
        checkpoint_dir=ckpt,
        fp32_onnx_path=fp32_path,
        int8_onnx_path=int8_path,
        sample_texts=sample_texts,
        max_length=max_length,
        temperature_tau=temperature_tau,
        max_prob_diff_tolerance=max_prob_diff_tolerance,
        num_threads=4,
        warmup_runs=5,
    )
