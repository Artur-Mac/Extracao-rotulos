"""Transformers v5.x multi-label classifier with Masked BCE/ASL, LoRA (PEFT), and SDPA."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from vereda_evidence.calibration import stable_sigmoid
from vereda_evidence.metrics import compute_masked_multilabel_metrics
from vereda_evidence.schemas import ATTRIBUTE_KEYS


def detect_mixed_precision(model_name_or_path: str = "") -> dict[str, Any]:
    """Auto-detect safe mixed precision for ROCm gfx1201, CUDA T4/L4/A100, or CPU."""
    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False, "mode": "fp32", "device": "cpu"}

    name_lower = str(model_name_or_path).lower()
    is_deberta = "deberta" in name_lower or "albertina" in name_lower
    bf16_ok = bool(torch.cuda.is_bf16_supported())

    if bf16_ok:
        return {
            "bf16": True,
            "fp16": False,
            "mode": "bf16",
            "device": torch.cuda.get_device_name(0),
        }
    if is_deberta:
        return {
            "bf16": False,
            "fp16": False,
            "mode": "fp32",
            "device": torch.cuda.get_device_name(0),
        }
    return {
        "bf16": False,
        "fp16": True,
        "mode": "fp16",
        "device": torch.cuda.get_device_name(0),
    }


def compute_pos_weights(
    y_mat: np.ndarray,
    m_mat: np.ndarray,
    max_weight: float = 15.0,
) -> np.ndarray:
    """Compute per-class alpha_c = neg_c / pos_c strictly on active (m=1) training rows."""
    weights = np.ones(len(ATTRIBUTE_KEYS), dtype=np.float32)
    for j in range(len(ATTRIBUTE_KEYS)):
        valid = m_mat[:, j] > 0.5
        if not np.any(valid):
            continue
        yj = y_mat[valid, j]
        pos = float((yj > 0.5).sum())
        neg = float((yj <= 0.5).sum())
        if pos > 0 and neg > 0:
            weights[j] = float(np.clip(neg / pos, 1.0, max_weight))
    return weights


class MaskedWeightedBCE(nn.Module):
    """Equation (2) Masked Weighted Binary Cross-Entropy (Ignore Unobserved Loss)."""

    def __init__(self, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        mask_f = mask.float()
        pw = self.pos_weight.to(logits_f.device) if self.pos_weight is not None else None
        loss_mat = F.binary_cross_entropy_with_logits(
            logits_f,
            targets_f,
            pos_weight=pw,
            reduction="none",
        )
        masked = loss_mat * mask_f
        return masked.sum() / mask_f.sum().clamp_min(1.0)


class MaskedASL(nn.Module):
    """Masked Asymmetric Loss (Ridnik et al., ICCV 2021) for imbalanced partial labels."""

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 2.0,
        margin: float = 0.20,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.margin = float(margin)
        self.eps = float(eps)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        mask_f = mask.float()

        probs = torch.sigmoid(logits_f)
        probs_neg_shifted = torch.clamp(probs - self.margin, min=0.0)

        log_pos = F.logsigmoid(logits_f)
        log_neg = torch.log(torch.clamp(1.0 - probs_neg_shifted, min=self.eps))

        pos_focus = torch.pow(torch.clamp(1.0 - probs, min=0.0), self.gamma_pos) if self.gamma_pos > 0 else 1.0
        neg_focus = torch.pow(probs_neg_shifted, self.gamma_neg) if self.gamma_neg > 0 else 1.0

        loss_elem = -(targets_f * pos_focus * log_pos + (1.0 - targets_f) * neg_focus * log_neg)
        masked = loss_elem * mask_f
        return masked.sum() / mask_f.sum().clamp_min(1.0)


def _resolve_lora_target_modules(encoder: nn.Module) -> list[str]:
    """Identify attention projection linear layer names across RoBERTa/BERT/DeBERTa."""
    linear_names = {
        name.split(".")[-1]
        for name, mod in encoder.named_modules()
        if isinstance(mod, nn.Linear)
    }
    if {"query", "key", "value"}.issubset(linear_names):
        return ["query", "key", "value", "dense"]
    if {"query_proj", "key_proj", "value_proj"}.issubset(linear_names):
        return ["query_proj", "key_proj", "value_proj", "dense"]
    if {"q_proj", "k_proj", "v_proj"}.issubset(linear_names):
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    return ["query", "key", "value"]


def _load_automodel_fp32(model_name_or_path: str | Path) -> nn.Module:
    """Load AutoModel in FP32 with SDPA across Transformers v4.x and v5.x."""
    try:
        return AutoModel.from_pretrained(
            model_name_or_path,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
    except TypeError:
        return AutoModel.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.float32,
            attn_implementation="sdpa",
        )


class MultiLabelSequenceClassifier(nn.Module):
    """Encoder backbone + linear multi-label classification head (Eq. 1)."""

    def __init__(
        self,
        backbone_name: str,
        num_labels: int = 6,
        dropout: float = 0.1,
        loss_fn: nn.Module | None = None,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.10,
        freeze_bottom_layers: int = 0,
        encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_labels = num_labels
        self.dropout_p = dropout
        self.use_lora = use_lora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.freeze_bottom_layers = freeze_bottom_layers

        if encoder is not None:
            self.encoder = encoder
        else:
            # Mandatory Transformers v5.x API (with v4.x fallback): explicit dtype and attn_implementation="sdpa"
            self.encoder = _load_automodel_fp32(backbone_name)

        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

        if freeze_bottom_layers > 0:
            self._freeze_layers(freeze_bottom_layers)

        if use_lora and not isinstance(self.encoder, PeftModel):
            targets = _resolve_lora_target_modules(self.encoder)
            lora_cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=targets,
                bias="none",
            )
            self.encoder = get_peft_model(self.encoder, lora_cfg)

        self.loss_fn = loss_fn if loss_fn is not None else MaskedWeightedBCE()

    def _freeze_layers(self, n_layers: int) -> None:
        """Freeze embeddings and bottom n encoder layers (Fallback F5)."""
        for name, param in self.encoder.named_parameters():
            if "embeddings" in name:
                param.requires_grad = False
                continue
            for idx in range(n_layers):
                if f"layer.{idx}." in name:
                    param.requires_grad = False
                    break

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        label_mask: torch.Tensor | None = None,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(cls_repr))
        out: dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            m = label_mask if label_mask is not None else torch.ones_like(labels)
            out["loss"] = self.loss_fn(logits, labels, m)
        return out

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": int(total), "trainable_params": int(trainable)}

    def save_checkpoint(
        self,
        output_dir: str | Path,
        tokenizer: Any | None = None,
        merge_lora: bool = True,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Save encoder (safetensors), linear head (safetensors), tokenizer, and metadata."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        encoder_to_save = self.encoder
        saved_as_lora = False
        if isinstance(self.encoder, PeftModel):
            if merge_lora:
                merged_copy = copy.deepcopy(self.encoder).cpu()
                encoder_to_save = merged_copy.merge_and_unload()
            else:
                saved_as_lora = True

        if saved_as_lora:
            encoder_to_save.save_pretrained(out / "encoder_adapter")
        else:
            encoder_to_save.save_pretrained(out / "encoder", safe_serialization=True)

        head_state = {
            "weight": self.classifier.weight.detach().cpu().contiguous(),
            "bias": self.classifier.bias.detach().cpu().contiguous(),
        }
        safetensors_save_file(head_state, str(out / "classifier_head.safetensors"))

        if tokenizer is not None:
            tokenizer.save_pretrained(out)

        meta = {
            "backbone_name": self.backbone_name,
            "num_labels": self.num_labels,
            "dropout": self.dropout_p,
            "saved_as_lora": saved_as_lora,
        }
        if extra_meta:
            meta.update(extra_meta)
        (out / "vereda_model_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return out

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        loss_fn: nn.Module | None = None,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.10,
        freeze_bottom_layers: int = 0,
        load_head: bool = True,
    ) -> "MultiLabelSequenceClassifier":
        """Reload encoder and optional classification head from a saved checkpoint."""
        ckpt = Path(checkpoint_dir)
        meta = json.loads((ckpt / "vereda_model_meta.json").read_text(encoding="utf-8"))
        enc_dir = ckpt / "encoder"
        if enc_dir.exists():
            encoder = _load_automodel_fp32(enc_dir)
        else:
            base = _load_automodel_fp32(meta["backbone_name"])
            encoder = PeftModel.from_pretrained(base, ckpt / "encoder_adapter")

        model = cls(
            backbone_name=meta["backbone_name"],
            num_labels=int(meta["num_labels"]),
            dropout=float(meta.get("dropout", 0.1)),
            loss_fn=loss_fn,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            freeze_bottom_layers=freeze_bottom_layers,
            encoder=encoder,
        )
        head_file = ckpt / "classifier_head.safetensors"
        if load_head and head_file.exists():
            head_state = safetensors_load_file(str(head_file))
            with torch.no_grad():
                model.classifier.weight.copy_(head_state["weight"])
                model.classifier.bias.copy_(head_state["bias"])
        return model


class _MaskedMultiLabelDataset(Dataset):
    """PyTorch Dataset returning input_ids, attention_mask, labels, and label_mask."""

    def __init__(
        self,
        encodings: dict[str, Any],
        labels: np.ndarray | None = None,
        label_mask: np.ndarray | None = None,
    ) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels
        self.label_mask = label_mask

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        if self.label_mask is not None:
            item["label_mask"] = torch.tensor(self.label_mask[idx], dtype=torch.float32)
        return item


class _DynamicPadCollator:
    """Dynamic batch padding up to multiple of 8 for fast SDPA at max_length=512."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8, max_length: int = 512) -> None:
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = int(pad_to_multiple_of)
        self.max_length = int(max_length)

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        raw_max = max(int(f["input_ids"].numel()) for f in features)
        mult = self.pad_to_multiple_of
        if mult > 1 and raw_max % mult != 0:
            target_len = min(((raw_max + mult - 1) // mult) * mult, self.max_length)
        else:
            target_len = min(raw_max, self.max_length)

        bs = len(features)
        input_ids = torch.full((bs, target_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, target_len), dtype=torch.long)
        for i, f in enumerate(features):
            n = min(int(f["input_ids"].numel()), target_len)
            input_ids[i, :n] = f["input_ids"][:n]
            attention_mask[i, :n] = f["attention_mask"][:n]

        batch: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "labels" in features[0]:
            batch["labels"] = torch.stack([f["labels"] for f in features])
        if "label_mask" in features[0]:
            batch["label_mask"] = torch.stack([f["label_mask"] for f in features])
        return batch


class _MaskedMultiLabelTrainer(Trainer):
    """Custom Trainer preserving masked loss evaluation and prediction."""

    model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs.get("labels"),
            label_mask=inputs.get("label_mask"),
        )
        loss = outputs["loss"]
        return (loss, outputs) if return_outputs else loss

    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                labels=inputs.get("labels"),
                label_mask=inputs.get("label_mask"),
            )
            loss = outputs.get("loss")
            logits = outputs["logits"].detach()
        if prediction_loss_only:
            return (loss.detach() if loss is not None else None, None, None)
        labels = inputs.get("labels")
        return (
            loss.detach() if loss is not None else None,
            logits,
            labels.detach() if labels is not None else None,
        )


class _BestMacroF1Callback(TrainerCallback):
    """Tracks best inner validation macro-F1 in CPU memory to avoid disk churn."""

    def __init__(
        self,
        model_ref: MultiLabelSequenceClassifier,
        val_mask: np.ndarray,
        patience: int = 4,
    ) -> None:
        self.model_ref = model_ref
        self.val_mask = val_mask
        self.patience = patience
        self.best_macro_f1 = -1.0
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.no_improve_epochs = 0
        self.best_state_cpu: dict[str, torch.Tensor] | None = None
        self.history: list[dict[str, float]] = []

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: Any,
        control: Any,
        metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if not metrics:
            return
        macro_f1 = float(metrics.get("eval_macro_f1", -1.0))
        val_loss = float(metrics.get("eval_loss", float("inf")))
        epoch = float(metrics.get("epoch", 0.0))
        self.history.append({"epoch": epoch, "eval_macro_f1": macro_f1, "eval_loss": val_loss})

        improved = (macro_f1 > self.best_macro_f1 + 1e-5) or (
            abs(macro_f1 - self.best_macro_f1) <= 1e-5 and val_loss < self.best_val_loss
        )
        if improved:
            self.best_macro_f1 = macro_f1
            self.best_val_loss = val_loss
            self.best_epoch = int(round(epoch))
            self.no_improve_epochs = 0
            self.best_state_cpu = {
                k: v.detach().cpu().clone() for k, v in self.model_ref.state_dict().items()
            }
        else:
            self.no_improve_epochs += 1
            if self.patience > 0 and self.no_improve_epochs >= self.patience:
                control.should_training_stop = True


class MultiLabelMaskedTransformer:
    """High-level training & inference wrapper implementing Transformers v5 best practices."""

    def __init__(
        self,
        model_name_or_ckpt: str | Path,
        max_length: int = 512,
        batch_size: int = 16,
        seed: int = 42,
        is_checkpoint: bool = False,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.10,
        loss_type: str = "masked_bce",
        asl_gamma_pos: float = 0.0,
        asl_gamma_neg: float = 2.0,
        asl_margin: float = 0.20,
        freeze_bottom_layers: int = 0,
    ) -> None:
        self.model_name_or_ckpt = str(model_name_or_ckpt)
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.is_checkpoint = is_checkpoint
        self.use_lora = use_lora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.loss_type = loss_type
        self.asl_gamma_pos = asl_gamma_pos
        self.asl_gamma_neg = asl_gamma_neg
        self.asl_margin = asl_margin
        self.freeze_bottom_layers = freeze_bottom_layers

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_ckpt)
        self.precision = detect_mixed_precision(self.model_name_or_ckpt)
        self.model: MultiLabelSequenceClassifier | None = None
        self.model_id = Path(self.model_name_or_ckpt).name

    def _build_loss(self, y_train: np.ndarray | None = None, m_train: np.ndarray | None = None) -> nn.Module:
        if self.loss_type == "masked_asl":
            return MaskedASL(
                gamma_pos=self.asl_gamma_pos,
                gamma_neg=self.asl_gamma_neg,
                margin=self.asl_margin,
            )
        if y_train is not None and m_train is not None:
            pw = compute_pos_weights(y_train, m_train)
            return MaskedWeightedBCE(pos_weight=torch.tensor(pw, dtype=torch.float32))
        return MaskedWeightedBCE()

    def load_for_inference(self) -> None:
        """Load checkpoint directly for zero-shot / evaluation inference."""
        if not self.is_checkpoint:
            raise ValueError("load_for_inference requires is_checkpoint=True")
        self.model = MultiLabelSequenceClassifier.from_checkpoint(self.model_name_or_ckpt)
        if torch.cuda.is_available():
            self.model.to("cuda")
        self.model.eval()

    def fit(
        self,
        train_texts: Sequence[str],
        y_train: np.ndarray,
        m_train: np.ndarray,
        val_texts: Sequence[str],
        y_val: np.ndarray,
        m_val: np.ndarray,
        epochs: int = 10,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.10,
        patience: int = 4,
        gradient_accumulation_steps: int = 1,
        output_dir: str | Path = "/tmp/vereda_trainer_tmp",
    ) -> dict[str, Any]:
        """Fine-tune model with Mosbach schedule, AdamW bias correction, and val F1 selection."""
        set_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        loss_fn = self._build_loss(y_train, m_train)
        if self.is_checkpoint:
            self.model = MultiLabelSequenceClassifier.from_checkpoint(
                self.model_name_or_ckpt,
                loss_fn=loss_fn,
                use_lora=self.use_lora,
                lora_r=self.lora_r,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                freeze_bottom_layers=self.freeze_bottom_layers,
            )
        else:
            self.model = MultiLabelSequenceClassifier(
                backbone_name=self.model_name_or_ckpt,
                loss_fn=loss_fn,
                use_lora=self.use_lora,
                lora_r=self.lora_r,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                freeze_bottom_layers=self.freeze_bottom_layers,
            )

        self.precision = detect_mixed_precision(self.model.backbone_name)

        # Dynamic batch padding cuts O(L^2) compute substantially for max_length=512
        enc_tr = self.tokenizer(
            list(train_texts),
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        enc_va = self.tokenizer(
            list(val_texts),
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )

        ds_tr = _MaskedMultiLabelDataset(enc_tr, y_train, m_train)
        ds_va = _MaskedMultiLabelDataset(enc_va, y_val, m_val)
        pad_id = 0 if self.tokenizer.pad_token_id is None else int(self.tokenizer.pad_token_id)
        collator = _DynamicPadCollator(pad_token_id=pad_id, pad_to_multiple_of=8, max_length=self.max_length)

        def _compute_val_metrics(eval_pred: Any) -> dict[str, float]:
            logits = eval_pred.predictions
            probs = stable_sigmoid(logits)
            res = compute_masked_multilabel_metrics(y_val, probs, m_val, threshold=0.5)
            return {
                "macro_f1": res["macro_f1"],
                "micro_f1": res["micro_f1"],
            }

        best_cb = _BestMacroF1Callback(self.model, val_mask=m_val, patience=patience)
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=float(epochs),
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size * 2,
            gradient_accumulation_steps=max(1, int(gradient_accumulation_steps)),
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_steps=warmup_ratio,
            lr_scheduler_type="linear",
            optim="adamw_torch",
            eval_strategy="epoch",
            save_strategy="no",
            logging_strategy="epoch",
            bf16=self.precision["bf16"],
            fp16=self.precision["fp16"],
            remove_unused_columns=False,
            dataloader_num_workers=0,
            seed=self.seed,
            report_to="none",
        )

        trainer = _MaskedMultiLabelTrainer(
            model=self.model,
            args=training_args,
            train_dataset=ds_tr,
            eval_dataset=ds_va,
            data_collator=collator,
            processing_class=self.tokenizer,
            compute_metrics=_compute_val_metrics,
            callbacks=[best_cb],
        )

        t0 = time.perf_counter()
        trainer.train()
        train_sec = time.perf_counter() - t0

        if best_cb.best_state_cpu is not None:
            self.model.load_state_dict(best_cb.best_state_cpu)
        if torch.cuda.is_available():
            self.model.to("cuda")
        self.model.eval()

        peak_vram_gb = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )
        param_counts = self.model.count_parameters()
        return {
            "best_val_macro_f1": float(best_cb.best_macro_f1),
            "best_val_loss": float(best_cb.best_val_loss),
            "best_epoch": int(best_cb.best_epoch),
            "epochs_configured": int(epochs),
            "train_seconds": round(train_sec, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "precision_mode": self.precision["mode"],
            **param_counts,
        }

    def predict_logits(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        """Predict raw log-odds of shape (N, 6) in mini-batches."""
        if self.model is None:
            if self.is_checkpoint:
                self.load_for_inference()
            else:
                raise RuntimeError("Model has not been fitted or loaded.")

        assert self.model is not None
        self.model.eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        bs = batch_size or (self.batch_size * 2)

        all_logits: list[np.ndarray] = []
        text_list = list(texts)
        use_amp = self.precision["bf16"] or self.precision["fp16"]
        amp_dtype = torch.bfloat16 if self.precision["bf16"] else torch.float16

        with torch.no_grad():
            for i in range(0, len(text_list), bs):
                batch_txt = text_list[i : i + bs]
                enc = self.tokenizer(
                    batch_txt,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                if use_amp and device == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        out = self.model(input_ids=input_ids, attention_mask=attn_mask)
                else:
                    out = self.model(input_ids=input_ids, attention_mask=attn_mask)
                all_logits.append(out["logits"].float().cpu().numpy())

        return np.vstack(all_logits) if all_logits else np.zeros((0, len(ATTRIBUTE_KEYS)), dtype=np.float32)

    def predict_proba(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        """Predict sigmoid probabilities of shape (N, 6)."""
        return stable_sigmoid(self.predict_logits(texts, batch_size=batch_size))

    def save_checkpoint(
        self,
        output_dir: str | Path,
        merge_lora: bool = True,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Persist trained model checkpoint and tokenizer."""
        if self.model is None:
            raise RuntimeError("No model initialized to save.")
        return self.model.save_checkpoint(
            output_dir=output_dir,
            tokenizer=self.tokenizer,
            merge_lora=merge_lora,
            extra_meta=extra_meta,
        )
