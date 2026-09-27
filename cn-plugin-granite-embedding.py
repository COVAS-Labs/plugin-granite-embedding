"""
Granite Embedding plugin for COVAS:NEXT.
"""

from typing import Any, List, override
import json
import os
import threading

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

from lib.Logger import log
from lib.PluginBase import PluginBase, PluginManifest
from lib.PluginHelper import EmbeddingModel
from lib.PluginSettingDefinitions import ModelProviderDefinition, NumericalSetting, ParagraphSetting, PluginSettings, SelectOption, SelectSetting, SettingsGrid


DEFAULT_ONNX_THREADS = min(4, max(1, (os.cpu_count() or 1) // 2))
SETTINGS_SCHEMA_VERSION = 1


def _migrate_settings(settings: dict[str, Any], from_version: int) -> None:
    if from_version == 0:
        try:
            if int(settings.get("onnx_threads", DEFAULT_ONNX_THREADS)) > 4:
                settings["onnx_threads"] = 4
        except (TypeError, ValueError):
            pass


def _apply_pending_migrations(settings: dict[str, Any]) -> None:
    try:
        version = int(settings.get("settings_version", 0))
    except (TypeError, ValueError):
        version = 0

    while version < SETTINGS_SCHEMA_VERSION:
        _migrate_settings(settings, version)
        version += 1
        settings["settings_version"] = version


def _discover_model_files(model_dir: str) -> list[str]:
    preferred = [
        os.path.join("onnx", "model_quint8_avx2.onnx"),
        "model_quint8_avx2.onnx",
        os.path.join("onnx", "model.onnx"),
        "model.onnx",
    ]
    model_files: list[str] = []
    for relative_dir in ("", "onnx"):
        directory = os.path.join(model_dir, relative_dir)
        try:
            filenames = os.listdir(directory)
        except OSError:
            continue
        for filename in filenames:
            if filename.lower().endswith(".onnx"):
                model_files.append(os.path.join(relative_dir, filename) if relative_dir else filename)

    return sorted(set(model_files), key=lambda path: (preferred.index(path) if path in preferred else len(preferred), path))


class GraniteEmbeddingModel(EmbeddingModel):
    def __init__(self, model_dir: str, model_file: str | None = None, onnx_threads: int = DEFAULT_ONNX_THREADS):
        super().__init__("granite-embedding")
        self.model_dir = model_dir
        self.model_file = model_file
        self.onnx_threads = max(1, int(onnx_threads))
        self._session = None
        self._tokenizer = None
        self._max_length = None
        threading.Thread(target=self._warmup, name="granite-embedding-warmup", daemon=True).start()

    def _warmup(self) -> None:
        try:
            self.create_embedding("warmup")
            log("info", "Granite embedding warmup complete")
        except Exception as exc:
            log("warning", f"Granite embedding warmup failed: {exc}")

    def _find_onnx_path(self) -> str:
        model_files = _discover_model_files(self.model_dir)
        if self.model_file in model_files:
            return os.path.join(self.model_dir, self.model_file)
        if model_files:
            return os.path.join(self.model_dir, model_files[0])
        raise ValueError(f"ONNX model file not found in {self.model_dir}")

    def _get_model(self):
        if self._session is None:
            if not os.path.exists(self.model_dir):
                raise ValueError(f"Model directory not found: {self.model_dir}")

            tokenizer_path = os.path.join(self.model_dir, "tokenizer.json")
            if not os.path.exists(tokenizer_path):
                raise ValueError(f"tokenizer.json not found in {self.model_dir}")

            config_path = os.path.join(self.model_dir, "config.json")
            if os.path.exists(config_path):
                with open(config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                self._max_length = config.get("max_position_embeddings") or config.get("max_sequence_length") or config.get("max_length")

            self._tokenizer = Tokenizer.from_file(tokenizer_path)
            onnx_path = self._find_onnx_path()
            session_options = onnxruntime.SessionOptions()
            session_options.intra_op_num_threads = self.onnx_threads
            session_options.inter_op_num_threads = 1
            session_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
            log("info", f"Granite Embedding using {self.onnx_threads} CPU threads")
            self._session = onnxruntime.InferenceSession(onnx_path, sess_options=session_options)

        return self._session, self._tokenizer

    def _tokenize(self, tokenizer: Tokenizer, text: str) -> tuple[np.ndarray, np.ndarray]:
        encoding = tokenizer.encode(text)
        input_ids = np.asarray([encoding.ids], dtype=np.int64)
        attention_mask = np.asarray([encoding.attention_mask], dtype=np.int64)
        if self._max_length is not None and input_ids.shape[1] > int(self._max_length):
            input_ids = input_ids[:, : int(self._max_length)]
            attention_mask = attention_mask[:, : int(self._max_length)]
        return input_ids, attention_mask

    def _build_onnx_inputs(self, session: onnxruntime.InferenceSession, input_ids: np.ndarray, attention_mask: np.ndarray) -> dict[str, np.ndarray]:
        feed: dict[str, np.ndarray] = {}
        seq_len = input_ids.shape[1]
        for input_meta in session.get_inputs():
            lowered = input_meta.name.lower()
            if "input_ids" in lowered or lowered == "ids":
                value = input_ids
            elif "attention_mask" in lowered or lowered == "mask":
                value = attention_mask
            elif "token_type_ids" in lowered or "segment_ids" in lowered:
                value = np.zeros((1, seq_len), dtype=np.int64)
            else:
                raise ValueError(f"Unsupported ONNX input: {input_meta.name}")

            declared_type = (input_meta.type or "").lower()
            if "int32" in declared_type:
                value = value.astype(np.int32)
            feed[input_meta.name] = value
        return feed

    def create_embedding(self, input_text: str) -> tuple[str, List[float]]:
        session, tokenizer = self._get_model()
        input_ids, attention_mask = self._tokenize(tokenizer, input_text)
        outputs = session.run(None, self._build_onnx_inputs(session, input_ids, attention_mask))
        output_names = [output.name for output in session.get_outputs()]
        if "sentence_embedding" in output_names:
            embedding = outputs[output_names.index("sentence_embedding")][0]
        else:
            # Granite's sentence-transformers pooling config uses the CLS token.
            embedding = outputs[0][0, 0]
        return self.model_name, embedding.astype(float).tolist()


class GraniteEmbeddingPlugin(PluginBase):
    settings_schema_version = SETTINGS_SCHEMA_VERSION

    def __init__(self, plugin_manifest: PluginManifest):
        super().__init__(plugin_manifest)
        model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
        model_files = _discover_model_files(model_dir)
        provider_settings = []
        if len(model_files) > 1:
            provider_settings.append(
                SettingsGrid(
                    key="model",
                    label="Model",
                    fields=[
                        SelectSetting(
                            key="model_file",
                            label="Model format",
                            type="select",
                            readonly=False,
                            placeholder=None,
                            default_value=model_files[0],
                            select_options=[
                                SelectOption(key=model_file, label=model_file, value=model_file, disabled=False)
                                for model_file in model_files
                            ],
                            multi_select=False,
                        )
                    ],
                )
            )
        provider_settings.append(
            SettingsGrid(
                key="performance",
                label="Performance",
                fields=[
                    NumericalSetting(key="onnx_threads", label="CPU Threads", type="number", readonly=False, placeholder=str(DEFAULT_ONNX_THREADS), default_value=DEFAULT_ONNX_THREADS, min_value=1, max_value=max(1, os.cpu_count() or 1), step=1),
                ],
            )
        )
        self.settings_config = PluginSettings(
            key="Granite Embedding",
            label="Granite Embedding",
            icon="memory",
            grids=[SettingsGrid(key="general", label="General", fields=[ParagraphSetting(key="info_text", label=None, type="paragraph", readonly=False, placeholder=None, content="Provides local q8 IBM Granite embeddings.")])],
        )
        self.model_providers = [ModelProviderDefinition(kind="embedding", id="granite-embedding", label="Granite (Local)", settings_config=provider_settings)]

    @override
    def migrate_settings(self, settings: dict[str, Any], from_version: int) -> None:
        _migrate_settings(settings, from_version)

    @override
    def create_model(self, provider_id: str, settings: dict[str, Any]) -> EmbeddingModel:
        if provider_id == "granite-embedding":
            _apply_pending_migrations(settings)
            model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
            model_files = _discover_model_files(model_dir)
            model_file = str(settings.get("model_file", model_files[0] if model_files else ""))
            onnx_threads = int(settings.get("onnx_threads", DEFAULT_ONNX_THREADS))
            return GraniteEmbeddingModel(model_dir=model_dir, model_file=model_file, onnx_threads=onnx_threads)
        raise ValueError(f"Unknown Granite provider: {provider_id}")
