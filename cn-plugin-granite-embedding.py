"""
Granite Embedding plugin for COVAS:NEXT.
"""

from typing import Any, List, override
import json
import os

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

from lib.Logger import log
from lib.PluginBase import PluginBase, PluginManifest
from lib.PluginHelper import EmbeddingModel
from lib.PluginSettingDefinitions import ModelProviderDefinition, ParagraphSetting, PluginSettings, SettingsGrid


class GraniteEmbeddingModel(EmbeddingModel):
    def __init__(self, model_dir: str):
        super().__init__("granite-embedding")
        self.model_dir = model_dir
        self._session = None
        self._tokenizer = None
        self._max_length = None

    def _find_onnx_path(self) -> str:
        candidates = [
            os.path.join(self.model_dir, "onnx", "model_quint8_avx2.onnx"),
            os.path.join(self.model_dir, "model_quint8_avx2.onnx"),
            os.path.join(self.model_dir, "onnx", "model.onnx"),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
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
            cpu_count = os.cpu_count() or 1
            thread_count = max(1, cpu_count // 4)
            session_options = onnxruntime.SessionOptions()
            session_options.intra_op_num_threads = thread_count
            session_options.inter_op_num_threads = 1
            session_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
            log("info", f"Granite Embedding using {thread_count}/{cpu_count} CPU threads")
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
    def __init__(self, plugin_manifest: PluginManifest):
        super().__init__(plugin_manifest)
        self.settings_config = PluginSettings(
            key="Granite Embedding",
            label="Granite Embedding",
            icon="memory",
            grids=[SettingsGrid(key="general", label="General", fields=[ParagraphSetting(key="info_text", label=None, type="paragraph", readonly=False, placeholder=None, content="Provides local q8 IBM Granite embeddings.")])],
        )
        self.model_providers = [ModelProviderDefinition(kind="embedding", id="granite-embedding", label="Granite Embedding (q8)", settings_config=[])]

    @override
    def create_model(self, provider_id: str, settings: dict[str, Any]) -> EmbeddingModel:
        if provider_id == "granite-embedding":
            return GraniteEmbeddingModel(model_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
        raise ValueError(f"Unknown Granite provider: {provider_id}")
