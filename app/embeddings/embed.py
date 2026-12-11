"""Embedding models for the RAG service.

Chuyển từ ``app/llm/embeddings/embed.py`` với một thay đổi hành vi có chủ đích:
``LocalEmbeddings`` KHÔNG còn âm thầm tải model từ HuggingFace khi path local
không tồn tại. Xem ``RAG_EMBEDDING_ALLOW_HF_DOWNLOAD``.

Lý do: nếu ingest bằng ``data/models/bge-m3`` rồi query
bằng một model tải từ HF, hai bên nằm ở vector space khác nhau. Không có exception
nào được raise — chỉ là kết quả retrieval tệ đi một cách khó hiểu. Fail sớm và
rõ ràng thì tốt hơn nhiều so với sai âm thầm.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable

import requests
from langchain_core.embeddings import Embeddings

from ..core.config import (
    api_key_settings,
    embedding_settings,
    resolve_path,
)

_log = logging.getLogger(__name__)

_DEFAULT_NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class LocalEmbeddings(Embeddings):
    """SentenceTransformer chạy local, bọc theo interface LangChain."""

    def __init__(self, model_name: str | None = None, allow_hf_download: bool | None = None):
        model_name = model_name or embedding_settings.MODEL_NAME
        if allow_hf_download is None:
            allow_hf_download = embedding_settings.ALLOW_HF_DOWNLOAD

        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        resolved = resolve_path(model_name)

        if resolved.exists():
            source = str(resolved)
            _log.info("LocalEmbeddings: loading from local path '%s'", resolved)
        else:
            if not allow_hf_download:
                raise FileNotFoundError(
                    f"Embedding model not found locally: {resolved}\n"
                    f"  (RAG_EMBEDDING_MODEL_NAME={model_name!r})\n"
                    f"Tải model về path đó, hoặc set "
                    f"RAG_EMBEDDING_ALLOW_HF_DOWNLOAD=true để cho phép tải từ "
                    f"HuggingFace. Lưu ý: dùng model khác lúc query so với lúc "
                    f"ingest sẽ làm retrieval sai mà không báo lỗi."
                )

            source = model_name.replace("\\", "/")
            self.model_name = source
            _log.warning(
                "LocalEmbeddings: '%s' không có local. Tải '%s' từ HuggingFace "
                "(ALLOW_HF_DOWNLOAD=true). Đảm bảo model này KHỚP với model đã dùng "
                "lúc ingest.",
                model_name,
                source,
            )

        try:
            self.model = SentenceTransformer(
                source,
                device=embedding_settings.DEVICE,
            )
        except Exception as model_err:
            raise OSError(
                f"Không load được embedding model {source!r}: {model_err}"
            ) from model_err

        model_limit = int(self.model.max_seq_length)
        requested_limit = embedding_settings.MAX_SEQ_LENGTH
        if requested_limit > model_limit:
            raise ValueError(
                "RAG_EMBEDDING_MAX_SEQ_LENGTH vượt giới hạn của model: "
                f"requested={requested_limit}, model_limit={model_limit}, "
                f"model={self.model_name!r}."
            )
        self.model.max_seq_length = requested_limit
        self.embedding_dim = int(self.model.get_sentence_embedding_dimension())
        self.batch_size = embedding_settings.BATCH_SIZE
        _log.info(
            "LocalEmbeddings ready | model=%s | device=%s | dim=%d | "
            "max_tokens=%d | batch=%d",
            self.model_name,
            embedding_settings.DEVICE,
            self.embedding_dim,
            requested_limit,
            self.batch_size,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(
            [text],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
        )[0].tolist()


class GeminiEmbeddings(Embeddings):
    """Google Generative AI embeddings."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        output_dimensionality: int | None = None,
    ):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        api_key = api_key or api_key_settings.GEMINI_API_KEY or embedding_settings.API_KEY
        model = model or embedding_settings.MODEL_NAME
        if output_dimensionality is None:
            output_dimensionality = embedding_settings.OUTPUT_DIMENSION

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY chưa được set nhưng "
                "RAG_EMBEDDING_PROVIDER=gemini."
            )

        self.model_name = model
        self.embedding_dim = output_dimensionality
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=api_key,
            output_dimensionality=output_dimensionality,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embeddings.embed_query(text)


class OpenAICompatibleEmbeddings(Embeddings):
    """HTTP adapter dùng chung cho mọi provider chuẩn OpenAI ``/embeddings``."""

    def __init__(
        self,
        provider: str,
        model_name: str,
        api_base_url: str,
        api_key: str | None = None,
        batch_size: int = 16,
        timeout: float = 30.0,
        max_retries: int = 2,
        query_input_type: str | None = None,
        passage_input_type: str | None = None,
    ):
        model = (model_name or "").strip()
        base = (api_base_url or "").strip().rstrip("/")
        if not model:
            raise ValueError(f"RAG_EMBEDDING_MODEL_NAME chưa được set cho provider {provider!r}.")
        if not base:
            raise ValueError(f"RAG_EMBEDDING_API_BASE_URL chưa được set cho provider {provider!r}.")

        self.endpoint = base if base.endswith("/embeddings") else f"{base}/embeddings"
        self._api_model = model
        self.model_name = f"{provider}:{model}"
        self.embedding_dim: int | None = None
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self._query_input_type = query_input_type
        self._passage_input_type = passage_input_type
        self._session = requests.Session()
        self._headers = {"Content-Type": "application/json"}
        if api_key and api_key.strip():
            self._headers["Authorization"] = f"Bearer {api_key.strip()}"

        _log.info(
            "OpenAICompatibleEmbeddings ready | model=%s | endpoint=%s | batch=%d",
            self.model_name,
            self.endpoint,
            self.batch_size,
        )

    def _request_batch(
        self,
        texts: list[str],
        input_type: str | None = None,
    ) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self._api_model, "input": texts}
        if input_type:
            payload["input_type"] = input_type

        for attempt in range(self.max_retries + 1):
            try:
                resp = self._session.post(
                    self.endpoint,
                    json=payload,
                    headers=self._headers,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RuntimeError(
                    f"Embedding request failed ({self.model_name}): {exc}"
                ) from exc

            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                time.sleep(0.5 * (2**attempt))
                continue

            if resp.status_code >= 400:
                detail = (resp.text or "")[:300]
                raise RuntimeError(
                    f"Embedding API error {resp.status_code} ({self.model_name}): {detail}"
                )

            items = resp.json().get("data")
            if not isinstance(items, list) or len(items) != len(texts):
                raise RuntimeError(
                    f"Unexpected embedding response shape ({self.model_name}): "
                    f"expected {len(texts)} items."
                )

            ordered = sorted(
                enumerate(items),
                key=lambda pair: pair[1].get("index", pair[0]),
            )
            vectors = [item.get("embedding") for _, item in ordered]
            if any(not isinstance(vec, list) or not vec for vec in vectors):
                raise RuntimeError(
                    f"Embedding API returned empty vector ({self.model_name})."
                )

            if self.embedding_dim is None:
                self.embedding_dim = len(vectors[0])
            return vectors

        raise RuntimeError(f"Embedding request exhausted retries ({self.model_name}).")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._request_batch(batch, input_type=self._passage_input_type))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._request_batch([text], input_type=self._query_input_type)[0]


class BedrockEmbeddings(Embeddings):
    """AWS Bedrock Runtime embeddings (dùng IAM Task Role / AWS SDK chain)."""

    def __init__(
        self,
        model_name: str,
        region_name: str | None = None,
        batch_size: int = 16,
    ):
        model = (model_name or "").strip()
        if not model:
            raise ValueError("RAG_EMBEDDING_MODEL_NAME chưa được set cho provider 'bedrock'.")

        try:
            import boto3
        except ImportError as exc:
            raise ImportError(
                "Provider 'bedrock' yêu cầu cài boto3: pip install boto3"
            ) from exc

        region = (
            region_name
            or os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or ""
        ).strip() or None
        self._client = boto3.client("bedrock-runtime", region_name=region)
        self._api_model = model
        self.model_name = f"bedrock:{model}"
        self.embedding_dim: int | None = None
        self.batch_size = max(1, int(batch_size))
        _log.info("BedrockEmbeddings ready | model=%s | region=%s", self.model_name, region)

    def _invoke(self, body: dict[str, Any]) -> dict[str, Any]:
        response = self._client.invoke_model(
            modelId=self._api_model,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )
        return json.loads(response["body"].read())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        if self._api_model.startswith("cohere."):
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                data = self._invoke({"texts": batch, "input_type": "search_document"})
                vectors.extend(data["embeddings"])
        else:
            for text in texts:
                data = self._invoke({"inputText": text})
                vectors.append(data["embedding"])

        if vectors and self.embedding_dim is None:
            self.embedding_dim = len(vectors[0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if self._api_model.startswith("cohere."):
            vec = self._invoke({"texts": [text], "input_type": "search_query"})["embeddings"][0]
        else:
            vec = self._invoke({"inputText": text})["embedding"]

        if self.embedding_dim is None:
            self.embedding_dim = len(vec)
        return vec


def _build_cloudflare() -> Embeddings:
    base_url = (embedding_settings.API_BASE_URL or "").strip()
    api_key = (embedding_settings.API_KEY or "").strip()
    if not base_url:
        raise ValueError("RAG_EMBEDDING_API_BASE_URL chưa được set cho provider 'cloudflare'.")
    if not api_key:
        raise ValueError("RAG_EMBEDDING_API_KEY chưa được set cho provider 'cloudflare'.")
    return OpenAICompatibleEmbeddings(
        provider="cloudflare",
        model_name=embedding_settings.MODEL_NAME,
        api_base_url=base_url,
        api_key=api_key,
        batch_size=embedding_settings.BATCH_SIZE,
    )


def _build_nvidia_nim() -> Embeddings:
    base_url = (embedding_settings.API_BASE_URL or "").strip() or _DEFAULT_NVIDIA_NIM_BASE_URL
    api_key = (embedding_settings.API_KEY or "").strip() or None
    model = embedding_settings.MODEL_NAME.strip()
    # Một số endpoint NIM nhận asymmetric type qua suffix "-query"/"-passage" thay vì field input_type.
    has_suffix = model.endswith("-query") or model.endswith("-passage")
    return OpenAICompatibleEmbeddings(
        provider="nvidia_nim",
        model_name=model,
        api_base_url=base_url,
        api_key=api_key,
        batch_size=embedding_settings.BATCH_SIZE,
        query_input_type=None if has_suffix else "query",
        passage_input_type=None if has_suffix else "passage",
    )


def _build_bedrock() -> Embeddings:
    return BedrockEmbeddings(
        model_name=embedding_settings.MODEL_NAME,
        batch_size=embedding_settings.BATCH_SIZE,
    )


PROVIDER_REGISTRY: dict[str, Callable[[], Embeddings]] = {
    "local": LocalEmbeddings,
    "gemini": GeminiEmbeddings,
    "cloudflare": _build_cloudflare,
    "nvidia_nim": _build_nvidia_nim,
    "bedrock": _build_bedrock,
}


def build_embeddings() -> Embeddings:
    """Tạo embedding model theo ``RAG_EMBEDDING_PROVIDER``.

    Đây là điểm duy nhất chọn embedding provider. Vector store luôn dùng cùng
    instance trả về từ đây, nên ingest và query không thể vô tình lệch model.
    """
    builder = PROVIDER_REGISTRY.get(embedding_settings.PROVIDER)
    if builder is None:
        supported = ", ".join(PROVIDER_REGISTRY)
        raise ValueError(
            f"Unsupported RAG_EMBEDDING_PROVIDER={embedding_settings.PROVIDER!r}. "
            f"Supported: {supported}"
        )
    return builder()
