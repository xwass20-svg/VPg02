"""Клиент для подключения и работы с векторами в Pinecone."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pinecone import Pinecone
from pinecone.index import Index

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_INDEX_NAME = "vpg02-vectors"
DEFAULT_DIMENSION = 1536
DEFAULT_METRIC = "cosine"
DEFAULT_CLOUD = "aws"
DEFAULT_REGION = "us-east-1"


class PineconeVectorClient:
    """
    Клиент векторной базы Pinecone.

    Подключается к проекту по API-ключу, при необходимости создаёт индекс
    и даёт методы записи, чтения, поиска и удаления векторов.
    """

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        dimension: int | None = None,
        metric: str | None = None,
        cloud: str | None = None,
        region: str | None = None,
        namespace: str | None = None,
        create_if_missing: bool = True,
    ) -> None:
        """
        Создаёт клиент и сразу открывает соединение с индексом.

        Вход:
            api_key: ключ Pinecone. Если не передан, берётся из PINECONE_API_KEY.
            index_name: имя индекса. Если не передано, берётся из
                PINECONE_INDEX_NAME или используется ``vpg02-vectors``.
            dimension: размерность вектора. По умолчанию 1536, как у
                ``text-embedding-3-small``.
            metric: метрика сходства: ``cosine``, ``euclidean`` или ``dotproduct``.
            cloud: облако serverless-индекса, например ``aws``.
            region: регион облака, например ``us-east-1``.
            namespace: пространство имён внутри индекса. Пустая строка —
                пространство по умолчанию.
            create_if_missing: если True и индекса нет, клиент создаёт его.

        Выход:
            None. После инициализации доступны ``self.pc`` и ``self.index``.
        """
        self.api_key = (api_key or os.getenv("PINECONE_API_KEY") or "").strip()
        if not self.api_key:
            raise ValueError("Не задан PINECONE_API_KEY. Укажите ключ в файле .env.")

        self.index_name = (
            index_name or os.getenv("PINECONE_INDEX_NAME") or DEFAULT_INDEX_NAME
        ).strip()
        self.dimension = int(
            dimension or os.getenv("PINECONE_DIMENSION") or DEFAULT_DIMENSION
        )
        self.metric = (metric or os.getenv("PINECONE_METRIC") or DEFAULT_METRIC).strip()
        self.cloud = (cloud or os.getenv("PINECONE_CLOUD") or DEFAULT_CLOUD).strip()
        self.region = (region or os.getenv("PINECONE_REGION") or DEFAULT_REGION).strip()
        self.namespace = (
            namespace if namespace is not None else os.getenv("PINECONE_NAMESPACE", "")
        ).strip()
        self.create_if_missing = create_if_missing

        self.pc: Pinecone | None = None
        self.index: Index | None = None
        self.connect()

    def connect(self) -> Index:
        """
        Подключается к Pinecone и открывает индекс.

        Вход:
            Нет. Используются поля экземпляра: api_key, index_name, dimension,
            metric, cloud, region, create_if_missing.

        Выход:
            Объект индекса Pinecone, через который идут операции с векторами.
        """
        self.pc = Pinecone(api_key=self.api_key)

        if not self.pc.indexes.exists(self.index_name):
            if not self.create_if_missing:
                raise ValueError(f"Индекс '{self.index_name}' не найден в Pinecone.")
            self.pc.indexes.create(
                name=self.index_name,
                dimension=self.dimension,
                metric=self.metric,
                deployment={
                    "deployment_type": "managed",
                    "cloud": self.cloud,
                    "region": self.region,
                },
                timeout=120,
            )

        self.index = self.pc.index(self.index_name)
        return self.index

    def upsert_vectors(
        self,
        vectors: list[dict[str, Any]],
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """
        Записывает векторы в индекс. Существующий ID перезаписывается.

        Вход:
            vectors: список словарей вида
                ``{"id": "pizza-1", "values": [0.1, ...], "metadata": {...}}``.
                Поле metadata необязательно.
            namespace: пространство имён. Если не передано, используется
                namespace клиента.

        Выход:
            Словарь ``{"upserted_count": N}`` с числом записанных векторов.
        """
        index = self._require_index()
        payload = [self._normalize_vector(item) for item in vectors]
        response = index.upsert(
            vectors=payload,
            namespace=self._namespace(namespace),
        )
        return {"upserted_count": int(response.upserted_count)}

    def fetch_vectors(
        self,
        ids: list[str],
        namespace: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """
        Читает векторы по их идентификаторам.

        Вход:
            ids: список ID, например ``["pizza-1", "pizza-2"]``.
            namespace: пространство имён. Если не передано, используется
                namespace клиента.

        Выход:
            Словарь, где ключ — ID вектора, значение — словарь
            ``{"id": ..., "values": [...], "metadata": {...}}``.
            ID, которых нет в индексе, в результат не попадают.
        """
        if not ids:
            raise ValueError("Список ids для чтения не должен быть пустым.")

        index = self._require_index()
        response = index.fetch(ids=ids, namespace=self._namespace(namespace))
        result: dict[str, dict[str, Any]] = {}
        for vector_id, vector in response.vectors.items():
            result[vector_id] = {
                "id": vector.id,
                "values": list(vector.values or []),
                "metadata": dict(vector.metadata or {}),
            }
        return result

    def search_vectors(
        self,
        vector: list[float],
        top_k: int = 5,
        namespace: str | None = None,
        filter: dict[str, Any] | None = None,
        include_values: bool = False,
        include_metadata: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Ищет ближайшие векторы к переданному запросу.

        Вход:
            vector: вектор запроса той же размерности, что и индекс.
            top_k: сколько ближайших совпадений вернуть.
            namespace: пространство имён. Если не передано, используется
                namespace клиента.
            filter: фильтр по metadata, например ``{"category": {"$eq": "pizza"}}``.
            include_values: если True, в каждом совпадении будут значения вектора.
            include_metadata: если True, в каждом совпадении будет metadata.

        Выход:
            Список словарей от наиболее похожего к наименее похожему:
            ``{"id": ..., "score": ..., "values": [...], "metadata": {...}}``.
            Поля values и metadata заполняются только если их запросили.
        """
        if top_k <= 0:
            raise ValueError("top_k должен быть положительным числом.")
        if len(vector) != self.dimension:
            raise ValueError(
                f"Размерность запроса {len(vector)} не совпадает с индексом "
                f"{self.dimension}."
            )

        index = self._require_index()
        response = index.query(
            vector=vector,
            top_k=top_k,
            namespace=self._namespace(namespace),
            filter=filter,
            include_values=include_values,
            include_metadata=include_metadata,
        )

        matches: list[dict[str, Any]] = []
        for match in response.matches:
            item: dict[str, Any] = {
                "id": match.id,
                "score": float(match.score or 0.0),
            }
            if include_values:
                item["values"] = list(match.values or [])
            if include_metadata:
                item["metadata"] = dict(match.metadata or {})
            matches.append(item)
        return matches

    def delete_vectors(
        self,
        ids: list[str] | None = None,
        namespace: str | None = None,
        delete_all: bool = False,
        filter: dict[str, Any] | None = None,
    ) -> None:
        """
        Удаляет векторы по ID, по фильтру metadata или все сразу.

        Вход:
            ids: список ID для удаления.
            namespace: пространство имён. Если не передано, используется
                namespace клиента.
            delete_all: если True, удаляет все векторы в namespace.
            filter: фильтр metadata, по которому удаляются векторы.
            Нужно передать ровно один способ: ids, filter или delete_all=True.

        Выход:
            None. Успешное удаление ничего не возвращает.
        """
        selectors = sum(
            [
                bool(ids),
                bool(filter),
                bool(delete_all),
            ]
        )
        if selectors != 1:
            raise ValueError(
                "Укажите ровно один способ удаления: ids, filter или delete_all=True."
            )

        index = self._require_index()
        index.delete(
            ids=ids,
            delete_all=delete_all,
            filter=filter,
            namespace=self._namespace(namespace),
        )

    def _require_index(self) -> Index:
        """
        Возвращает открытый индекс.

        Вход:
            Нет.

        Выход:
            Объект индекса Pinecone.

        Исключения:
            RuntimeError, если connect() ещё не открыл индекс.
        """
        if self.index is None:
            raise RuntimeError("Индекс Pinecone не открыт. Вызовите connect().")
        return self.index

    def _namespace(self, namespace: str | None) -> str:
        """
        Выбирает namespace для операции.

        Вход:
            namespace: явное значение или None, чтобы взять namespace клиента.

        Выход:
            Строка namespace, возможно пустая.
        """
        if namespace is None:
            return self.namespace
        return namespace

    def _normalize_vector(self, item: dict[str, Any]) -> dict[str, Any]:
        """
        Проверяет словарь вектора перед записью.

        Вход:
            item: словарь с ключами id, values и необязательным metadata.

        Выход:
            Тот же словарь в формате, который принимает Pinecone.
        """
        vector_id = str(item.get("id", "")).strip()
        values = item.get("values")
        if not vector_id:
            raise ValueError("У вектора должен быть непустой id.")
        if not isinstance(values, list) or not values:
            raise ValueError(f"У вектора '{vector_id}' должен быть список values.")
        if len(values) != self.dimension:
            raise ValueError(
                f"Размерность вектора '{vector_id}' равна {len(values)}, "
                f"ожидается {self.dimension}."
            )

        payload: dict[str, Any] = {"id": vector_id, "values": values}
        metadata = item.get("metadata")
        if metadata:
            payload["metadata"] = metadata
        return payload
