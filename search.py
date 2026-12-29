"""Семантический поиск по фразам об архитектурных стилях в Pinecone."""

from __future__ import annotations

import time

from phrases import ARCHITECTURE_PHRASES
from pine import PineconeVectorClient
from test import create_openai_client, embed_texts

SEARCH_QUERIES = [
    "Какие соборы узнают по стрельчатым аркам, витражам и стремлению вверх?",
    "Где фасады изогнуты, а интерьеры полны золота и театрального декора?",
    "Какой стиль начала XX века вдохновлялся растениями и плавными линиями?",
    "Какие здания похожи на античный храм с колоннами, портиком и строгой симметрией?",
    "Какая архитектура прошлого века отказалась от орнамента и строила из стекла, стали и бетона?",
]


def phrase_id(index: int) -> str:
    return f"phrase-{index:03d}"


def upload_phrases(client, pinecone_client: PineconeVectorClient) -> None:
    """Векторизует фразы и записывает их в Pinecone вместе с исходным текстом."""
    embeddings = embed_texts(client, ARCHITECTURE_PHRASES)
    vectors = []
    for index, (phrase, embedding) in enumerate(
        zip(ARCHITECTURE_PHRASES, embeddings, strict=True),
        start=1,
    ):
        vectors.append(
            {
                "id": phrase_id(index),
                "values": embedding,
                "metadata": {"text": phrase},
            }
        )

    result = pinecone_client.upsert_vectors(vectors)
    print(f"Индекс: {pinecone_client.index_name}")
    print(f"Записано векторов: {result['upserted_count']}")
    time.sleep(5)


def run_search(client, pinecone_client: PineconeVectorClient) -> None:
    """Выполняет уникальные запросы и печатает ID и тексты из Pinecone."""
    query_embeddings = embed_texts(client, SEARCH_QUERIES)

    for query, query_vector in zip(SEARCH_QUERIES, query_embeddings, strict=True):
        print()
        print(f"Запрос: {query}")
        matches = pinecone_client.search_vectors(
            query_vector,
            top_k=5,
            include_metadata=True,
        )
        if not matches:
            print("  Pinecone ничего не вернул.")
            continue

        for match in matches:
            text = match.get("metadata", {}).get("text", "")
            print(f"  {match['id']} | score={match['score']:.4f} | {text}")


def main() -> None:
    openai_client = create_openai_client()
    pinecone_client = PineconeVectorClient()

    upload_phrases(openai_client, pinecone_client)
    run_search(openai_client, pinecone_client)


if __name__ == "__main__":
    main()
