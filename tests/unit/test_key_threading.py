from biomedical_graphrag.application.services.hybrid_service.qdrant_query import AsyncQdrantQuery
from biomedical_graphrag.infrastructure.qdrant_engine.qdrant_vectorstore import AsyncQdrantVectorStore


def test_vectorstore_uses_passed_key():
    vs = AsyncQdrantVectorStore(openai_api_key="sk-explicit-test")
    assert vs.openai_client.api_key == "sk-explicit-test"
    assert vs._openai_api_key == "sk-explicit-test"


def test_query_threads_key_to_vectorstore():
    q = AsyncQdrantQuery(openai_api_key="sk-through-query")
    assert q.qdrant_client.openai_client.api_key == "sk-through-query"
