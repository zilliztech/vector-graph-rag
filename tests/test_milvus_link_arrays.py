"""Collection layout for high-degree graph records, without a running server."""

import json
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from pymilvus import DataType, MilvusClient

from vector_graph_rag.config import Settings
from vector_graph_rag.storage.milvus import MilvusStore


def make_store(monkeypatch, **options):
    monkeypatch.delenv("VGRAG_MILVUS_LINK_ARRAYS", raising=False)
    client = MagicMock()
    client.has_collection.return_value = False
    client.create_schema = MilvusClient.create_schema
    client.prepare_index_params = MilvusClient.prepare_index_params
    monkeypatch.setattr("vector_graph_rag.storage.milvus.MilvusClient", lambda **kwargs: client)
    settings = Settings(
        _env_file=None, openai_api_key="unused", collection_prefix="test", **options
    )
    return MilvusStore(settings, embedding_model=MagicMock(dimension=2))


def test_default_schema_keeps_links_dynamic(monkeypatch):
    store = make_store(monkeypatch)
    store.create_collections()
    for call in store.client.create_collection.call_args_list:
        assert [f.name for f in call.kwargs["schema"].fields] == ["id", "vector", "text"]


def test_large_hub_keeps_all_links_out_of_dynamic_metadata(monkeypatch):
    store = make_store(monkeypatch, milvus_link_arrays=True)
    store.create_collections()
    expected = {
        store.entity_collection: {"relation_ids", "passage_ids"},
        store.relation_collection: {"entity_ids", "passage_ids"},
        store.passage_collection: {"entity_ids", "relation_ids"},
    }
    for call in store.client.create_collection.call_args_list:
        schema = call.kwargs["schema"]
        schema.verify()
        arrays = {f.name: f for f in schema.fields if f.dtype == DataType.ARRAY}
        assert set(arrays) == expected[call.kwargs["collection_name"]]
        for field in arrays.values():
            assert field.element_type == DataType.VARCHAR
            assert field.params["max_capacity"] == 4096
            assert field.params["max_length"] == 64

    links = [str(UUID(int=i)) for i in range(3295)]
    assert len(json.dumps(links)) > 65536
    row = {"id": "hub", "text": "assistant", "vector": [1.0, 0.0], "relation_ids": links}
    store._upsert_entity_records([row])
    stored = store.client.upsert.call_args.kwargs["data"][0]
    assert stored["relation_ids"] == links
    assert stored["passage_ids"] == []
    assert "passage_ids" not in row

    store.insert_passages(["note"], embeddings=[[1.0, 0.0]], metadatas=[{"source": "inbox"}])
    passage = store.client.insert.call_args.kwargs["data"][0]
    assert passage["source"] == "inbox"
    assert passage["entity_ids"] == passage["relation_ids"] == []


def test_existing_dynamic_collection_requires_explicit_migration(monkeypatch):
    store = make_store(monkeypatch, milvus_link_arrays=True)
    store.client.has_collection.return_value = True
    store.client.describe_collection.return_value = {"fields": []}
    with pytest.raises(ValueError, match="collection_prefix"):
        store.create_collections()
    store.client.drop_collection.assert_not_called()
    store.client.create_collection.assert_not_called()


def test_reopen_arrays_and_reject_overflow_without_trimming(monkeypatch):
    store = make_store(monkeypatch, milvus_link_arrays=True)
    store.create_collections()
    schemas = {
        call.kwargs["collection_name"]: call.kwargs["schema"].to_dict()
        for call in store.client.create_collection.call_args_list
    }
    store.client.has_collection.return_value = True
    store.client.describe_collection.side_effect = lambda collection_name: schemas[collection_name]
    store.create_collections()
    assert store.client.create_collection.call_count == 3

    row = {"id": "r", "text": "linked", "vector": [0.0, 1.0], "passage_ids": ["p"] * 4097}
    with pytest.raises(ValueError, match="4097 links"):
        store._upsert_relation_records([row])
    store.client.upsert.assert_not_called()
    row["passage_ids"].pop()
    store._upsert_relation_records([row])
    assert len(store.client.upsert.call_args.kwargs["data"][0]["passage_ids"]) == 4096
