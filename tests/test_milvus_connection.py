"""Milvus backend selection for remote and local deployments."""

from unittest.mock import patch

import pytest

from vector_graph_rag.config import Settings
from vector_graph_rag.storage.milvus import MilvusStore


class TestWindowsBackend:
    def test_remote_settings_reach_all_clients(self, mock_embedding_model):
        settings = Settings(
            milvus_uri="https://example.invalid",
            milvus_token="test-token",
            milvus_db="demo",
            openai_api_key="test-key",
        )
        with (
            patch("vector_graph_rag.storage.milvus.sys.platform", "win32"),
            patch("vector_graph_rag.storage.milvus.MilvusClient") as client,
        ):
            client.return_value.list_collections.return_value = []
            MilvusStore(settings=settings, embedding_model=mock_embedding_model)
            MilvusStore.list_graphs(settings.milvus_uri, settings.milvus_token, settings.milvus_db)
            MilvusStore.delete_graph(
                "empty", settings.milvus_uri, settings.milvus_token, settings.milvus_db
            )
        assert client.call_count == 3
        for call in client.call_args_list:
            assert call.kwargs == {
                "uri": settings.milvus_uri,
                "token": "test-token",
                "db_name": "demo",
            }

    def test_local_path_explains_remote_setup(self, mock_embedding_model):
        settings = Settings(milvus_uri="local.db", openai_api_key="test-key")
        with (
            patch("vector_graph_rag.storage.milvus.sys.platform", "win32"),
            patch("vector_graph_rag.storage.milvus.MilvusClient") as client,
        ):
            with pytest.raises(ValueError, match="milvus_uri"):
                MilvusStore(settings=settings, embedding_model=mock_embedding_model)
            with pytest.raises(ValueError, match="milvus_uri"):
                MilvusStore.list_graphs()
            with pytest.raises(ValueError, match="milvus_uri"):
                MilvusStore.delete_graph("empty")
            client.assert_not_called()

    def test_lite_default_on_supported_platform(self, mock_embedding_model):
        settings = Settings(milvus_uri="local.db", openai_api_key="test-key")
        with (
            patch("vector_graph_rag.storage.milvus.sys.platform", "linux"),
            patch("vector_graph_rag.storage.milvus.MilvusClient") as client,
        ):
            MilvusStore(settings=settings, embedding_model=mock_embedding_model)
            client.assert_called_once_with(uri="local.db")
