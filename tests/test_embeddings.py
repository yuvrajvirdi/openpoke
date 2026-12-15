from server.services.execution import embeddings
from server.services.execution.embeddings import EmbeddingCache


async def test_each_agent_is_embedded_once_and_remembered(tmp_path, monkeypatch):
    requests = []

    async def fake_request(*, model, texts, dimensions):
        requests.append(list(texts))
        return [[float(len(text)), 1.0] for text in texts]

    monkeypatch.setattr(embeddings, "request_embeddings", fake_request)
    path = tmp_path / "embeddings.json"
    first = await EmbeddingCache(path, "m")(["query one", "agent a", "agent bb"])
    second = await EmbeddingCache(path, "m")(["query two", "agent a", "agent bb", "agent ccc"])

    assert requests == [["query one", "agent a", "agent bb"], ["query two", "agent ccc"]]
    assert first[1:] == second[1:3]
    assert len(second) == 4


async def test_large_rosters_are_embedded_in_batches(tmp_path, monkeypatch):
    sizes = []

    async def fake_request(*, model, texts, dimensions):
        sizes.append(len(texts))
        return [[1.0, float(i)] for i, _ in enumerate(texts)]

    monkeypatch.setattr(embeddings, "request_embeddings", fake_request)
    vectors = await EmbeddingCache(tmp_path / "e.json", "m")(["query"] + [f"agent {i}" for i in range(450)])
    assert len(vectors) == 451
    assert sizes == [201, 200, 50]
