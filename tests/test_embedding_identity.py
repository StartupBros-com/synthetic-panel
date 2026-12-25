"""Cache keys and fingerprints must keep the same bytes, or saved caches go stale."""

import hashlib

import pytest

from synthetic_panel import config, embeddings


@pytest.mark.parametrize(
    "raw_provider,raw_model,provider,model",
    [
        (None, None, "local", "all-MiniLM-L6-v2"),
        ("GeMiNi", None, "gemini", "gemini-embedding-001"),
        ("OPENAI", None, "openai", "provider-default"),
        ("Other", None, "other", "all-MiniLM-L6-v2"),
        ("gemini", " custom:Model ", "gemini", " custom:Model "),
        ("openai", "", "openai", ""),
    ],
)
def test_cache_and_fingerprint_keep_exact_identity(
    monkeypatch, raw_provider, raw_model, provider, model
):
    for name, value in [
        ("SSR_EMBEDDING_PROVIDER", raw_provider),
        ("SSR_EMBEDDING_MODEL", raw_model),
    ]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    text = "synthetic reaction é"
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    assert embeddings._get_cache_key(text) == f"{provider}:{model}:{digest}"
    result = config.get_config_fingerprint()
    assert result["embedding"] == {"provider": provider, "model": model}
    assert f":{provider}:{model}:T" in result["fingerprint"]
