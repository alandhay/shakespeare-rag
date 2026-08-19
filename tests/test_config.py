from __future__ import annotations

import pytest

from scriptrag.config import AWSConfig, Config, get_config


class TestConfig:
    def test_defaults_are_usable_without_any_env(self) -> None:
        config = Config()
        assert config.source.kind == "local"
        assert config.retrieval.rrf_k == 60.0
        assert config.eval.seed == 20240817

    def test_env_overrides_nested_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SCRIPTRAG_CHUNKING__MAX_TOKENS", "1234")
        monkeypatch.setenv("SCRIPTRAG_AWS__REGION", "eu-west-2")
        config = Config()
        assert config.chunking.max_tokens == 1234
        assert config.aws.region == "eu-west-2"

    def test_bedrock_region_falls_back_to_region(self) -> None:
        assert AWSConfig(region="eu-west-2").resolved_bedrock_region == "eu-west-2"
        assert (
            AWSConfig(region="eu-west-2", bedrock_region="us-east-1").resolved_bedrock_region
            == "us-east-1"
        )

    def test_get_config_is_cached(self) -> None:
        assert get_config() is get_config()

    def test_unknown_env_vars_are_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SCRIPTRAG_NOT_A_REAL_SETTING", "x")
        Config()  # must not raise
