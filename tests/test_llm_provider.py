import unittest
from unittest.mock import patch

import agent_friday


class BuildLlmTest(unittest.TestCase):
    def test_builds_atlascloud_with_openai_compatible_settings(self):
        with (
            patch.object(agent_friday, "LLM_PROVIDER", "atlascloud"),
            patch.object(agent_friday, "ATLASCLOUD_LLM_MODEL", "test/model"),
            patch.object(agent_friday, "ATLASCLOUD_BASE_URL", "https://example.com/v1"),
            patch.dict("os.environ", {"ATLASCLOUD_API_KEY": "test-key"}),
            patch.object(agent_friday.lk_openai, "LLM") as llm,
        ):
            agent_friday._build_llm()

        llm.assert_called_once_with(
            model="test/model",
            api_key="test-key",
            base_url="https://example.com/v1",
        )

    def test_openai_provider_keeps_its_existing_configuration(self):
        with (
            patch.object(agent_friday, "LLM_PROVIDER", "openai"),
            patch.object(agent_friday, "OPENAI_LLM_MODEL", "gpt-test"),
            patch.object(agent_friday.lk_openai, "LLM") as llm,
        ):
            agent_friday._build_llm()

        llm.assert_called_once_with(model="gpt-test")


if __name__ == "__main__":
    unittest.main()
