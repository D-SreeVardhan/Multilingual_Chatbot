from pathlib import Path


def test_configs_exist() -> None:
    required = [
        "configs/asr.yaml",
        "configs/langid.yaml",
        "configs/mt.yaml",
        "configs/qa.yaml",
        "configs/tts.yaml",
        "configs/pipeline.yaml",
    ]
    for item in required:
        assert Path(item).exists(), f"Missing config: {item}"

