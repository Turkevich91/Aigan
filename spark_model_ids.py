"""Stable chat selection keys for the local model server."""

SPARK_MODEL = "spark-qwen"  # Existing saved selections follow the sole available model.
_PREFIX = "spark:"


def spark_model_key(raw_id: str) -> str:
    if (not isinstance(raw_id, str) or not 1 <= len(raw_id) <= 512
            or not raw_id.isprintable() or raw_id.strip() != raw_id):
        raise ValueError("invalid_spark_model_id")
    return _PREFIX + raw_id


def spark_model_id(selection: str) -> str | None:
    if selection == SPARK_MODEL:
        return None
    if isinstance(selection, str) and selection.startswith(_PREFIX):
        raw_id = selection[len(_PREFIX):]
        spark_model_key(raw_id)
        return raw_id
    raise ValueError("invalid_spark_selection")


def is_spark_model(selection: str) -> bool:
    try:
        spark_model_id(selection)
    except ValueError:
        return False
    return True
