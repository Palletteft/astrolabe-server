"""coerce_feature_definition / coerce_features_map：嵌套与扁平 features 兼容。"""

from app.schemas.dataset_portal import (
    coerce_feature_definition,
    coerce_features_map,
)


def test_coerce_flat_value():
    f = coerce_feature_definition({"_type": "Value", "dtype": "string"})
    assert f.feature_type == "Value"
    assert f.dtype == "string"
    assert f.fields is None


def test_coerce_implicit_struct_like_manifest_splits():
    raw = {
        "test": {"_type": "Value", "dtype": "int64"},
        "train": {"_type": "Value", "dtype": "int64"},
    }
    f = coerce_feature_definition(raw)
    assert f.feature_type == "Struct"
    assert f.fields is not None
    assert set(f.fields.keys()) == {"test", "train"}
    assert f.fields["test"].feature_type == "Value"
    assert f.fields["test"].dtype == "int64"


def test_coerce_features_map_nested_top_level():
    features = {
        "splits": {
            "test": {"_type": "Value", "dtype": "int64"},
            "train": {"_type": "Value", "dtype": "int64"},
        },
        "raw_data": {"_type": "Value", "dtype": "string"},
    }
    m = coerce_features_map(features)
    assert m["raw_data"].feature_type == "Value"
    assert m["splits"].feature_type == "Struct"
    assert m["splits"].fields["test"].dtype == "int64"


def test_coerce_explicit_struct_with_fields_key():
    raw = {
        "_type": "Struct",
        "fields": {"a": {"_type": "Value", "dtype": "bool"}},
    }
    f = coerce_feature_definition(raw)
    assert f.feature_type == "Struct"
    assert f.fields["a"].dtype == "bool"


def test_coerce_hf_list_keeps_nested_extra():
    raw = {"_type": "List", "feature": {"_type": "Value", "dtype": "float64"}}
    f = coerce_feature_definition(raw)
    assert f.feature_type == "List"
    extra = getattr(f, "__pydantic_extra__", None) or {}
    assert "feature" in extra
    inner = extra["feature"]
    assert isinstance(inner, dict)
    assert inner["_type"] == "Value"


def test_coerce_features_map_non_dict_returns_empty():
    assert coerce_features_map(None) == {}
    assert coerce_features_map("x") == {}


def test_dataset_rows_data_roundtrip_dict():
    """DatasetRowsResponse 可序列化嵌套 features。"""
    from app.schemas.dataset_portal import DatasetRowsData

    m = coerce_features_map(
        {
            "splits": {
                "t": {"_type": "Value", "dtype": "int64"},
            },
        }
    )
    row = DatasetRowsData(
        config="c",
        split="s",
        offset=0,
        limit=10,
        total_rows=1,
        features=m,
        rows=[{"splits": {"t": 1}}],
    )
    dumped = row.model_dump(by_alias=True)
    assert dumped["features"]["splits"]["_type"] == "Struct"
    assert dumped["features"]["splits"]["fields"]["t"]["_type"] == "Value"
