"""ais_datasource_resolve：最长前缀匹配 dsid。"""
import pytest

from app.services.dataset.ais_datasource_resolve import (
    path_under_data_access_prefix,
    select_dsid_by_longest_prefix,
)


def test_path_under_data_access_prefix():
    assert path_under_data_access_prefix(
        "hdfs://R2/projects/llm_algo/hdfs/dev/foo/bar",
        "hdfs://R2/projects/llm_algo/hdfs/dev/foo/",
    )
    assert path_under_data_access_prefix("hdfs://x/y", "hdfs://x/y")
    assert not path_under_data_access_prefix("hdfs://x/ya", "hdfs://x/y")
    assert not path_under_data_access_prefix("hdfs://x", "")


def test_select_dsid_longest_prefix_wins():
    entries = [
        {"path": "s3://datasets/", "dsid": 2937},
        {"path": "s3://datasets/hf/", "dsid": 9999},
    ]
    dsid = select_dsid_by_longest_prefix("s3://datasets/hf/my/repo", entries)
    assert dsid == 9999


def test_select_dsid_equal_path():
    entries = [{"path": "hdfs://R2/a/", "dsid": 100}]
    assert select_dsid_by_longest_prefix("hdfs://R2/a", entries) == 100


def test_select_dsid_no_match():
    with pytest.raises(ValueError, match="无法在 AIS 数据源列表"):
        select_dsid_by_longest_prefix("hdfs://unknown/path", [{"path": "s3://x/", "dsid": 1}])


def test_select_dsid_skips_invalid_rows():
    entries = [
        {"path": "", "dsid": 1},
        {"path": "s3://ok/", "dsid": 42},
        "not-a-dict",
    ]
    assert select_dsid_by_longest_prefix("s3://ok/sub", entries) == 42
