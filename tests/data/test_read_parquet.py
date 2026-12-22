"""Read a Parquet folder from disk or S3 without downloading the same object twice."""

import io
from hashlib import md5

import pandas as pd
import pytest

import machine_learning_lib as ml

TABLE = "s3://warehouse/sales"


class ServiceError(Exception):
    """The part of a botocore ClientError that callers read."""

    def __init__(self, status, code):
        super().__init__(code)
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


class FakeS3:
    """One bucket with real ETags, two keys per listing page and a download log."""

    def __init__(self):
        self.objects = {}
        self.downloads = []
        self.before_get = lambda key: None

    def put(self, key, **columns):
        buffer = io.BytesIO()
        pd.DataFrame(columns).to_parquet(buffer, index=False)
        self.objects[key] = buffer.getvalue()

    def _etag(self, key):
        return f'"{md5(self.objects[key]).hexdigest()}"'

    def list_objects_v2(self, *, Bucket, Prefix, ContinuationToken="0"):
        assert Bucket == "warehouse"
        keys = sorted(key for key in self.objects if key.startswith(Prefix))
        start = int(ContinuationToken)
        page = {
            "Contents": [
                {"Key": key, "Size": len(self.objects[key]), "ETag": self._etag(key)}
                for key in keys[start : start + 2]
            ],
            "IsTruncated": start + 2 < len(keys),
        }
        if page["IsTruncated"]:
            page["NextContinuationToken"] = str(start + 2)
        return page

    def get_object(self, *, Bucket, Key, IfMatch):
        assert Bucket == "warehouse"
        self.before_get(Key)
        if Key not in self.objects:
            raise ServiceError(404, "NoSuchKey")
        if self._etag(Key) != IfMatch:
            raise ServiceError(412, "PreconditionFailed")
        self.downloads.append(Key)
        return {"Body": io.BytesIO(self.objects[Key])}


@pytest.fixture
def s3():
    client = FakeS3()
    client.put("sales/month=202511/a.parquet", store=["1"], units=[3])
    client.put("sales/month=202512/b.parquet", store=["2"], units=[5])
    client.put("sales/month=202512/c.parquet", store=["3"], units=[8])
    return client


@pytest.fixture
def read(s3, tmp_path):
    def read(uri=TABLE):
        s3.downloads.clear()
        return ml.read_parquet(uri, client=s3, cache_dir=tmp_path / "cache")

    return read


def test_local_folder_takes_month_from_folder_names(tmp_path):
    for month, units in (("202511", 3), ("202512", 5)):
        folder = tmp_path / f"month={month}"
        folder.mkdir()
        pd.DataFrame({"day": pd.to_datetime(["2025-12-01"]), "units": [units]}).to_parquet(
            folder / "part.parquet", index=False
        )
    rows = ml.read_parquet(tmp_path)
    assert rows[["units", "month"]].values.tolist() == [[3, 202511], [5, 202512]]
    assert rows.day.dt.year.tolist() == [2025, 2025]
    assert ml.read_parquet(str(tmp_path / "month=202512")).month.tolist() == [202512]
    single = ml.read_parquet(tmp_path / "month=202512" / "part.parquet")
    assert single.units.tolist() == [5]


def test_missing_local_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="absent"):
        ml.read_parquet(tmp_path / "absent")


def test_s3_folder_matches_the_same_folder_on_disk(s3, read, tmp_path):
    for key, data in s3.objects.items():
        (tmp_path / key).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / key).write_bytes(data)
    pd.testing.assert_frame_equal(read(), ml.read_parquet(tmp_path / "sales"))


def test_same_objects_are_not_downloaded_twice(s3, read):
    december = read(TABLE + "/month=202512/")
    assert december.units.tolist() == [5, 8]
    assert len(s3.downloads) == 2
    # The full table reuses December. A second full read needs nothing.
    assert read().month.tolist() == [202511, 202512, 202512]
    assert s3.downloads == ["sales/month=202511/a.parquet"]
    assert len(read()) == 3
    assert s3.downloads == []


def test_only_a_changed_object_is_downloaded(s3, read):
    read()
    s3.put("sales/month=202512/b.parquet", store=["2"], units=[6])
    assert read().units.tolist() == [3, 6, 8]
    assert s3.downloads == ["sales/month=202512/b.parquet"]


def test_removed_object_is_not_read(s3, read):
    read()
    del s3.objects["sales/month=202512/b.parquet"]
    assert read().units.tolist() == [3, 8]
    assert s3.downloads == []


def test_damaged_cache_file_is_downloaded_again(s3, read, tmp_path):
    read()
    (damaged,) = (tmp_path / "cache").rglob("month=202511/*/a.parquet")
    damaged.write_bytes(damaged.read_bytes()[:10])
    assert read().units.tolist() == [3, 5, 8]
    assert s3.downloads == ["sales/month=202511/a.parquet"]


@pytest.mark.parametrize("change", ["added", "removed", "replaced"])
def test_table_that_changes_during_the_download_stops(s3, read, change):
    def rewrite(key):
        s3.before_get = lambda key: None
        if change == "added":
            s3.put("sales/month=202512/d.parquet", store=["4"], units=[9])
        elif change == "removed":
            del s3.objects["sales/month=202512/c.parquet"]
        else:
            s3.put("sales/month=202512/c.parquet", store=["3"], units=[9])

    s3.before_get = rewrite
    with pytest.raises(ValueError, match="sales changed while it was being read"):
        read()
    # The table is stable now, so the same command works.
    assert len(read()) == len(s3.objects)


def test_similar_prefix_and_other_files_are_left_out(s3, read):
    s3.put("sales_old/a.parquet", store=["9"], units=[99])
    s3.objects["sales/_SUCCESS"] = b""
    assert read().units.tolist() == [3, 5, 8]
    assert read(TABLE + "/month=202512/b.parquet").units.tolist() == [5]


def test_empty_s3_folder(read):
    with pytest.raises(FileNotFoundError, match="s3://warehouse/absent"):
        read("s3://warehouse/absent")


def test_access_errors_keep_their_own_message(s3, read):
    def deny(key):
        raise ServiceError(403, "AccessDenied")

    s3.before_get = deny
    with pytest.raises(ServiceError, match="AccessDenied"):
        read()


def test_projects_share_the_default_cache(s3, tmp_path, monkeypatch):
    monkeypatch.setenv("ML_CACHE_DIR", str(tmp_path / "shared"))
    ml.read_parquet(TABLE, client=s3)
    assert len(list((tmp_path / "shared").rglob("*.parquet"))) == 3


def test_key_cannot_leave_the_cache(s3, read, tmp_path):
    s3.put("sales/../../../outside.parquet", store=["1"], units=[1])
    with pytest.raises(ValueError, match="outside.parquet"):
        read()
    assert not list(tmp_path.rglob("outside*"))
