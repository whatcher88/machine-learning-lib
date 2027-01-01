"""A package is saved in the tables the store already has, next to the outputs of runs."""

from hashlib import sha256

import duckdb
import pytest

from machine_learning_lib.results import ResultStore


@pytest.fixture
def store(tmp_path):
    return ResultStore(tmp_path / ".ml/results.duckdb", "example", chunk_size=17)


def keyed(*archives):
    return {sha256(data).hexdigest(): data for data in archives}


def count(store, sql, *values):
    with duckdb.connect(str(store.path), read_only=True) as db:
        return db.execute(sql, list(values)).fetchone()[0]


def test_a_package_is_saved_once_and_read_back(store):
    document = b'{"join":"units"}'
    archives = keyed(b"model one " * 9, b"model two " * 9)
    assert not store.has_package("c")
    assert store.save_package("c", document, archives) == (1, sha256(document).hexdigest(), True)
    assert store.save_package("c", document, archives) == (1, sha256(document).hexdigest(), False)
    assert store.read_package("c") == (1, document, archives)
    assert store.has_package("c")
    assert not store.has_package("d")
    with pytest.raises(KeyError, match="'d'"):
        store.read_package("d")


def test_an_edited_package_adds_a_version_and_keeps_the_old_one(store):
    shared, old, new = b"shared model " * 5, b"old model " * 5, b"new model " * 5
    store.save_package("c", b'{"v":1}', keyed(shared, old))
    assert store.save_package("c", b'{"v":2}', keyed(shared, new))[:1] == (2,)
    assert store.read_package("c") == (2, b'{"v":2}', keyed(shared, new))
    kept = "SELECT count(*) FROM artifacts WHERE starts_with(run_id, 'package/c/1')"
    assert count(store, kept) == 3
    # Going back to the first content is a new version too, so the newest is always the last saved.
    assert store.save_package("c", b'{"v":1}', keyed(shared, old))[:1] == (3,)
    assert store.read_package("c")[0] == 3


def test_packages_with_one_name_inside_another_stay_apart(store):
    store.save_package("c", b"1", keyed(b"a model"))
    store.save_package("c.old", b"2", keyed(b"another model"))
    assert store.read_package("c")[1] == b"1"
    assert store.read_package("c.old")[1] == b"2"


@pytest.mark.parametrize("package_first", [True, False])
def test_the_same_archive_is_stored_once_in_either_order(
    store, example_request, example_result, sample_archive, package_first
):
    digest = sha256(sample_archive).hexdigest()

    def package():
        store.save_package("c", b"{}", {digest: sample_archive})

    def run():
        store.persist("train-1", example_request, example_result, archive=sample_archive)

    first, second = (package, run) if package_first else (run, package)
    first()
    assert store.is_trusted(digest) is not package_first
    second()
    assert store.is_trusted(digest)
    assert store.read_package("c")[2] == {digest: sample_archive}
    assert store.trusted_digest("train-1") == digest
    chunks = "SELECT count(*) FROM artifact_chunks WHERE sha256 = ? AND chunk_no = 0"
    assert count(store, chunks, digest) == 1


def test_an_older_library_finds_the_bytes_that_a_package_stored(store, sample_archive):
    """Before packages, the store looked for stored bytes only in rows whose key is model."""
    digest = sha256(sample_archive).hexdigest()
    store.save_package("c", b"{}", {digest: sample_archive})
    older_lookup = "SELECT count(*) FROM artifacts WHERE sha256 = ? AND output_key = 'model'"
    assert count(store, older_lookup, digest) == 1
    assert not store.is_trusted(digest)


def test_a_package_does_not_change_the_version_of_the_store(store):
    store.save_package("c", b"{}", keyed(b"a model"))
    assert count(store, "SELECT version FROM store_info") == 3
    tables = "SELECT count(*) FROM information_schema.tables WHERE table_name ILIKE '%package%'"
    assert count(store, tables) == 0


def test_the_bytes_of_a_package_are_checked_when_read(store):
    document = b'{"join":"units"}'
    store.save_package("c", document, keyed(b"a model " * 9))
    with duckdb.connect(str(store.path)) as db:
        db.execute(
            "UPDATE artifact_chunks SET payload = 'changed'::BLOB WHERE sha256 = ? AND chunk_no = 0",
            [sha256(document).hexdigest()],
        )
    with pytest.raises(ValueError, match="Corrupt"):
        store.read_package("c")


def test_an_archive_must_have_the_fingerprint_it_is_saved_under(store):
    with pytest.raises(ValueError, match="fingerprint"):
        store.save_package("c", b"{}", {"0" * 64: b"a model"})
    assert not store.has_package("c")
