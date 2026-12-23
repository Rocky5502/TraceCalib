import pytest

from scripts.reconcile_rq3_v2_candidate_code_census import verify_error
from scripts.reconcile_rq3_v2_collection_failure import assert_collected_target_error


def test_empty_census_rule_differentiates_task_module_from_dependency_failure():
    collection = (
        "collecting ... collected 0 items / 1 error\n"
        "_____ ERROR collecting test_example.py _____\n"
        "ERROR test_example.py\n"
    )
    missing_target = (
        "E   ImportError: cannot import name 'new_module' from 'task_package' (/app/lib/pkg.py)\n"
    )
    kwargs = {"name": "new_module", "package": "task_package", "test_file": "test_example.py"}
    assert_collected_target_error(collection + missing_target, **kwargs)

    dependency_error = "E   ModuleNotFoundError: No module named 'external_dependency'\n"
    with pytest.raises(ValueError, match="only the named target"):
        assert_collected_target_error(collection + dependency_error, **kwargs)
    with pytest.raises(ValueError, match="only the named target"):
        assert_collected_target_error(collection + missing_target + dependency_error, **kwargs)


def test_candidate_syntax_reconciliation_rejects_unexplained_missing_tests():
    raw = (
        "ERROR collecting tests/test_parser.py\n"
        'E     File "/app/lib/parser.py", line 10\n'
        "E       malformed code\n"
        "E          ^\n"
        "E   SyntaxError: invalid syntax\n"
    )
    args = ({"tests/test_parser.py::test_parse"}, "lib/parser.py", {"malformed code"})
    verify_error(raw, *args, "SYNTAX_ERROR")
    with pytest.raises(ValueError, match="required test file"):
        verify_error(raw, args[0] | {"tests/test_extra.py::test_extra"}, *args[1:], "SYNTAX_ERROR")
    with pytest.raises(ValueError, match="added task source"):
        verify_error(raw, *args[:2], {"unrelated change"}, "SYNTAX_ERROR")
    with pytest.raises(ValueError, match="Only the named syntax error"):
        verify_error(raw + "E   ModuleNotFoundError: missing dependency\n", *args, "SYNTAX_ERROR")


def test_circular_reconciliation_requires_the_changed_line_to_import_its_own_module():
    source = "lib/pkg/module/__init__.py"
    raw = (
        "ERROR tests/test_import.py\n"
        f"{source}:1: in <module>\n"
        "    from pkg.module import symbol\n"
        "E   ImportError: cannot import name 'symbol' from partially initialized module "
        "'pkg.module' (circular import)\n"
    )
    required = {"tests/test_import.py::test_import"}
    verify_error(
        raw, required, source, {"from pkg.module import symbol"}, "DIRECT_CIRCULAR_SELF_IMPORT"
    )
    changed = raw.replace("from pkg.module import", "from pkg.dependency import")
    with pytest.raises(ValueError, match="added to its own module"):
        verify_error(
            changed,
            required,
            source,
            {"from pkg.dependency import symbol"},
            "DIRECT_CIRCULAR_SELF_IMPORT",
        )
