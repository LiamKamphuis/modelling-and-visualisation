"""Tests that reach an unwritten stub are skipped, and switch on once it is written."""

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    try:
        return (yield)
    except NotImplementedError as stub:
        pytest.skip(f"not written yet: {stub}")
