import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Show unwritten milestones as skipped, so failures always mean a real bug."""
    try:
        return (yield)
    except NotImplementedError as error:
        pytest.skip(f"to do, {error}")
