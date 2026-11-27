"""Request non-blocking cancellation of queued PDF jobs after the test suite."""

def pytest_sessionfinish(session, exitstatus):
    try:
        from app import main
        main._EXTRACTION_POOL.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
