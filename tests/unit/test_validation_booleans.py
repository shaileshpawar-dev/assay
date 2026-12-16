"""Boolean columns through validation and dataset profiling."""

from __future__ import annotations


def test_validation_summarises_a_boolean_column():
    """A true/false target (NASA defect datasets) crashed the summary."""
    import pandas as pd

    from assay.data.validation import validate_dataframe

    frame = pd.DataFrame(
        {"loc": list(range(600)), "defects": [i % 7 == 0 for i in range(600)]}
    )
    report = validate_dataframe(frame)
    assert report.summary["columns"]["defects"]["n_unique"] == 2
    assert "mean" not in report.summary["columns"]["defects"]


def test_a_boolean_target_validates_through_its_recorded_labels():
    """Labels are recorded as 'false'/'true'; validation read 'False'/'True'
    and so found no positive class at all."""
    import pandas as pd

    from assay.data.contract import contract_for_target
    from assay.data.validation import validate_dataframe

    frame = pd.DataFrame(
        {"loc": [float(i) for i in range(600)], "defects": [i % 7 == 0 for i in range(600)]}
    )
    settings = contract_for_target(frame, "defects", None)
    report = validate_dataframe(frame, settings=settings)
    failed = [r.message for r in report.results if not r.success and r.blocking]
    assert not failed, failed
