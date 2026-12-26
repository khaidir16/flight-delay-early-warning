"""Rebuild the frozen retrospective experiment without fitting a model."""

import prepare
import features
import validate_features
import preprocessing_report

if __name__ == "__main__":
    (prepare.WORK / "verified.sha256").unlink(missing_ok=True)
    prepare.run()
    features.run()
    validate_features.run()
    preprocessing_report.main()
