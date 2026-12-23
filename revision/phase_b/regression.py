"""The runner with legacy settings must reproduce the published numbers (Phase A)."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runner as R  # noqa: E402

EXPECT = {
    ("B1", "clear"): dict(RMSE_base=628.44, RMSE_shaded=312.77, MAE_base=476.48, MAE_shaded=195.31,
                          MBE_base=466.87, MBE_shaded=96.12, R2_base=0.432, R2_shaded=0.859,
                          E_real=134.05, E_base=201.56, E_shaded=146.56),
    ("B2", "clear"): dict(RMSE_base=689.44, RMSE_shaded=297.70, MAE_base=518.19, MAE_shaded=218.18,
                          MBE_base=499.71, MBE_shaded=27.34, R2_base=0.431, R2_shaded=0.891,
                          E_real=149.39, E_base=224.20, E_shaded=153.75),
    ("B1", "full"): dict(RMSE_base=548.86, RMSE_shaded=416.72, MAE_base=362.78, MAE_shaded=247.20,
                         MBE_base=202.18, MBE_shaded=-48.58, R2_base=0.413, R2_shaded=0.661,
                         Eerr_base=28.73, Eerr_shaded=-6.72),
    # corrected N+S run from Phase A (station loader, as in the notebook)
    ("B2", "full"): dict(RMSE_base=635.05, RMSE_shaded=449.86, MAE_base=412.09, MAE_shaded=270.12,
                         MBE_base=259.67, MBE_shaded=-32.08, R2_base=0.298, R2_shaded=0.648,
                         Eerr_base=34.50, Eerr_shaded=-4.00),
}


def main():
    sams = R.stored_sams()
    legacy = R.EvalConfig(sdiff_fix=False, convention="legacy")
    res = R.evaluate(sams, legacy, periods=("clear",))
    res.update({k: v for k, v in R.evaluate(sams, legacy, periods=("full",), banks=("B1",)).items()})
    res.update(R.evaluate(sams, R.EvalConfig(sdiff_fix=False, convention="legacy", loader="station_build"),
                          periods=("full",), banks=("B2",)))
    report, ok = {}, True
    for key, exp in EXPECT.items():
        got = res[key]["headline"]
        rows = {}
        for m, v in exp.items():
            tol = max(0.01, abs(v) * 0.001)
            good = abs(got[m] - v) <= tol
            ok &= good
            rows[m] = (v, round(got[m], 3), "ok" if good else "MISMATCH")
        report[f"{key[0]}_{key[1]}"] = rows
    print(json.dumps(report, indent=1))
    print("REGRESSION", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
