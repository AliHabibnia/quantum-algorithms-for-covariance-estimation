"""No historical ZIPs needed. Test mechanics and archived baseline contrasts."""
import hashlib
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
import replay as r


def checks(root):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"small.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("tiny.csv", "Test release\nValue-weighted returns\n,A,B\n"
                             "19990101,0,1\n19990104,2,3\n\n20000101,4,5\n")
        item = dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    release_header="Test release", dates_in_period=2, series=2)
        dates, data, columns = r.family(path.parent, item)
        np.testing.assert_array_equal(dates, [19990101, 19990104])
        np.testing.assert_array_equal(data, [[0, 1], [2, 3]])
        assert columns == ["small:A", "small:B"]
        item["sha256"] = "0"*64
        try:
            r.family(path.parent, item)
        except ValueError as error:
            assert "Vintage mismatch" in str(error)
        else:
            raise AssertionError("Incorrect ZIP accepted")
    # Equicorrelation matrix with one negative eigenvalue. Symmetry reduces
    # the nearest-matrix problem to clipping its single off-diagonal parameter.
    a = np.full((4, 4), -0.7)
    np.fill_diagonal(a, 1.)
    c, _ = r.nearest(a, .1)
    np.testing.assert_allclose(c, 1.3*np.eye(4)-.3, atol=1e-9, rtol=0)
    w, _ = r.allocation(np.diag([1., 2., 3.]))
    np.testing.assert_allclose(w, np.array([36., 9., 4.])/49)
    rng = np.random.default_rng(57)
    x = rng.normal(size=(252, 7)) @ rng.normal(size=(7, 40)) + rng.normal(size=(252, 40))
    diagnostics, _ = r.window(x, "diagnostics")
    rows, weights = r.window(x, "grid")
    assert len(rows) == 90 and len(weights) == 93
    assert len(diagnostics) == 50 and all(rows[m] == d for m, d in diagnostics.items())
    assert any(row.get("independent_iterations", 0) for row in rows.values())
    reference, w = r.window(x, "reference")
    assert len(reference) == 51 and len(w) == 6
    previous = {}
    returns = rng.normal(size=(10, 40))*0.01
    daily, _ = r.simulate(w, returns, previous)
    np.testing.assert_allclose(daily["equal"][0], returns[0].mean())
    np.testing.assert_allclose(np.prod(1+daily["equal"]), np.prod(1+returns, axis=0).mean())
    _, second = r.simulate(w, returns, previous)
    assert 0 < second["equal"]["turnover"] < 1
    print("Passed synthetic ZIP, hash, threshold, repair, weight and drift checks.")
    for panel in r.PANELS:
        daily = r.read_csv(root/f"scripts/figures/data/{panel}_daily_strategy_returns.csv")
        months = np.array([int(day["block"]) for day in daily])
        paths = {key: np.array([float(day[key]) for day in daily])
                 for key in ("linear", "diagonal", "sample", "poet_repaired")}
        paths[r.BLEND] = paths.pop("poet_repaired")
        intervals = [row for row in r.read_csv(root/"empirical/paired_intervals.csv")
                     if row["panel"] == panel]
        checks = r.paired(paths, months, intervals)
        assert len(checks) == 6
        for row, result in checks:
            for k in result:
                np.testing.assert_allclose(float(row[k]), result[k], rtol=0., atol=1e-10)
        print(f"{panel}: matched six archived blend contrasts using supplied paths.")


if __name__ == "__main__":
    checks(r.ROOT)
