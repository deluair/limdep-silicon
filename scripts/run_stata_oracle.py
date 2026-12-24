"""Run live StataNow SE on mm4 to generate exact 17-digit FP64 oracle for Mroz (1987).

Executes:
  1. Logit MLE (`logit`) + AME (`margins, dydx(*)`)
  2. Probit MLE (`probit`) + AME (`margins, dydx(*)`)
  3. Left-censored Tobit MLE at 0 (`tobit ..., ll(0)`) + unconditional AME (`margins, dydx(*) predict(ystar(0,.))`)
  4. Heckman 2-Step (`heckman ..., twostep`) with exact Heckman-Greene asymptotic SEs
  5. Heckman Full MLE (`heckman ...`) in unconstrained (beta, gamma, athrho, lnsigma)

Writes `data/stata_oracle.json` and cleans up temporary files on `mm4`.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "mroz.csv"
ORACLE_PATH = ROOT / "data" / "stata_oracle.json"

DO_SCRIPT = r"""
clear all
set more off
set type double
import delimited "/tmp/limdep_mroz.csv", varnames(1) clear

file open fh using "/tmp/limdep_stata_out.txt", write replace
file write fh "STATA_VERSION " (c(stata_version)) _n

* Helper program to dump matrix in 17-digit precision
capture program drop dump_est
program define dump_est
    args fh name
    matrix b = e(b)
    matrix V = e(V)
    local k = colsof(b)
    local names : colfullnames b
    file write `fh' "MODEL `name'" _n
    capture local ll = e(ll)
    if _rc == 0 & "`ll'" != "" {
        file write `fh' "LL " %24.17g (`ll') _n
    }
    file write `fh' "N " (e(N)) _n
    file write `fh' "K " (`k') _n
    forvalues i = 1/`k' {
        local nm : word `i' of `names'
        local bi = b[1, `i']
        local sei = sqrt(V[`i', `i'])
        file write `fh' "COEF " "`nm'" " " %24.17g (`bi') " " %24.17g (`sei') _n
    }
end

capture program drop dump_margins
program define dump_margins
    args fh name
    matrix mb = r(b)
    matrix mV = r(V)
    local k = colsof(mb)
    local names : colfullnames mb
    file write `fh' "AME `name'" _n
    forvalues i = 1/`k' {
        local nm : word `i' of `names'
        local bi = mb[1, `i']
        local sei = sqrt(mV[`i', `i'])
        file write `fh' "DYDX " "`nm'" " " %24.17g (`bi') " " %24.17g (`sei') _n
    }
end

* 1. Logit MLE
logit inlf nwifeinc educ exper expersq age kidslt6 kidsge6, nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-14)
dump_est fh logit
margins, dydx(nwifeinc educ exper expersq age kidslt6 kidsge6)
dump_margins fh logit

* 2. Probit MLE
probit inlf nwifeinc educ exper expersq age kidslt6 kidsge6, nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-14)
dump_est fh probit
margins, dydx(nwifeinc educ exper expersq age kidslt6 kidsge6)
dump_margins fh probit

* 3. Left-censored Tobit MLE at hours=0
tobit hours nwifeinc educ exper expersq age kidslt6 kidsge6, ll(0) nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-14)
dump_est fh tobit
margins, dydx(nwifeinc educ exper expersq age kidslt6 kidsge6) predict(ystar(0,.))
dump_margins fh tobit

* 4. Heckman 2-Step (Heckman 1979 / Greene 1981)
heckman lwage educ exper expersq, select(inlf = educ exper expersq nwifeinc age kidslt6 kidsge6) twostep
dump_est fh heckman_2step
file write fh "EXTRA heckman_2step rho " %24.17g (e(rho)) _n
file write fh "EXTRA heckman_2step sigma " %24.17g (e(sigma)) _n
file write fh "EXTRA heckman_2step lambda " %24.17g (e(lambda)) _n

* 5. Heckman Full MLE
heckman lwage educ exper expersq, select(inlf = educ exper expersq nwifeinc age kidslt6 kidsge6) nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-14)
dump_est fh heckman_mle
file write fh "EXTRA heckman_mle rho " %24.17g (e(rho)) _n
file write fh "EXTRA heckman_mle sigma " %24.17g (e(sigma)) _n
file write fh "EXTRA heckman_mle lambda " %24.17g (e(lambda)) _n

file close fh
exit, clear
"""


def parse_output(text: str) -> dict:
    result: dict = {"stata_version": None, "models": {}, "ames": {}}
    cur_model: str | None = None
    cur_ame: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "STATA_VERSION":
            result["stata_version"] = parts[1]
        elif tag == "MODEL":
            cur_model = parts[1]
            cur_ame = None
            result["models"][cur_model] = {"ll": None, "n": None, "k": None, "coefs": {}, "ses": {}, "extra": {}}
        elif tag == "LL" and cur_model:
            result["models"][cur_model]["ll"] = None if parts[1] == "." else float(parts[1])
        elif tag == "N" and cur_model:
            result["models"][cur_model]["n"] = int(float(parts[1]))
        elif tag == "K" and cur_model:
            result["models"][cur_model]["k"] = int(float(parts[1]))
        elif tag == "COEF" and cur_model:
            name = parts[1]
            result["models"][cur_model]["coefs"][name] = float(parts[2])
            result["models"][cur_model]["ses"][name] = float(parts[3])
        elif tag == "AME":
            cur_ame = parts[1]
            result["ames"][cur_ame] = {"dydx": {}, "se": {}}
        elif tag == "DYDX" and cur_ame:
            name = parts[1]
            result["ames"][cur_ame]["dydx"][name] = float(parts[2])
            result["ames"][cur_ame]["se"][name] = float(parts[3])
        elif tag == "EXTRA":
            mname, kname, val = parts[1], parts[2], float(parts[3])
            result["models"][mname]["extra"][kname] = val
    return result


def main() -> None:
    try:
        subprocess.run(["scp", "-q", str(CSV_PATH), "mm4:/tmp/limdep_mroz.csv"], check=True)
        subprocess.run(
            ["ssh", "mm4", "cat > /tmp/limdep_oracle.do"],
            input=DO_SCRIPT,
            text=True,
            check=True,
        )
        subprocess.run(
            [
                "ssh",
                "mm4",
                "cd /tmp && /Applications/StataNow/StataSE.app/Contents/MacOS/stata-se -b -q do /tmp/limdep_oracle.do",
            ],
            check=True,
        )
        out = subprocess.check_output(["ssh", "mm4", "cat /tmp/limdep_stata_out.txt"], text=True)
    finally:
        subprocess.run(
            ["ssh", "mm4", "rm -f /tmp/limdep_mroz.csv /tmp/limdep_oracle.do /tmp/limdep_oracle.log /tmp/limdep_stata_out.txt"],
            check=False,
        )

    parsed = parse_output(out)
    ORACLE_PATH.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    print(f"Saved StataNow {parsed['stata_version']} oracle to {ORACLE_PATH}")
    for m, d in parsed["models"].items():
        print(f"  {m}: N={d['n']}, K={d['k']}, LL={d['ll']}")
        if d["extra"]:
            print(f"    extra={d['extra']}")


if __name__ == "__main__":
    main()
