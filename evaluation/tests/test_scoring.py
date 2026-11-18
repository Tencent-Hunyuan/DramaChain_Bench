import pytest

from dramachain import scoring
from dramachain.contract import DimResult, Sample, to_jsonable
from dramachain.schema import select_active_dims

SAMPLE = Sample(prompt_id="s", stage="video", paradigm="fflf2v", shot_scope="single",
                meta_info={"has_dialogue": False})
DIMS = {d["k"]: d for d in select_active_dims(SAMPLE)}


@pytest.fixture(autouse=True)
def _plain_mean(monkeypatch):
    monkeypatch.setattr(scoring, "_AGG_LAMBDA", 0.0)


def _verdict(scores):
    pairs = [(DIMS[k], DimResult(k=k, name=DIMS[k]["name"], axis=DIMS[k]["axis"], tier=DIMS[k]["tier"], score=v))
             for k, v in scores.items()]
    return scoring.parse_verdict(SAMPLE, pairs, [])


# 对抗校验按 round() 后的档位判定：一致性 round(V-C1) == 5 且人景融合度 round(V-C5) <= 2 才触发。
# Python 的 round 是四舍六入五成双：round(4.5) == 4，round(2.5) == 2。
@pytest.mark.parametrize("cons,var,flagged", [
    (4.6, 1.8, True),     # round → 5 / 2
    (4.5, 1.8, False),    # round(4.5) == 4
    (4.6, 2.5, True),     # round(2.5) == 2
    (4.6, 2.6, False),    # round(2.6) == 3
    (5, 2, True),         # 整数分行为不变
    (5, 3, False),
])
def test_adversarial_rule_uses_rounded_band(cons, var, flagged):
    v = _verdict({"V-C1": cons, "V-C5": var})
    assert v.overall["adversarial_flags"] == (["V-C1"] if flagged else [])
    assert v.dims["V-C"]["L2"]["V-C1"]["score"] == (max(3, cons - 2) if flagged else cons)


# 门控按 round() 后的档位判定：round(V-A1) < 3 才把 V-A 的 L1 压到 GATE_FAIL_CAP；
# parse_verdict 与 reaggregate_verdict 同口径。
@pytest.mark.parametrize("gate,capped", [
    (2.6, False),   # round(2.6) == 3，不压
    (2.5, True),    # round(2.5) == 2，压
    (2.4, True),    # round(2.4) == 2，压
    (2, True),      # 整数分行为不变
    (3, False),
])
def test_gate_rule_uses_rounded_band(gate, capped):
    expected = scoring.GATE_FAIL_CAP if capped else round((gate + 5) / 2)
    v = _verdict({"V-A1": gate, "V-A2": 5})
    assert v.dims["V-A"]["L1_score"] == expected
    stored = to_jsonable(v)
    stored["dims"]["V-A"]["L1_score"] = None
    scoring.reaggregate_verdict(stored, lam=0.0)
    assert stored["dims"]["V-A"]["L1_score"] == expected
