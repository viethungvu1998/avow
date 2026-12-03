from avow.bind import RuleParser, canon, checked_parse, compile_stages, equivalent, graph_check, zero_read_verdict
from avow.model import Interval, Verdict

ORDER = ("selection", "scale", "index", "threshold")
Q = {"selection": "S2_SR", "scale": 40, "index": "NBR", "threshold": 0.27}


def test_graph_check_accepts_only_the_same_program():
    g = compile_stages(Q, ORDER)
    assert graph_check(dict(Q), g, ORDER)
    assert not graph_check({**Q, "scale": 10}, g, ORDER)
    assert not graph_check({"selection": "S2_SR"}, g, ORDER)


def test_checked_parse_with_rule_parser():
    code = "\n".join(f"{k} = {v!r}".replace("'", '"') for k, v in Q.items())
    parse, rounds = checked_parse(RuleParser(), code, compile_stages(Q, ORDER), ORDER)
    assert parse == Q and rounds == 1


def test_checked_parse_gives_up_after_wrong_proposals():
    class Wrong:
        def propose(self, code, feedback):
            return {**Q, "threshold": 0.3}

    parse, rounds = checked_parse(Wrong(), "", compile_stages(Q, ORDER), ORDER, max_rounds=2)
    assert parse is None and rounds == 2


def test_canon_applies_fixed_rules():
    assert canon(Q, {"scale": 10})["scale"] == 10


def test_exact_rewrites():
    p = {**Q, "scale": 10}
    assert not equivalent(Q, p, {})
    assert equivalent(Q, p, {"scale": lambda a, b: True})


def test_zero_read_verdict():
    a = Interval(90.0, 110.0)
    assert zero_read_verdict(100.0, a) == Verdict.CERTIFIED
    assert zero_read_verdict(120.0, a) == Verdict.REFUTED
    assert zero_read_verdict(109.5, a, margin=0.01) == Verdict.UNKNOWN
