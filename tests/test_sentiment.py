from quant_factor_engine.sentiment import LexiconSentimentScorer


def test_positive_and_negative_headlines():
    scorer = LexiconSentimentScorer()
    pos = scorer.score_headline("NVDA beats quarterly earnings estimates as demand surges")
    neg = scorer.score_headline("AMD misses revenue consensus amid supply bottleneck")

    assert pos.score > 0.5
    assert pos.event_type == "earnings"
    assert neg.score < -0.5
    assert neg.event_type == "earnings"


def test_negation_window_flips_polarity():
    scorer = LexiconSentimentScorer()
    plain = scorer.score_headline("MSFT beats consensus estimates")
    negated = scorer.score_headline("MSFT did not beat consensus estimates")

    assert plain.score > 0
    assert negated.score < 0


def test_regulatory_event_tag():
    scorer = LexiconSentimentScorer()
    res = scorer.score_headline("META faces regulatory probe and cuts margin guidance")
    assert res.event_type in {"regulatory", "earnings", "guidance"}
    assert res.score < 0
