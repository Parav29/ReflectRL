from eval.stats import bootstrap_ci, mcnemar, paired_bootstrap_ci


def test_bootstrap_brackets_the_mean_and_narrows_with_n():
    m, lo, hi = bootstrap_ci([0, 1] * 20)
    assert lo < m == 0.5 < hi
    _, lo2, hi2 = bootstrap_ci([0, 1] * 200)
    assert hi2 - lo2 < hi - lo


def test_paired_difference():
    m, lo, hi = paired_bootstrap_ci([0] * 30, [1] * 30)
    assert m == lo == hi == 1


def test_mcnemar():
    assert mcnemar([True] * 10, [True] * 10)["p_value"] == 1.0
    r = mcnemar([False] * 12, [True] * 12)  # 12 discordant, all one way: p = 2 / 2^12
    assert r["only_b"] == 12 and abs(r["p_value"] - 2 / 4096) < 1e-12
    assert mcnemar([True, False], [False, True])["p_value"] == 1.0


def test_noise_measure_resumes(tmp_path, monkeypatch):
    import eval.noise as noise

    calls = []
    monkeypatch.setattr(noise, "OUT", tmp_path)
    monkeypatch.setattr(noise, "score", lambda probs, cache: calls.append(cache) or (0.5 if cache.endswith("_a") else 0.75))
    train = [{"id": i} for i in range(50)]
    s = noise.measure(train, n=2, sizes=(4, 8))
    assert s["random4"] == {"n": 2, "std_reward_unchanged": 0.0, "mean": 0.25} and set(s) == {"random4", "random8", "fixed"}
    first = len(calls)
    noise.measure(train, n=2, sizes=(4, 8))
    assert len(calls) == first  # everything came from the log
