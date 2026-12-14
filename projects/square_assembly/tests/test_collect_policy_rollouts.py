from square_assembly.scripts.collect_policy_rollouts import summarize


def test_summarize_counts_hacky_as_failure():
    s = summarize([{"env_success": True, "hacky": False}, {"env_success": True, "hacky": True},
                   {"env_success": False, "hacky": False}])
    assert (s["n"], s["handle_success"], s["env_success"], s["hacky"]) == (3, 1, 2, 1)
    assert s["rate"] == 1 / 3 and 0 < s["ci95"][0] < s["rate"] < s["ci95"][1] < 1
