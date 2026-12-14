from square_assembly.scripts.stg_upper_bound_data import nested_subset


def test_nested_subset_grows_by_prefix():
    names = [f"demo_{i}" for i in range(56)]
    a, b = nested_subset(names, 10), nested_subset(names, 30)
    assert len(a) == 10 and len(b) == 30 and b[:10] == a and len(set(b)) == 30
