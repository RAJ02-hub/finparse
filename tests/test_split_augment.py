import random

from PIL import Image

from data.augment import _rng, degrade
from data.split import assign_companies


def test_split_is_company_level_stratified_and_deterministic():
    groups = {f"c{i}": ("tech" if i < 60 else "energy") for i in range(100)}
    a = assign_companies(groups, frac_val=0.06, frac_test=0.19, seed=0)
    assert a == assign_companies(groups, 0.06, 0.19, seed=0)
    counts = {s: sum(v == s for v in a.values()) for s in ("train", "val", "test")}
    assert counts == {"train": 75, "val": 6, "test": 19}
    tech_test = sum(1 for c, s in a.items() if s == "test" and groups[c] == "tech")
    assert 10 <= tech_test <= 12                       # ~19% of 60
    assert a != assign_companies(groups, 0.06, 0.19, seed=1)


def test_degrade_is_deterministic_and_keeps_size_close():
    im = Image.new("RGB", (1280, 300), "white")
    a = degrade(im, _rng("t1", 0))
    b = degrade(im, _rng("t1", 0))
    assert list(a.getdata())[:500] == list(b.getdata())[:500]
    assert abs(a.width - 1280) < 120 and abs(a.height - 300) < 120
