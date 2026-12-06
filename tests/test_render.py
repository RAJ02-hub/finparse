import io

from PIL import Image

from data.render import labels_match, trim_and_resize


def test_labels_match():
    rec = {"facts": [{"row": "Net sales"}, {"row": "Cost of  sales"}, {"row": "Net income"}]}
    assert labels_match(rec, "Net sales 100\nCost of sales 50\nNet income 10")
    assert not labels_match(rec, "Total assets 100\nNet sales 5")


def test_trim_and_resize_crops_margins_and_caps_long_side():
    im = Image.new("RGB", (3000, 1000), "white")
    im.paste(Image.new("RGB", (2000, 400), "black"), (500, 300))
    buf = io.BytesIO(); im.save(buf, format="PNG")
    out = trim_and_resize(buf.getvalue(), max_side=1280, pad=0)
    assert max(out.size) == 1280
    assert abs(out.width / out.height - 2000 / 400) < 0.05
