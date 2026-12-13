from finparse.format import SCALE_TO_WORD, USER_PROMPT, parse_output, render_target


def test_render_target_matches_contract_2(sample_record):
    lines = render_target(sample_record).splitlines()
    assert lines[0] == "UNITS: millions"
    assert lines[1].startswith("| Line item | 2025 | 2024 | 2023 |")
    assert "| Other income/(expense), net | -321 | 269 | -565 |" in lines


def test_render_target_round_trips_through_parser(sample_record):
    p = parse_output(render_target(sample_record))
    assert p.scale == 6 and p.years == [2025, 2024, 2023]
    assert len(p.cells) == len(sample_record["facts"])
    assert {c.row for c in p.cells} == {f["row"] for f in sample_record["facts"]}


def test_fixture_output_equals_gold_target(sample_record, sample_output):
    assert sample_output.strip() == render_target(sample_record).strip()


def test_missing_units_line_is_reported_not_crashed():
    p = parse_output("| Line item | 2025 |\n| Revenue | 10 |")
    assert p.scale is None and len(p.cells) == 1


def test_empty_and_garbage_outputs_parse_to_nothing():
    for text in ("", "I cannot read this image.", "UNITS: millions"):
        assert parse_output(text).cells == []


def test_prompt_names_every_scale_word():
    for word in SCALE_TO_WORD.values():
        assert word in USER_PROMPT
