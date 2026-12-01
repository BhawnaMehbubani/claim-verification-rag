from src.data.fever import clean_text, clean_title, row_to_passages


def test_clean_text_fixes_fever_artifacts():
    raw = "He was born in Paris -LRB- France -RRB- ."
    assert clean_text(raw) == "He was born in Paris (France)."


def test_clean_title():
    assert clean_title("Jackie_-LRB-2016_film-RRB-") == "Jackie (2016 film)"


def test_row_to_passages_adds_title_and_id():
    ev = [["Jackie_-LRB-2016_film-RRB-", "0", "Jackie is a 2016 film ."]]
    assert row_to_passages(ev) == [
        ("Jackie_-LRB-2016_film-RRB-#0", "Jackie (2016 film): Jackie is a 2016 film.")]


def test_row_to_passages_skips_empty_items():
    assert row_to_passages([["T", "0", ""], ["T", "1"]]) == []
