import json

from src.inference.clicks import ClickSet, load_clicks


def test_load_clicks_supports_alias_keys_and_dict_coordinates(tmp_path):
    click_file = tmp_path / "clicks.json"
    click_file.write_text(
        json.dumps(
            {
                "positive": [{"x": 7, "y": 5, "z": 3}],
                "negative": [{"x": 1, "y": 2, "z": 4}],
            }
        )
    )

    clicks = load_clicks(click_file)

    assert clicks.foreground == [(3, 5, 7)]
    assert clicks.background == [(4, 2, 1)]
    assert clicks.has_clicks


def test_load_clicks_supports_list_coordinates_with_declared_order(tmp_path):
    click_file = tmp_path / "clicks.json"
    click_file.write_text(
        json.dumps(
            {
                "foreground": [[9, 8, 7]],
                "background": [[1, 2, 3]],
            }
        )
    )

    clicks = load_clicks(click_file, coordinate_order="xyz")

    assert clicks.foreground == [(7, 8, 9)]
    assert clicks.background == [(3, 2, 1)]


def test_clickset_empty_represents_step_zero():
    clicks = ClickSet()

    assert clicks.foreground == []
    assert clicks.background == []
    assert clicks.has_clicks is False
