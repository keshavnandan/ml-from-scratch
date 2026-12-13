from scripts.markdown_table import format_table


def test_format_table_pads_each_column_to_its_widest_cell():
    table = [
        ["step", "loss", "label"],
        ["0", "12.345", ""],
        ["100", "0.20", "final"],
    ]

    assert format_table(table) == "\n".join(
        [
            "| step | loss   | label |",
            "| ---- | ------ | ----- |",
            "| 0    | 12.345 |       |",
            "| 100  | 0.20   | final |",
        ]
    )


def test_format_table_renders_a_header_without_data_rows():
    assert format_table([["step", "loss"]]).splitlines() == [
        "| step | loss |",
        "| ---- | ---- |",
    ]
