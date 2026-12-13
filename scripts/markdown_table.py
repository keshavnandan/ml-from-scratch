"""Shared Markdown table formatting for report scripts."""


def format_table(table):
    """Render rows as a pipe table, padding cells to their column width.

    The table is a non-empty two-dimensional list of strings. The first
    row contains the column names. Each subsequent row contains one value
    per column, in the same order as the header. All cells must already
    be strings. Format numbers before passing them in, e.g. f"{value:.2f}".

    Example:
        [
            ["step", "loss", "learning_rate"],
            ["10", "5.93", "0.05"],
        ]
    """

    # zip(*table) walks the table column by column instead of row by row
    widths = [max(len(cell) for cell in column) for column in zip(*table)]

    def line(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    separator = "| " + " | ".join("-" * w for w in widths) + " |"

    body = "\n".join(line(row) for row in table[1:])

    return "\n".join(
        [
            line(table[0]),
            separator,
            body,
        ]
    )
