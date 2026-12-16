"""Fixed row preparation that runs once on the whole table, before any split."""

from machine_learning_lib import register


@register.processor("deck_from_cabin")
def deck_from_cabin(rows):
    """Cabin "C85" was on deck C. A missing cabin gives a missing deck."""
    return rows.assign(deck=rows["cabin"].str[0])
