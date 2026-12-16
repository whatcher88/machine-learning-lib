"""Two classic Titanic features, written once and selected by name in YAML."""

from pandas import DataFrame, Series

from machine_learning_lib import Preprocessor, register


@register.preprocessor("title_from_name")
class TitleFromName(Preprocessor):
    """Turn "Allen, Miss. Elisabeth Walton" into "Miss"."""

    def fit(self, X: DataFrame, y: Series):
        return self

    def transform(self, X: DataFrame) -> DataFrame:
        names = X["name"].astype("string")
        title = names.str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
        return DataFrame({"title": title.astype("string")}, index=X.index)

    def source_columns(self, inputs: tuple[str, ...]) -> dict[str, str]:
        return {"title": "name"}


@register.preprocessor("family_size")
class FamilySize(Preprocessor):
    """Siblings or spouses + parents or children + the passenger."""

    def fit(self, X: DataFrame, y: Series):
        return self

    def transform(self, X: DataFrame) -> DataFrame:
        size = X["sibsp"] + X["parch"] + 1
        return DataFrame({"family_size": size.astype(float)}, index=X.index)

    def source_columns(self, inputs: tuple[str, ...]) -> dict[str, str]:
        return {"family_size": "sibsp"}
