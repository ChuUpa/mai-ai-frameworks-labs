"""Типовые схемы препроцессинга (переиспользуются во всех лабораторных)."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(num_cols, cat_cols, scale=False):
    """Числовые: заполнение медианой (+ стандартизация, если scale=True).
    Категориальные: заполнение самым частым значением + one-hot кодирование."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = [("num", Pipeline(num_steps), list(num_cols))]
    if cat_cols:
        transformers.append(("cat", cat_pipe, list(cat_cols)))
    return ColumnTransformer(transformers)
