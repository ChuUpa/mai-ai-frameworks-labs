"""Загрузка датасетов, фиксированное разбиение и преобразования признаков.

Все лабораторные используют ОДИНАКОВОЕ разбиение train/test (random_state=42),
чтобы результаты разных алгоритмов можно было честно сравнивать в итоговом ноутбуке.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---------------------------------------------------------------------------
# Классификация: E-Commerce Shipping Data
# ---------------------------------------------------------------------------
SHIPPING_TARGET = "Reached.on.Time_Y.N"  # 1 — заказ ОПОЗДАЛ, 0 — доставлен вовремя
SHIPPING_NUM = [
    "Customer_care_calls", "Customer_rating", "Cost_of_the_Product",
    "Prior_purchases", "Discount_offered", "Weight_in_gms",
]
SHIPPING_CAT = ["Warehouse_block", "Mode_of_Shipment", "Product_importance", "Gender"]


def load_shipping():
    """Возвращает признаки X и целевую переменную y (1 = опоздание)."""
    df = pd.read_csv(DATA_DIR / "shipping.csv")
    df = df.drop(columns=["ID"])  # ID — порядковый номер, не несёт информации
    y = df.pop(SHIPPING_TARGET)
    return df, y


def split_shipping():
    X, y = load_shipping()
    # stratify сохраняет долю опозданий (~60%) одинаковой в train и test
    return train_test_split(X, y, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=y)


class ShippingFeatures(BaseEstimator, TransformerMixin):
    """Новые признаки для датасета доставок (гипотеза из EDA).

    high_discount — скидка выше порога (в train все такие заказы опоздали);
    risky_weight  — вес в «опасном» диапазоне, где опоздания почти 100%.
    Пороги — гиперпараметры, найдены по графикам на обучающей выборке.
    """

    def __init__(self, discount_threshold=10, weight_low=2000, weight_high=4000):
        self.discount_threshold = discount_threshold
        self.weight_low = weight_low
        self.weight_high = weight_high

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["high_discount"] = (X["Discount_offered"] > self.discount_threshold).astype(int)
        X["risky_weight"] = X["Weight_in_gms"].between(
            self.weight_low, self.weight_high, inclusive="left").astype(int)
        return X


# ---------------------------------------------------------------------------
# Регрессия: BigMart Sales
# ---------------------------------------------------------------------------
BIGMART_TARGET = "Item_Outlet_Sales"
BIGMART_NUM = ["Item_Weight", "Item_Visibility", "Item_MRP", "Outlet_Establishment_Year"]
BIGMART_CAT = ["Item_Fat_Content", "Item_Type", "Outlet_Identifier", "Outlet_Size",
               "Outlet_Location_Type", "Outlet_Type"]


def load_bigmart():
    """Возвращает признаки X и целевую переменную y (выручка товара в магазине)."""
    df = pd.read_csv(DATA_DIR / "bigmart.csv")
    y = df.pop(BIGMART_TARGET)
    return df, y


def split_bigmart():
    X, y = load_bigmart()
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


class BigMartCleaner(BaseEstimator, TransformerMixin):
    """Чистка данных и новые признаки для BigMart.

    Все статистики (средний вес товара, мода размера магазина и т.д.) считаются
    ТОЛЬКО в fit, то есть по обучающей выборке, — так нет утечки данных из теста.
    """

    FAT_MAP = {"LF": "Low Fat", "low fat": "Low Fat", "reg": "Regular"}

    def __init__(self, add_features=True):
        self.add_features = add_features

    def fit(self, X, y=None):
        X = X.copy()
        # Один и тот же товар (Item_Identifier) весит одинаково в любом магазине
        self.item_weight_ = X.groupby("Item_Identifier")["Item_Weight"].mean()
        self.weight_median_ = X["Item_Weight"].median()
        # Нулевая «видимость» товара на полке физически невозможна — это пропуск
        vis = X["Item_Visibility"].replace(0, np.nan)
        self.item_visibility_ = vis.groupby(X["Item_Identifier"]).mean()
        self.visibility_median_ = vis.median()
        # Размер магазина: мода по типу магазина
        self.size_by_type_ = (X.dropna(subset=["Outlet_Size"])
                              .groupby("Outlet_Type")["Outlet_Size"]
                              .agg(lambda s: s.mode().iloc[0]))
        return self

    def transform(self, X):
        X = X.copy()
        X["Item_Fat_Content"] = X["Item_Fat_Content"].replace(self.FAT_MAP)

        w = X["Item_Identifier"].map(self.item_weight_)
        X["Item_Weight"] = X["Item_Weight"].fillna(w).fillna(self.weight_median_)

        vis = X["Item_Visibility"].replace(0, np.nan)
        vis = vis.fillna(X["Item_Identifier"].map(self.item_visibility_))
        X["Item_Visibility"] = vis.fillna(self.visibility_median_)

        size = X["Outlet_Type"].map(self.size_by_type_)
        X["Outlet_Size"] = X["Outlet_Size"].fillna(size).fillna("Small")

        if self.add_features:
            # Первые 2 буквы ID: FD — еда, DR — напитки, NC — непродовольственные
            X["Item_Category"] = X["Item_Identifier"].str[:2]
            # У непродовольственных товаров «жирность» бессмысленна
            X.loc[X["Item_Category"] == "NC", "Item_Fat_Content"] = "Non-Edible"
            # Данные за 2013 год → возраст магазина
            X["Outlet_Age"] = 2013 - X["Outlet_Establishment_Year"]
        return X.drop(columns=["Item_Identifier"])
