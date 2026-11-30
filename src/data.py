from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RANDOM_STATE = 42
TEST_SIZE = 0.2

SHIPPING_TARGET = "Reached.on.Time_Y.N"
SHIPPING_NUM = [
    "Customer_care_calls", "Customer_rating", "Cost_of_the_Product",
    "Prior_purchases", "Discount_offered", "Weight_in_gms",
]
SHIPPING_CAT = ["Warehouse_block", "Mode_of_Shipment", "Product_importance", "Gender"]


def load_shipping():
    df = pd.read_csv(DATA_DIR / "shipping.csv")
    df = df.drop(columns=["ID"])
    y = df.pop(SHIPPING_TARGET)
    return df, y


def split_shipping():
    X, y = load_shipping()
    return train_test_split(X, y, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=y)


class ShippingFeatures(BaseEstimator, TransformerMixin):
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


BIGMART_TARGET = "Item_Outlet_Sales"
BIGMART_NUM = ["Item_Weight", "Item_Visibility", "Item_MRP", "Outlet_Establishment_Year"]
BIGMART_CAT = ["Item_Fat_Content", "Item_Type", "Outlet_Identifier", "Outlet_Size",
               "Outlet_Location_Type", "Outlet_Type"]


def load_bigmart():
    df = pd.read_csv(DATA_DIR / "bigmart.csv")
    y = df.pop(BIGMART_TARGET)
    return df, y


def split_bigmart():
    X, y = load_bigmart()
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


class BigMartCleaner(BaseEstimator, TransformerMixin):
    FAT_MAP = {"LF": "Low Fat", "low fat": "Low Fat", "reg": "Regular"}

    def __init__(self, add_features=True):
        self.add_features = add_features

    def fit(self, X, y=None):
        X = X.copy()
        self.item_weight_ = X.groupby("Item_Identifier")["Item_Weight"].mean()
        self.weight_median_ = X["Item_Weight"].median()
        vis = X["Item_Visibility"].replace(0, np.nan)
        self.item_visibility_ = vis.groupby(X["Item_Identifier"]).mean()
        self.visibility_median_ = vis.median()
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
            X["Item_Category"] = X["Item_Identifier"].str[:2]
            X.loc[X["Item_Category"] == "NC", "Item_Fat_Content"] = "Non-Edible"
            X["Outlet_Age"] = 2013 - X["Outlet_Establishment_Year"]
        return X.drop(columns=["Item_Identifier"])


class MrpOutletInteractions(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.outlets_ = sorted(X["Outlet_Identifier"].unique())
        return self

    def transform(self, X):
        X = X.copy()
        for outlet in self.outlets_:
            X[f"MRP_x_{outlet}"] = X["Item_MRP"] * (X["Outlet_Identifier"] == outlet)
        return X

    def interaction_names(self):
        return [f"MRP_x_{o}" for o in self.outlets_]
