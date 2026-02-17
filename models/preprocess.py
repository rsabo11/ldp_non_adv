import pandas as pd
import numpy as np


def preprocess_adult_without_S(csv_path: str):
    colnames = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education-num",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "native-country",
        "income",
    ]
    df = pd.read_csv(
        csv_path, header=None, names=colnames, na_values=" ?", skipinitialspace=True
    )
    df = df.dropna()

    df["y"] = df["income"].apply(lambda x: 1 if x.strip() == ">50K" else 0)
    df["S"] = df["sex"].apply(lambda x: 1 if x.strip() == "Female" else 0)

    for col in [
        "age",
        "education-num",
        "hours-per-week",
        "capital-gain",
        "capital-loss",
    ]:
        mn, mx = df[col].min(), df[col].max()
        df[col] = (df[col] - mn) / (mx - mn)

    df["race"] = df["race"].str.strip()
    df["marital-status"] = df["marital-status"].str.strip()

    df = pd.get_dummies(
        df, columns=["race", "marital-status"], drop_first=True)
    df = df.drop(
        columns=[
            "sex",
            "workclass",
            "education",
            "occupation",
            "relationship",
            "native-country",
            "income",
            "fnlwgt",
        ]
    )

    keep_cols = [
        "age",
        "education-num",
        "hours-per-week",
        "capital-gain",
        "capital-loss",
    ] + [
        c
        for c in df.columns
        if c.startswith("race_") or c.startswith("marital-status_")
    ]

    X_nonS = df[keep_cols].to_numpy(dtype=np.float32)
    S_orig = df["S"].to_numpy(dtype=np.int64)
    y = df["y"].to_numpy(dtype=np.int64)
    return X_nonS, S_orig, y, keep_cols


def preprocess_compas_without_S(csv_path: str):
    df = pd.read_csv(csv_path, low_memory=False)

    # Keep only African-American and Caucasian
    df = df[df["race"].isin(["African-American", "Caucasian"])]

    # Drop rows with missing values in essential columns
    df = df.dropna(
        subset=[
            "two_year_recid",
            "age",
            "priors_count",
            "days_b_screening_arrest",
            "sex",
            "c_charge_degree",
            "juv_fel_count",
            "juv_misd_count",
            "juv_other_count",
        ]
    )

    # Label columns
    df["y"] = df["two_year_recid"].astype(int)
    df["S"] = df["race"].apply(lambda x: 1 if x == "African-American" else 0)

    # Normalize continuous columns
    for col in ["age", "priors_count", "days_b_screening_arrest"]:
        df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

    # Clean and one-hot encode categorical columns
    df["sex"] = df["sex"].str.strip()
    df["c_charge_degree"] = df["c_charge_degree"].str.strip()

    df = pd.get_dummies(
        df, columns=["sex", "c_charge_degree"], drop_first=True)

    if "c_charge_degree_M" not in df:
        df["c_charge_degree_M"] = 0

    keep = [
        "age",
        "priors_count",
        "days_b_screening_arrest",
        "c_charge_degree_M",
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
    ]

    X_nonS = df[keep].to_numpy(dtype=np.float32)
    S_orig = df["S"].to_numpy(dtype=np.int64)
    y = df["y"].to_numpy(dtype=np.int64)
    return X_nonS, S_orig, y, keep


def preprocess_german_without_S(path: str):
    colnames = [
        "status",
        "duration",
        "credit_history",
        "purpose",
        "credit_amount",
        "savings",
        "employment_since",
        "installment_rate",
        "personal_status_sex",
        "guarantors",
        "residence_since",
        "property",
        "age",
        "other_installment_plans",
        "housing",
        "existing_credits",
        "job",
        "num_dependents",
        "telephone",
        "foreign_worker",
        "y",
    ]

    df = pd.read_csv(path, sep=" ", header=None, names=colnames)

    # Binary target: 1 = good credit, 0 = bad credit
    df["y"] = df["y"].apply(lambda x: 1 if x == 1 else 0)

    # Normalize continuous columns
    continuous = ["duration", "credit_amount", "age"]
    for col in continuous:
        mn, mx = df[col].min(), df[col].max()
        df[col] = (df[col] - mn) / (mx - mn)

    # Sensitive attribute
    df["S"] = (df["age"] < 0.25).astype(int)

    # One-hot encode categorical variables
    df = pd.get_dummies(
        df,
        columns=[
            "status",
            "credit_history",
            "purpose",
            "savings",
            "employment_since",
            "personal_status_sex",
            "guarantors",
            "property",
            "other_installment_plans",
            "housing",
            "job",
            "telephone",
            "foreign_worker",
        ],
        drop_first=True,
    )

    # Drop age (used to define S)
    df = df.drop(columns=["age"])

    keep_cols = [col for col in df.columns if col not in ["S", "y"]]
    X_nonS = df[keep_cols].to_numpy(dtype=np.float32)
    S_orig = df["S"].to_numpy(dtype=np.int64)
    y = df["y"].to_numpy(dtype=np.int64)
    return X_nonS, S_orig, y, keep_cols


def preprocess_communities_without_S(path: str = "data/communities.data"):
    # Load all 128 columns directly (from the official dataset structure)
    colnames = [
        "state",
        "county",
        "community",
        "communityname",
        "fold",
        "population",
        "householdsize",
        "racepctblack",
        "racePctWhite",
        "racePctAsian",
        "racePctHisp",
        "agePct12t21",
        "agePct12t29",
        "agePct16t24",
        "agePct65up",
        "numbUrban",
        "pctUrban",
        "medIncome",
        "pctWWage",
        "pctWFarmSelf",
        "pctWInvInc",
        "pctWSocSec",
        "pctWPubAsst",
        "pctWRetire",
        "medFamInc",
        "perCapInc",
        "whitePerCap",
        "blackPerCap",
        "indianPerCap",
        "AsianPerCap",
        "OtherPerCap",
        "HispPerCap",
        "NumUnderPov",
        "PctPopUnderPov",
        "PctLess9thGrade",
        "PctNotHSGrad",
        "PctBSorMore",
        "PctUnemployed",
        "PctEmploy",
        "PctEmplManu",
        "PctEmplProfServ",
        "PctOccupManu",
        "PctOccupMgmtProf",
        "MalePctDivorce",
        "MalePctNevMarr",
        "FemalePctDiv",
        "TotalPctDiv",
        "PersPerFam",
        "PctFam2Par",
        "PctKids2Par",
        "PctYoungKids2Par",
        "PctTeen2Par",
        "PctWorkMomYoungKids",
        "PctWorkMom",
        "NumIlleg",
        "PctIlleg",
        "NumImmig",
        "PctImmigRecent",
        "PctImmigRec5",
        "PctImmigRec8",
        "PctImmigRec10",
        "PctRecentImmig",
        "PctRecImmig5",
        "PctRecImmig8",
        "PctRecImmig10",
        "PctSpeakEnglOnly",
        "PctNotSpeakEnglWell",
        "PctLargHouseFam",
        "PctLargHouseOccup",
        "PersPerOccupHous",
        "PersPerOwnOccHous",
        "PersPerRentOccHous",
        "PctPersOwnOccup",
        "PctPersDenseHous",
        "PctHousLess3BR",
        "MedNumBR",
        "HousVacant",
        "PctHousOccup",
        "PctHousOwnOcc",
        "PctVacantBoarded",
        "PctVacMore6Mos",
        "MedYrHousBuilt",
        "PctHousNoPhone",
        "PctWOFullPlumb",
        "OwnOccLowQuart",
        "OwnOccMedVal",
        "OwnOccHiQuart",
        "RentLowQ",
        "RentMedian",
        "RentHighQ",
        "MedRent",
        "MedRentPctHousInc",
        "MedOwnCostPctInc",
        "MedOwnCostPctIncNoMtg",
        "NumInShelters",
        "NumStreet",
        "PctForeignBorn",
        "PctBornSameState",
        "PctSameHouse85",
        "PctSameCity85",
        "PctSameState85",
        "LemasSwornFT",
        "LemasSwFTPerPop",
        "LemasSwFTFieldOps",
        "LemasSwFTFieldPerPop",
        "LemasTotalReq",
        "LemasTotReqPerPop",
        "PolicReqPerOffic",
        "PolicPerPop",
        "RacialMatchCommPol",
        "PctPolicWhite",
        "PctPolicBlack",
        "PctPolicHisp",
        "PctPolicAsian",
        "PctPolicMinor",
        "OfficAssgnDrugUnits",
        "NumKindsDrugsSeiz",
        "PolicAveOTWorked",
        "LandArea",
        "PopDens",
        "PctUsePubTrans",
        "PolicCars",
        "PolicOperBudg",
        "LemasPctPolicOnPatr",
        "LemasGangUnitDeploy",
        "LemasPctOfficDrugUn",
        "PolicBudgPerPop",
        "ViolentCrimesPerPop",
    ]

    df = pd.read_csv(path, names=colnames, na_values="?")

    # Drop non-predictive columns (metadata)
    df = df.drop(columns=["state", "county",
                 "community", "communityname", "fold"])

    # Drop columns with excessive missing values
    df = df.dropna(thresh=int(df.shape[0] * 0.85), axis=1)

    # Drop remaining rows with NaNs
    df = df.dropna()

    # Target y (regression)
    df["y"] = df["ViolentCrimesPerPop"]
    df = df.drop(columns=["ViolentCrimesPerPop"])

    # Sensitive attribute — racepctblack (thresholded)
    df["S"] = df["racepctblack"].apply(lambda x: 1 if x > 0.5 else 0)
    df = df.drop(columns=["racepctblack"])

    # Normalize remaining columns
    continuous_cols = df.drop(columns=["S", "y"]).columns
    for col in continuous_cols:
        min_val, max_val = df[col].min(), df[col].max()
        if max_val != min_val:
            df[col] = (df[col] - min_val) / (max_val - min_val)
        else:
            df[col] = 0.0

    X_nonS = df[continuous_cols].to_numpy(dtype=np.float32)
    S_orig = df["S"].to_numpy(dtype=np.int64)
    y = df["y"].to_numpy(dtype=np.float32)
    return X_nonS, S_orig, y, list(continuous_cols)
