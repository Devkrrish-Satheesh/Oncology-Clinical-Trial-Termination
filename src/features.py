"""
Turn the ClinicalTrials.gov CSV download into one row per trial, with
features that were KNOWN WHEN THE TRIAL WAS DESIGNED AND REGISTERED.

Important: we must not use information that only exists because a trial
was terminated (data leakage). For example, "Enrollment" in a finished
trial is the ACTUAL number recruited, which is tiny for terminated trials
simply because they stopped early. A model using it would look brilliant
but be useless for predicting the future.
"""
import re

import numpy as np
import pandas as pd

CANCER_TYPES = {
    "breast": r"breast",
    "lung": r"lung|nsclc|sclc",
    "colorectal": r"colorectal|colon|rectal|rectum",
    "prostate": r"prostat",
    "leukaemia": r"leuk[ae]mia|\baml\b|\bcll\b|\bcml\b",
    "lymphoma": r"lymphoma",
    "myeloma": r"myeloma",
    "melanoma_skin": r"melanoma|skin",
    "pancreatic": r"pancrea",
    "ovarian_gyn": r"ovar|cervi|endometri|uter",
    "head_neck": r"head and neck|oral|laryn|pharyn",
    "brain": r"glioma|glioblastoma|brain",
    "liver": r"liver|hepatocellular",
    "kidney_bladder": r"renal|kidney|bladder|urothelial",
    "gastric_oesophageal": r"gastric|stomach|esophag|oesophag",
}

INTERVENTION_TYPES = ["DRUG", "BIOLOGICAL", "RADIATION", "PROCEDURE", "DEVICE", "BEHAVIORAL", "OTHER"]


def _split(s):
    """'a|b|c' -> ['a','b','c'];  missing -> []"""
    return [x for x in str(s).split("|") if x.strip()] if pd.notna(s) else []


def _design(s):
    """'Allocation: RANDOMIZED | Intervention Model: PARALLEL | ...' -> dict"""
    out = {}
    for part in str(s).split(" | ") if pd.notna(s) else []:
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _countries(locations):
    # each location ends with ", <Country>"
    return {loc.rsplit(",", 1)[-1].strip() for loc in _split(locations)}


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw[raw["Study Status"].isin(["COMPLETED", "TERMINATED"]) & (raw["Study Type"] == "INTERVENTIONAL")]
    df = pd.DataFrame(index=raw.index)
    df["nct_id"] = raw["NCT Number"]
    df["title"] = raw["Study Title"]
    df["terminated"] = (raw["Study Status"] == "TERMINATED").astype(int)

    # dates come as either "2016-02" or "2016-02-15": keep year-month only
    start = pd.to_datetime(raw["Start Date"].str[:7], format="%Y-%m", errors="coerce")
    posted = pd.to_datetime(raw["First Posted"].str[:7], format="%Y-%m", errors="coerce")
    df["start_year"] = start.dt.year
    # registered after the trial had already started? (a sign of less rigorous planning)
    df["months_registered_after_start"] = ((posted - start).dt.days / 30.4).clip(lower=0)
    df["registered_late"] = (df["months_registered_after_start"] > 3).astype(int)

    # design
    df["phase"] = raw["Phases"].fillna("NA").str.replace("|", "/", regex=False)
    design = raw["Study Design"].map(_design)
    df["allocation"] = design.map(lambda d: d.get("Allocation", "NA"))
    df["intervention_model"] = design.map(lambda d: d.get("Intervention Model", "NA"))
    df["primary_purpose"] = design.map(lambda d: d.get("Primary Purpose", "NA"))
    df["masking"] = design.map(lambda d: d.get("Masking", "NA").split(" ")[0])

    # interventions
    interventions = raw["Interventions"].map(_split)
    df["n_interventions"] = interventions.map(len)
    itypes = interventions.map(lambda xs: {x.split(":")[0].strip() for x in xs})
    for t in INTERVENTION_TYPES:
        df[f"has_{t.lower()}"] = itypes.map(lambda s: int(t in s))

    # outcomes and conditions
    df["n_primary_outcomes"] = raw["Primary Outcome Measures"].map(lambda s: len(_split(s)))
    df["n_secondary_outcomes"] = raw["Secondary Outcome Measures"].map(lambda s: len(_split(s)))
    df["n_conditions"] = raw["Conditions"].map(lambda s: len(_split(s)))
    df["summary_words"] = raw["Brief Summary"].fillna("").str.split().map(len)

    # sponsor
    df["sponsor_class"] = raw["Funder Type"].fillna("NA")
    df["n_collaborators"] = raw["Collaborators"].map(lambda s: len(_split(s)))

    # sites
    df["n_sites"] = raw["Locations"].map(lambda s: len(_split(s)))
    countries = raw["Locations"].map(_countries)
    df["n_countries"] = countries.map(len)
    df["us_site"] = countries.map(lambda c: int("United States" in c))

    # who can join
    df["sex"] = raw["Sex"].fillna("NA")
    age = raw["Age"].fillna("")
    df["includes_children"] = age.str.contains("CHILD").astype(int)
    df["includes_older_adults"] = age.str.contains("OLDER_ADULT").astype(int)

    # cancer type (from conditions + title)
    text = (raw["Conditions"].fillna("") + " " + raw["Study Title"].fillna("")).str.lower()
    for name, pat in CANCER_TYPES.items():
        df[f"cancer_{name}"] = text.str.contains(pat, regex=True).astype(int)
    df["n_cancer_types"] = df[[f"cancer_{k}" for k in CANCER_TYPES]].sum(axis=1)

    return df.reset_index(drop=True)


def load_dataframe(path="data/ctg-studies.csv"):
    raw = pd.read_csv(path, low_memory=False)
    return build_features(raw)
