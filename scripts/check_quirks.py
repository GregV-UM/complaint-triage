"""Check the dataset card's quirks against the data, with counts. Prints numbers only, never narrative text."""
import pandas as pd
import pyarrow.csv as pc

from complaint_triage.config import load_config
from complaint_triage.crosswalk import NEW_LABELS, OLD_LABELS
from complaint_triage.data import add_columns, check_narratives, load_narratives, split_masks


def main():
    cfg = load_config()
    df = add_columns(load_narratives(cfg), cfg)
    tr, va, te = split_masks(df, cfg)
    before = df.date < cfg["taxonomy_change"]

    print("== 1 taxonomy change on", cfg["taxonomy_change"].date())
    old, new = set(df.loc[before, "product"]), set(df.loc[~before, "product"])
    print(f"labels only before {len(old - new)}, only after {len(new - old)}, on both sides {len(old & new)}")
    print(f"labels match the expected lists: before {old == set(OLD_LABELS)}, after {new == set(NEW_LABELS)}")
    check_narratives(df, cfg)
    print("check_narratives passed")

    print("== 2 consumer loan split by sub-product (old taxonomy)")
    print(df.loc[before & (df["product"] == "Consumer Loan"), "product_new"].value_counts().to_string())

    print("== 3 Issue is downstream of Product")
    tr_issues, te_issues = set(df.loc[tr, "issue"]), set(df.loc[te, "issue"])
    print(f"distinct issues: train {len(tr_issues)}, test {len(te_issues)}, shared {len(tr_issues & te_issues)}")
    print(f"test complaints whose issue never appears in training: {1 - df.loc[te, 'issue'].isin(tr_issues).mean():.1%}")
    per_issue = df.loc[tr].groupby("issue")["product"].nunique()
    share = df.loc[tr, "issue"].map(per_issue).eq(1).mean()
    print(f"training complaints whose issue belongs to exactly one product: {share:.1%}")

    print("== 4 narratives only with consent")
    allc = pc.read_csv(cfg["data_dir"] / "raw" / "rows.csv",
                       parse_options=pc.ParseOptions(newlines_in_values=True),
                       convert_options=pc.ConvertOptions(include_columns=["Complaint ID", "Submitted via"])).to_pandas()
    total = len(allc)
    print(f"complaints {total:,}, with a narrative {len(df):,} ({len(df) / total:.1%})")
    mix = pd.DataFrame({"all complaints": allc["Submitted via"].value_counts(normalize=True),
                        "with a narrative": df["channel"].value_counts(normalize=True)}).fillna(0).round(3)
    print(mix.to_string())

    print("== 5 Consumer disputed? stops being collected")
    filled = df["disputed"].notna() & (df["disputed"].astype(str).str.strip() != "")
    print(f"last date with a value: {df.loc[filled, 'date'].max().date()}")
    print(f"filled before the change {filled[before].mean():.1%}, from the change {filled[~before].mean():.1%}")

    print("== 6 Other financial service sub-products in the training window (Trap 2)")
    ofs = df.loc[tr & (df["product"] == "Other financial service"), "sub_product"].value_counts()
    print(ofs.to_string())

    print("== 7 not on the card: duplicate narratives")
    dup = df["text"].duplicated(keep=False)
    print(f"narratives whose exact text appears more than once: {dup.sum():,} ({dup.mean():.1%}), "
          f"in {df.loc[dup, 'text'].nunique():,} distinct texts")
    train_texts = set(df.loc[tr, "text"])
    in_train = df.loc[te, "text"].isin(train_texts)
    print(f"test narratives identical to a training narrative: {in_train.sum():,} ({in_train.mean():.1%})")
    in_train_va = df.loc[va, "text"].isin(train_texts)
    print(f"validation narratives identical to a training narrative: {in_train_va.sum():,} ({in_train_va.mean():.1%})")
    labels = df.loc[dup].groupby("text")["product_new"].nunique()
    print(f"duplicated texts filed under more than one product (after the crosswalk): {(labels > 1).sum():,}")

    print("== 8 not on the card: masking and very short narratives")
    print(f"narratives containing XXXX: {df['text'].str.contains('XXXX', regex=False).mean():.1%}")
    print(f"narratives under 50 characters: {(df['text'].str.len() < 50).sum():,}")
    print(f"narrative dates {df.date.min().date()} to {df.date.max().date()}; "
          f"after the test window (not used): {(df.date >= cfg['test_end']).sum():,}")


if __name__ == "__main__":
    main()
