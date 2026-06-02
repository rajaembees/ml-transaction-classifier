import os
import numpy as np
import pandas as pd

CARD_TYPES = ["Debit", "Credit", "Prepaid"]

# Per-channel generation config: count, (amount mean/std/min/max), hour mean/std,
# card_type probs, merchants, merchant probs, feature probs, response_time (mean/std/min/max),
# terminal, (mti_options, mti_probs)
CHANNEL_CFG = {
    "ATM": dict(
        count=750, amount=(150,80,20,500), hour=(14,4),
        card_probs=[0.80,0.15,0.05],
        merchants=["Fuel","Retail"], merch_probs=[0.60,0.40],
        is_intl=0.05, card_present=0.99, pin_used=0.95,
        contactless=0.01, cvv=0.10, rt=(900,300,400,2500),
        terminal="Unattended",
        mti=(["0200","0400","0420"],[0.85,0.10,0.05]),
    ),
    "POS": dict(
        count=1750, amount=(85,70,5,400), hour=(13,4),
        card_probs=[0.50,0.45,0.05],
        merchants=["Retail","Grocery","Restaurant","Entertainment","Healthcare"],
        merch_probs=[0.30,0.25,0.25,0.15,0.05],
        is_intl=0.03, card_present=0.97, pin_used=0.60,
        contactless=0.20, cvv=0.30, rt=(450,150,200,1000),
        terminal="Attended",
        mti=(["0200","0100","0400","0420","0800"],[0.70,0.15,0.10,0.04,0.01]),
    ),
    "Online": dict(
        count=1250, amount=(250,200,10,2000), hour=(20,4),
        card_probs=[0.30,0.65,0.05],
        merchants=["Retail","Entertainment","Travel","Healthcare"],
        merch_probs=[0.40,0.25,0.25,0.10],
        is_intl=0.20, card_present=0.01, pin_used=0.01,
        contactless=0.00, cvv=0.95, rt=(700,300,200,2000),
        terminal="Virtual",
        mti=(["0100","0200","0400","0420","0800"],[0.50,0.35,0.12,0.02,0.01]),
    ),
    "Mobile": dict(
        count=600, amount=(60,50,1,250), hour=(19,4),
        card_probs=[0.50,0.45,0.05],
        merchants=["Restaurant","Entertainment","Retail","Grocery"],
        merch_probs=[0.35,0.30,0.25,0.10],
        is_intl=0.05, card_present=0.00, pin_used=0.00,
        contactless=0.00, cvv=0.70, rt=(350,100,150,700),
        terminal="Virtual",
        mti=(["0200","0100","0400","0420"],[0.70,0.20,0.08,0.02]),
    ),
    "Contactless": dict(
        count=500, amount=(35,25,1,100), hour=(12,3),
        card_probs=[0.50,0.40,0.10],
        merchants=["Grocery","Restaurant","Retail","Fuel"],
        merch_probs=[0.35,0.30,0.25,0.10],
        is_intl=0.02, card_present=1.00, pin_used=0.05,
        contactless=1.00, cvv=0.15, rt=(180,60,80,400),
        terminal="Attended",
        mti=(["0200","0100","0400"],[0.85,0.10,0.05]),
    ),
    "MOTO": dict(
        count=150, amount=(180,120,20,600), hour=(13,2),
        card_probs=[0.25,0.70,0.05],
        merchants=["Travel","Entertainment","Healthcare","Retail"],
        merch_probs=[0.40,0.25,0.20,0.15],
        is_intl=0.15, card_present=0.00, pin_used=0.00,
        contactless=0.00, cvv=0.85, rt=(1800,500,800,3500),
        terminal="MOTO",
        mti=(["0100","0200","0400","0420"],[0.60,0.25,0.12,0.03]),
    ),
}


def generate_transactions(output_path, seed=42):
    rng = np.random.default_rng(seed)
    batches = []
    txn_id = 1

    def clipped(mean, std, lo, hi, n):
        out = []
        while len(out) < n:
            s = rng.normal(mean, std, n * 3)
            out.extend(s[(s >= lo) & (s <= hi)].tolist())
        return np.array(out[:n])

    for channel, c in CHANNEL_CFG.items():
        n = c["count"]
        amounts   = clipped(*c["amount"], n)
        hours     = np.clip(rng.normal(*c["hour"], n).astype(int), 0, 23)
        days      = rng.integers(0, 7, n)
        cards     = rng.choice(CARD_TYPES, n, p=c["card_probs"])
        merchants = rng.choice(c["merchants"], n, p=c["merch_probs"])
        rts       = clipped(*c["rt"], n).astype(int)
        mtis      = rng.choice(c["mti"][0], n, p=c["mti"][1])

        terminals = (rng.choice(["Attended","Unattended"], n, p=[0.80,0.20])
                     if channel == "POS" else np.full(n, c["terminal"]))

        def bern(p): return (rng.random(n) < p).astype(int)

        batch = pd.DataFrame({
            "transaction_id":   [f"TXN{txn_id+i:06d}" for i in range(n)],
            "amount":           np.round(amounts, 2),
            "hour":             hours,
            "day_of_week":      days,
            "card_type":        cards,
            "merchant_category":merchants,
            "is_international": bern(c["is_intl"]),
            "card_present":     bern(c["card_present"]),
            "pin_used":         bern(c["pin_used"]),
            "contactless":      bern(c["contactless"]),
            "cvv_verified":     bern(c["cvv"]),
            "response_time_ms": rts,
            "terminal_type":    terminals,
            "mti":              mtis,
            "channel":          channel,
        })
        batches.append(batch)
        txn_id += n

    df = (pd.concat(batches, ignore_index=True)
            .sample(frac=1, random_state=seed)
            .reset_index(drop=True))

    dir_name = os.path.dirname(output_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df):,} transactions  ->  {output_path}")
    return df
