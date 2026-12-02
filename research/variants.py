V0 = dict(k=1, sizing="rescale")

VARIANTS = {
    "v0": V0,
    "A":  {**V0, "k": None},            # Marchenko–Pastur K
    "B":  {**V0, "sizing": "fixed"},    # fixed 0.05 per name, no rescale
    "C": {**V0, "s_close_long" :0.25, "s_close_short" :0.25},
    "D": {**V0, "pca_window" : 126}
}