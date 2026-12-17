"""Indikator potensi banjir berbasis aturan. BELUM divalidasi terhadap kejadian banjir aktual; bukan peringatan dini resmi."""
LEVELS = ["Rendah", "Sedang", "Tinggi", "Sangat tinggi"]


def indicator(q_now, q_pred, rain3, sm, t):
    """t: ambang persentil lokasi itu sendiri dari periode training (q80..q99, r3_90/95/99, sm90)."""
    q = max(q_now, q_pred); why = []
    s = sum(int(q >= t[k]) for k in ("q80", "q90", "q95", "q99"))
    if s: why.append(f"debit di atas persentil {[80, 90, 95, 99][s - 1]}")
    r = int(rain3 >= t["r3_90"]) + int(rain3 >= t["r3_95"])      # int(): numpy bool + bool = bool, bukan 2
    if r: s += r; why.append(f"hujan 3 hari di atas persentil {90 if r == 1 else 95}")
    if sm is not None and sm >= t["sm90"]: s += 1; why.append("tanah sangat basah")
    if q >= t["q80"] and q_pred > 1.25 * q_now: s += 1; why.append("debit diprediksi naik lebih dari 25%")
    s = int(s); return dict(score=s, level=LEVELS[0 if s < 2 else 1 if s < 4 else 2 if s < 6 else 3], reasons=why)
