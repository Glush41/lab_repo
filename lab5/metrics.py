import numpy as np
from scipy.stats import ks_2samp

def psi(expected, actual, buckets=10):
    """PSI между двумя распределениями (гистограммы)."""
    eps = 1e-6
    e_hist, bin_edges = np.histogram(expected, bins=buckets, range=(0, 255))
    a_hist, _ = np.histogram(actual, bins=bin_edges)
    e_pct = (e_hist + eps) / (e_hist.sum() + eps * buckets)
    a_pct = (a_hist + eps) / (a_hist.sum() + eps * buckets)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))

def ks_stat(expected, actual):
    """KS-статистика между двумя распределениями."""
    return float(ks_2samp(expected, actual).statistic)

def channel_metrics(real, synthetic):
    """PSI и KS по каналам R, G, B (усреднённые по пикселям)."""
    rows = []
    for ch, name in enumerate(["R", "G", "B"]):
        real_ch = real[:, :, :, ch].flatten()
        syn_ch = synthetic[:, :, :, ch].flatten()
        rows.append({
            "channel": name,
            "psi": psi(real_ch, syn_ch),
            "ks": ks_stat(real_ch, syn_ch),
        })
    return rows
