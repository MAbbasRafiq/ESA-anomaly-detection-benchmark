import importlib

_ALGORITHMS = [
    "arima", "autoencoder", "bagel", "baseline_increasing", "baseline_normal", "baseline_random", "cblof",
    "cof", "copod", "dae", "damp", "dc_vae", "dbstream", "deepant", "deepnap", "donut", "dspot",
    "dwt_mlead", "eif", "encdec_ad", "ensemble_gi", "fast_mcd", "fft", "generic_rf", "generic_xgb",
    "grammarviz3", "grammarviz3_multi", "hbos", "health_esn", "hif", "hotsax", "hybrid_knn", "if_lof",
    "iforest", "img_embedding_cae", "kmeans", "knn", "laser_dbn", "left_stampi", "lof", "lstm_ad",
    "lstm_vae", "median_method", "minibatch_kmeans", "mscred", "mstamp", "mtad_gat", "multi_hmm",
    "multi_subsequence_lof", "multinorma", "mvalmod", "norma", "normalizing_flows", "novelty_svr",
    "numenta_htm", "ocean_wnn", "omnianomaly", "pcc", "pci", "phasespace_svm", "pst",
    "random_black_forest", "robust_pca", "s_h_esd", "sand", "sarima", "series2graph", "sr", "sr_cnn",
    "ssa", "stamp", "std", "stomp", "subsequence_fast_mcd", "subsequence_eif", "subsequence_if",
    "subsequence_knn", "subsequence_lof", "tanogan", "tarzan", "telemanom", "telemanom_esa", "torsk",
    "triple_es", "ts_bitmap", "valmod",
]

for _module_name in _ALGORITHMS:
    try:
        module = importlib.import_module(f".{_module_name}", __name__)
        globals()[_module_name] = getattr(module, _module_name)
    except Exception:
        pass

__all__ = _ALGORITHMS
