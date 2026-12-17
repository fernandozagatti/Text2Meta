"""
Recomputes the base-level performance matrix: macro F1 (and accuracy) of the 15 vectorizer x algorithm
pairs for each of the 212 datasets of the meta-knowledge.

Reduced version of the MetaText-ClassifAI protocol (same preprocessing, same vectorizer optimisation criterion,
same classifiers and search spaces, same scoring), with the following budget reductions:
  * each dataset is subsampled (stratified) to at most N_MAX documents;
  * the similarity-based vectorizer optimisation is run on a stratified sample of at most VEC_SAMPLE training
    documents, and the Word2Vec grid uses vector sizes {100, 300} instead of {100, 1000, 5000};
  * Bayesian optimisation uses N_ITER iterations (instead of 32), 3-fold CV, scoring = macro F1;
  * the 80/20 train/test split is stratified and the vectorizers are fitted on the training part only.
Classes with fewer than MIN_CLASS documents are removed (needed for stratified CV).

Usage:  python compute_performance_matrix.py [--ids 0 1 2] [--workers 14]
One JSON file per dataset is written to data/performance_matrix/ (existing files are skipped -> resumable).
"""
import argparse, json, os, re, time, traceback, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")

HERE = Path(__file__).parent
RAW = HERE / "data_raw" / "meta-examples"
OUT = HERE / "data" / "performance_matrix"
N_MAX, VEC_SAMPLE, N_ITER, MIN_CLASS, SEED = 5000, 1000, 10, 5, 42

VEC_GRIDS = {
    "tf-idf": {"max_features": [100, 1000, 5000], "ngram_range": [(1, 1), (1, 2), (1, 3)], "min_df": [1, 10], "max_df": [0.8, 1.0], "norm": ["l1", "l2"]},
    "bow": {"max_features": [100, 1000, 5000], "ngram_range": [(1, 1), (1, 2), (1, 3)], "min_df": [1, 10], "max_df": [0.8, 1.0], "binary": [True, False]},
    "word2vec": {"vector_size": [100, 300], "window": [3, 5, 7], "min_count": [5, 10], "sg": [0, 1], "hs": [0, 1], "workers": [1]},
}


def read_csv_any(path):
    import pandas as pd
    for enc in ("utf-8", "latin-1", "utf-16"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except Exception:
            continue
    raise ValueError(f"could not read {path}")


def preprocess(df, col, target):
    import pandas as pd
    from unidecode import unidecode
    from nltk.corpus import stopwords
    sw = {unidecode(w).lower() for w in stopwords.words("english")}
    df = df[[col, target]].dropna().copy()
    df[col] = df[col].astype(str)
    clean = df[col].str.lower().map(lambda x: re.sub(r"[^a-zA-Z0-9À-ÿ\s]", " ", unidecode(x)))
    df["cleaned_text"] = clean.map(lambda x: " ".join(w for w in x.split() if w not in sw))
    df = df[df["cleaned_text"].str.strip() != ""]
    df["y"] = df[target].astype(str)
    counts = df["y"].value_counts()
    df = df[df["y"].isin(counts[counts >= MIN_CLASS].index)]
    return df[["cleaned_text", "y"]].reset_index(drop=True)


def stratified_sample(df, n, seed=SEED):
    from sklearn.model_selection import train_test_split
    if len(df) <= n:
        return df
    s, _ = train_test_split(df, train_size=n, stratify=df["y"], random_state=seed)
    return s.reset_index(drop=True)


def w2v_matrix(model, docs, dim):
    import numpy as np
    M = np.zeros((len(docs), dim), dtype=np.float32)
    for i, toks in enumerate(docs):
        v = [model.wv[t] for t in toks if t in model.wv]
        if v:
            M[i] = np.mean(v, axis=0)
    return M


def optimise_vectorizer(kind, texts):
    """Similarity-based optimisation (MetaText-ClassifAI): choose the configuration with the lowest mean cosine similarity."""
    import numpy as np
    from sklearn.model_selection import ParameterGrid
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from gensim.models import Word2Vec
    best, best_score = None, np.inf
    defaults = {"tf-idf": {}, "bow": {}, "word2vec": {"vector_size": 100, "window": 5, "min_count": 5, "workers": 1, "sg": 0, "hs": 0}}
    for params in [defaults[kind]] + list(ParameterGrid(VEC_GRIDS[kind])):
        try:
            if kind == "word2vec":
                toks = [t.split() for t in texts]
                m = Word2Vec(toks, seed=SEED, **params)
                X = w2v_matrix(m, toks, params["vector_size"])
            else:
                X = (TfidfVectorizer if kind == "tf-idf" else CountVectorizer)(**params).fit_transform(texts)
            score = float(np.mean(cosine_similarity(X)))
        except Exception:
            score = np.inf
        if score < best_score:
            best, best_score = params, score
    return best


def search_space(model):
    from skopt.space import Real, Integer, Categorical
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    if model == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=1), {"n_estimators": Integer(50, 200), "max_depth": Integer(5, 50), "min_samples_split": Integer(2, 5), "min_samples_leaf": Integer(1, 5), "max_features": Categorical(["sqrt", "log2"])}
    if model == "nb":
        return MultinomialNB(), {"alpha": Real(1e-3, 1e1, prior="log-uniform"), "fit_prior": Categorical([True, False])}
    if model == "svm":
        return SVC(random_state=SEED, max_iter=1000), {"C": Real(1e-3, 1e1, prior="log-uniform"), "gamma": Real(1e-3, 1e1, prior="log-uniform"), "degree": Integer(2, 4)}
    if model == "knn":
        return KNeighborsClassifier(), {"n_neighbors": Integer(1, 50), "leaf_size": Integer(10, 50)}
    if model == "lr":
        return LogisticRegression(random_state=SEED), {"C": Real(1e-3, 1e1, prior="log-uniform"), "max_iter": Integer(100, 1000)}


def run_dataset(i, col, target):
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score, accuracy_score
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from gensim.models import Word2Vec
    from skopt import BayesSearchCV
    t0 = time.time()
    out = {"dataset": i, "column": col, "target": target}
    df = read_csv_any(RAW / f"{i}.csv")
    out["n_raw"] = int(len(df))
    df = preprocess(df, col, target)
    out["n_clean"] = int(len(df)); out["n_classes"] = int(df["y"].nunique())
    df = stratified_sample(df, N_MAX)
    out["n_used"] = int(len(df))
    tr, te = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=SEED)
    ytr, yte = tr["y"].values, te["y"].values
    vec_sample = stratified_sample(tr.reset_index(drop=True), VEC_SAMPLE)["cleaned_text"].tolist()
    out["results"] = {}
    for kind in ["bow", "tf-idf", "word2vec"]:
        params = optimise_vectorizer(kind, vec_sample)
        if kind == "word2vec":
            toks_tr = [t.split() for t in tr["cleaned_text"]]
            m = Word2Vec(toks_tr, seed=SEED, **params)
            Xtr = w2v_matrix(m, toks_tr, params["vector_size"])
            Xte = w2v_matrix(m, [t.split() for t in te["cleaned_text"]], params["vector_size"])
        else:
            v = (TfidfVectorizer if kind == "tf-idf" else CountVectorizer)(**params)
            Xtr = v.fit_transform(tr["cleaned_text"]); Xte = v.transform(te["cleaned_text"])
        for model in ["nb", "lr", "svm", "knn", "rf"]:
            key = f"{kind}+{model}"
            t1 = time.time()
            try:
                clf, space = search_space(model)
                opt = BayesSearchCV(clf, space, n_iter=N_ITER, cv=3, scoring="f1_macro", random_state=SEED, n_jobs=1)
                opt.fit(Xtr, ytr)
                p = opt.predict(Xte)
                out["results"][key] = {"f1_macro": float(f1_score(yte, p, average="macro")), "accuracy": float(accuracy_score(yte, p)),
                                       "cv_f1_macro": float(opt.best_score_), "params": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in opt.best_params_.items()},
                                       "time_s": round(time.time() - t1, 1)}
            except Exception as e:  # e.g. MultinomialNB with negative Word2Vec features
                out["results"][key] = {"f1_macro": None, "accuracy": None, "error": str(e)[:200]}
        out.setdefault("vectorizer_params", {})[kind] = {k: str(v) for k, v in params.items()}
    out["time_s"] = round(time.time() - t0, 1)
    return out


def worker(i, col, target):
    dst = OUT / f"{i}.json"
    try:
        res = run_dataset(i, col, target)
    except Exception as e:
        res = {"dataset": i, "error": str(e), "traceback": traceback.format_exc()[-2000:]}
    dst.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return i, res.get("time_s"), res.get("error")


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    info = pd.read_csv(HERE / "data" / "datasets_for_meta-knowledge.csv", sep=None, engine="python")
    ids = a.ids if a.ids else list(range(212))
    todo = [i for i in ids if not (OUT / f"{i}.json").exists()]
    # largest files first, so that long jobs start early
    todo.sort(key=lambda i: -(RAW / f"{i}.csv").stat().st_size if (RAW / f"{i}.csv").exists() else 0)
    print(f"{len(todo)} datasets to process with {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(worker, i, info.loc[i, "Column"], info.loc[i, "Target"]): i for i in todo}
        for k, f in enumerate(as_completed(futs), 1):
            i, t, err = f.result()
            print(f"[{k}/{len(todo)}] dataset {i}: {t}s {'ERROR ' + err if err else ''}", flush=True)
