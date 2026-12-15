#!/usr/bin/env python3
"""VK MARCO Search Project — BM25F + CatBoostRanker.

End-to-end reproduction of the Kaggle submission from raw competition files.

Usage:
    python solution.py --train --predict
    python solution.py --predict --model-path ./vkmarco_work/catboost_model.cbm
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import pickle
import re
from collections import Counter

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_PATH = '/kaggle/input/competitions/search-project-vk-ir-hse-fall-2026/'
WORK_DIR = './vkmarco_work'
CHUNK_DIR = os.path.join(WORK_DIR, 'chunks')
MODEL_PATH = os.path.join(WORK_DIR, 'catboost_model.cbm')
SUBMISSION_PATH = 'submission.csv'

CHUNK_SIZE = 50_000
MAX_CHARS = 1_500
MAX_SAMPLE = 100_000
MAX_FEATURES = 30_000
BM25_K1, BM25_B = 1.5, 0.75

FEATURE_COLS = [
    'bm25_full', 'bm25_title', 'bm25_body',
    'query_len', 'doc_len', 'title_len',
    'query_coverage', 'token_overlap',
    'title_overlap', 'query_in_title',
    'tfidf_cosine',
]

_TOKEN_RE = re.compile(r'\w+')
_STEMMER = None


def tokenize(text: str) -> list[str]:
    global _STEMMER
    if _STEMMER is None:
        import Stemmer  # pystemmer
        _STEMMER = Stemmer.Stemmer('russian')
    toks = _TOKEN_RE.findall(text[:MAX_CHARS].lower())
    return list(_STEMMER.stemWords(toks)) if toks else []


def load_small_files(base_path: str) -> dict:
    return dict(
        train_queries=pd.read_csv(
            f'{base_path}vkmarco-doctrain-queries.tsv',
            sep='\t', header=None, names=['qid', 'query']),
        train_qrels=pd.read_csv(
            f'{base_path}vkmarco-doctrain-qrels.tsv',
            sep=' ', header=None, names=['qid', 'zero', 'docid', 'label']),
        eval_queries=pd.read_csv(
            f'{base_path}vkmarco-doceval-queries.tsv',
            sep='\t', header=None, names=['qid', 'query']),
        objects=pd.read_csv(f'{base_path}objects.csv'),
    )


def build_corpus_chunks(base_path: str, chunk_dir: str, needed_docids: set) -> int:
    os.makedirs(chunk_dir, exist_ok=True)
    len_title, len_body, len_full = {}, {}, {}
    df_title, df_body, df_full = Counter(), Counter(), Counter()
    chunk_data, chunk_idx, docid_to_chunk = {}, 0, {}

    gc.disable()
    try:
        with open(f'{base_path}vkmarco-docs.tsv', 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc='Docs'):
                parts = line.rstrip('\n').split('\t')
                if len(parts) != 4:
                    continue
                docid, _url, title, body = parts
                if docid not in needed_docids:
                    continue

                t_tok = tokenize(title)
                b_tok = tokenize(body)
                f_tok = t_tok + b_tok

                chunk_data[docid] = (
                    dict(Counter(t_tok)),
                    dict(Counter(b_tok)),
                    dict(Counter(f_tok)),
                )
                docid_to_chunk[docid] = chunk_idx
                len_title[docid] = len(t_tok)
                len_body[docid] = len(b_tok)
                len_full[docid] = len(f_tok)
                df_title.update(set(t_tok))
                df_body.update(set(b_tok))
                df_full.update(set(f_tok))

                if len(chunk_data) >= CHUNK_SIZE:
                    with open(f'{chunk_dir}/chunk_{chunk_idx}.pkl', 'wb') as fh:
                        pickle.dump(chunk_data, fh)
                    chunk_idx += 1
                    chunk_data = {}
                    gc.collect()
    finally:
        gc.enable()

    if chunk_data:
        with open(f'{chunk_dir}/chunk_{chunk_idx}.pkl', 'wb') as fh:
            pickle.dump(chunk_data, fh)
        chunk_idx += 1

    with open(f'{chunk_dir}/globals.pkl', 'wb') as fh:
        pickle.dump({
            'len_title': len_title, 'len_body': len_body, 'len_full': len_full,
            'df_title': dict(df_title), 'df_body': dict(df_body), 'df_full': dict(df_full),
            'docid_to_chunk': docid_to_chunk, 'num_chunks': chunk_idx,
        }, fh)
    return chunk_idx


def load_globals(chunk_dir: str) -> dict:
    with open(os.path.join(chunk_dir, 'globals.pkl'), 'rb') as fh:
        return pickle.load(fh)


def fit_tfidf(chunk_dir: str, num_chunks: int):
    from sklearn.feature_extraction.text import TfidfVectorizer
    sample_texts = []
    for cidx in range(num_chunks):
        if len(sample_texts) >= MAX_SAMPLE:
            break
        with open(f'{chunk_dir}/chunk_{cidx}.pkl', 'rb') as fh:
            chunk = pickle.load(fh)
        for _docid, (_tt, _bb, ff) in chunk.items():
            sample_texts.append(' '.join(ff.keys()))
            if len(sample_texts) >= MAX_SAMPLE:
                break
        del chunk
        gc.collect()
    vec = TfidfVectorizer(
        max_features=MAX_FEATURES, ngram_range=(1, 2), min_df=3,
        token_pattern=r'(?u)\b\w+\b',
    )
    vec.fit(sample_texts)
    del sample_texts
    gc.collect()
    return vec


def bm25_score(query_tokens, docid, tf_dict, len_dict, df_counter, avgdl, N):
    if docid not in tf_dict:
        return 0.0
    tf = tf_dict[docid]
    dl = len_dict[docid]
    s = 0.0
    for term in query_tokens:
        f = tf.get(term, 0)
        if f == 0:
            continue
        df = df_counter.get(term, 0)
        idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
        s += idf * (f * (BM25_K1 + 1)) / (f + BM25_K1 * (1 - BM25_B + BM25_B * (dl / avgdl)))
    return s


def _features_for_chunk(chunk_pairs, chunk_tf, query_dict, G, vectorizer, is_train):
    N = len(G['len_full'])
    avgdl_title = sum(G['len_title'].values()) / N
    avgdl_body = sum(G['len_body'].values()) / N
    avgdl_full = sum(G['len_full'].values()) / N
    len_title, len_body, len_full = G['len_title'], G['len_body'], G['len_full']
    df_title, df_body, df_full = G['df_title'], G['df_body'], G['df_full']

    q_cache = {}
    rows = []
    for row in chunk_pairs.itertuples(index=False):
        docid = row.docid
        if docid not in chunk_tf:
            continue
        qid = row.qid
        if qid not in q_cache:
            q_cache[qid] = tokenize(query_dict.get(qid, ''))
        q_tokens = q_cache[qid]
        tf_t, tf_b, tf_f = chunk_tf[docid]

        feats = {
            'bm25_full':  bm25_score(q_tokens, docid, {docid: tf_f}, len_full,  df_full,  avgdl_full,  N),
            'bm25_title': bm25_score(q_tokens, docid, {docid: tf_t}, len_title, df_title, avgdl_title, N),
            'bm25_body':  bm25_score(q_tokens, docid, {docid: tf_b}, len_body,  df_body,  avgdl_body,  N),
            'query_len': len(q_tokens),
            'doc_len': len_full.get(docid, 0),
            'title_len': len_title.get(docid, 0),
        }
        q_uniq = set(q_tokens)
        overlap = len(q_uniq & tf_f.keys())
        title_overlap = len(q_uniq & tf_t.keys())
        feats['query_coverage'] = overlap / (len(q_uniq) + 1e-6)
        feats['token_overlap'] = overlap
        feats['title_overlap'] = title_overlap
        feats['query_in_title'] = int(title_overlap > 0)

        if q_tokens:
            q_vec = vectorizer.transform([' '.join(q_tokens)])
            d_vec = vectorizer.transform([' '.join(tf_f.keys())])
            feats['tfidf_cosine'] = float(q_vec.multiply(d_vec).sum())
        else:
            feats['tfidf_cosine'] = 0.0

        feats['qid'] = qid
        feats['docid'] = docid
        if is_train:
            feats['label'] = row.label
        else:
            feats['ObjectId'] = row.ObjectId
        rows.append(feats)
    return rows


def build_train_features(train_qrels, train_queries, G, vectorizer, chunk_dir):
    qdict = pd.Series(train_queries['query'].values, index=train_queries['qid']).to_dict()
    cmap = train_qrels.copy()
    cmap['chunk'] = cmap['docid'].map(G['docid_to_chunk'])
    rows_all = []
    for cidx in tqdm(range(G['num_chunks']), desc='Train'):
        pairs = cmap[cmap['chunk'] == cidx][['qid', 'docid', 'label']]
        if len(pairs) == 0:
            continue
        with open(f'{chunk_dir}/chunk_{cidx}.pkl', 'rb') as fh:
            chunk = pickle.load(fh)
        rows_all.extend(_features_for_chunk(pairs, chunk, qdict, G, vectorizer, True))
        del chunk
        gc.collect()
    return pd.DataFrame(rows_all)


def build_test_features(objects, eval_queries, G, vectorizer, chunk_dir):
    qdict = pd.Series(eval_queries['query'].values, index=eval_queries['qid']).to_dict()
    oc = objects.copy()
    oc['chunk'] = oc['DocumentId'].map(G['docid_to_chunk'])
    oc = oc.rename(columns={'QueryId': 'qid', 'DocumentId': 'docid'})
    rows_all = []
    for cidx in tqdm(range(G['num_chunks']), desc='Test'):
        pairs = oc[oc['chunk'] == cidx][['qid', 'docid', 'ObjectId']]
        if len(pairs) == 0:
            continue
        with open(f'{chunk_dir}/chunk_{cidx}.pkl', 'rb') as fh:
            chunk = pickle.load(fh)
        rows_all.extend(_features_for_chunk(pairs, chunk, qdict, G, vectorizer, False))
        del chunk
        gc.collect()
    return pd.DataFrame(rows_all)


def train_model(train_feat, model_path):
    from catboost import CatBoostRanker, Pool
    from sklearn.model_selection import GroupShuffleSplit
    train_feat = train_feat.sort_values('qid', kind='mergesort').reset_index(drop=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tri, vai = next(gss.split(train_feat, groups=train_feat['qid']))
    tr = train_feat.iloc[tri].sort_values('qid', kind='mergesort').reset_index(drop=True)
    va = train_feat.iloc[vai].sort_values('qid', kind='mergesort').reset_index(drop=True)
    train_pool = Pool(data=tr[FEATURE_COLS], label=tr['label'], group_id=tr['qid'])
    valid_pool = Pool(data=va[FEATURE_COLS], label=va['label'], group_id=va['qid'])
    model = CatBoostRanker(
        iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=3,
        loss_function='YetiRank', eval_metric='NDCG:top=10',
        early_stopping_rounds=100, random_seed=42,
        task_type='GPU', devices='0', verbose=100,
    )
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save_model(model_path)
    return model, va


def validate_model(model, valid_subset):
    from catboost import Pool
    from sklearn.metrics import ndcg_score
    preds = model.predict(Pool(data=valid_subset[FEATURE_COLS], group_id=valid_subset['qid']))
    labels = valid_subset['label'].values
    qids = valid_subset['qid'].values
    ndcg = []
    for q in np.unique(qids):
        m = qids == q
        if m.sum() > 1:
            ndcg.append(ndcg_score([labels[m]], [preds[m]], k=10))
    return float(np.mean(ndcg))


def predict_and_submit(model, test_feat, base_path, submission_path):
    from catboost import Pool
    preds = model.predict(Pool(data=test_feat[FEATURE_COLS]))
    sub = pd.DataFrame({'ObjectId': test_feat['ObjectId'].values, 'Prediction': preds})
    sample = pd.read_csv(f'{base_path}sample_submission.csv')
    sub.columns = sample.columns.tolist()
    assert len(sub) == len(sample), f'{len(sub)} != {len(sample)}'
    sub.to_csv(submission_path, index=False)
    return sub


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base-path', default=BASE_PATH)
    p.add_argument('--work-dir', default=WORK_DIR)
    p.add_argument('--model-path', default=None)
    p.add_argument('--submission-path', default=SUBMISSION_PATH)
    p.add_argument('--train', action='store_true')
    p.add_argument('--predict', action='store_true')
    p.add_argument('--rebuild', action='store_true')
    args = p.parse_args()
    if not (args.train or args.predict):
        args.train = args.predict = True

    work = args.work_dir
    chunk_dir = os.path.join(work, 'chunks')
    model_path = args.model_path or os.path.join(work, 'catboost_model.cbm')
    os.makedirs(work, exist_ok=True)

    sf = load_small_files(args.base_path)
    needed = set(sf['train_qrels']['docid'].unique()) | set(sf['objects']['DocumentId'].unique())

    if args.rebuild or not os.path.exists(os.path.join(chunk_dir, 'globals.pkl')):
        print('Building chunks...')
        build_corpus_chunks(args.base_path, chunk_dir, needed)
    G = load_globals(chunk_dir)
    print(f"Chunks ready: {G['num_chunks']}, N={len(G['len_full'])}")

    tfidf_path = os.path.join(work, 'tfidf.pkl')
    if args.rebuild or not os.path.exists(tfidf_path):
        vec = fit_tfidf(chunk_dir, G['num_chunks'])
        with open(tfidf_path, 'wb') as fh:
            pickle.dump(vec, fh)
    else:
        with open(tfidf_path, 'rb') as fh:
            vec = pickle.load(fh)

    train_feat_path = os.path.join(work, 'train_feat.pkl')
    test_feat_path = os.path.join(work, 'test_feat.pkl')

    if args.train:
        if args.rebuild or not os.path.exists(train_feat_path):
            print('Building train features...')
            tf = build_train_features(sf['train_qrels'], sf['train_queries'], G, vec, chunk_dir)
            tf.to_pickle(train_feat_path)
        else:
            tf = pd.read_pickle(train_feat_path)
        print(f'Train: {len(tf)} rows')
        model, va = train_model(tf, model_path)
        print(f'Validation nDCG@10: {validate_model(model, va):.4f}')
    else:
        from catboost import CatBoostRanker
        model = CatBoostRanker()
        model.load_model(model_path)

    if args.predict:
        if args.rebuild or not os.path.exists(test_feat_path):
            print('Building test features...')
            te = build_test_features(sf['objects'], sf['eval_queries'], G, vec, chunk_dir)
            te.to_pickle(test_feat_path)
        else:
            te = pd.read_pickle(test_feat_path)
        print(f'Test: {len(te)} rows')
        sub = predict_and_submit(model, te, args.base_path, args.submission_path)
        print(f'Submission: {args.submission_path} ({len(sub)} rows)')


if __name__ == '__main__':
    main()
