"""两项任务共用的词袋基线，词表和逆文档频率只由训练集拟合。"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def make_tfidf(ngram_max=1, class_weight=None):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, ngram_max))),
        ("lr", LogisticRegression(class_weight=class_weight, random_state=42)),
    ])
