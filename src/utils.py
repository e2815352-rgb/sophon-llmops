"""
utils - 文本清洗 / 分词 / 去停用词等通用工具

Author: 骆昊
Version: 0.0.1
"""
from functools import lru_cache
import html
import re
import sys

import jieba

from src.config import Config

# 纯标点 / 符号 token（不含任何中英文字母、数字、下划线），分词后直接丢弃
_SYMBOL_ONLY_RE = re.compile(r'[\W_]+')

# 需要归一为 ASCII 空格的 Unicode 空白 / 控制字符
#  (&nbsp;) 　(全角空格) ﻿(BOM/零宽空格) 及 C0 控制字符等
_WS_PAT = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f 　﻿]+')
_MULTI_SPACE_PAT = re.compile(r' +')


def _fullwidth_to_halfwidth(text: str) -> str:
    """把全角字符统一为半角：U+FF01~U+FF5E → ASCII，全角空格 → 空格。"""
    return ''.join(
        ' ' if code == 0x3000
        else chr(code - 0xFEE0) if 0xFF01 <= code <= 0xFF5E
        else ch
        for ch in text
        for code in (ord(ch),)
    )


def clean_text(text: str) -> str:
    """字符级清洗：还原 HTML 实体、删 U+FFFD、全角转半角、空白/控制符归一。"""
    if not isinstance(text, str):
        text = str(text)
    # 1. HTML 实体还原（&nbsp; &amp; &quot; ...）
    text = html.unescape(text)
    # 2. 丢弃数据采集时丢失字节产生的替换符（如「徐若�」）
    text = text.replace('�', '')
    # 3. 全角（标点 / 字母数字 / 空格）统一为半角
    text = _fullwidth_to_halfwidth(text)
    # 4. 各类空白与控制字符归一为单个 ASCII 空格
    text = _WS_PAT.sub(' ', text)
    text = _MULTI_SPACE_PAT.sub(' ', text)
    return text.strip()


@lru_cache(maxsize=None)
def load_stopwords() -> frozenset:
    """读取停用词表（utf-8 每行一词），并做同样的全角转半角 + 小写规范化。"""
    words = set()
    try:
        with open(Config.stopwords_file, encoding='utf-8') as file:
            for line in file:
                word = _fullwidth_to_halfwidth(line.strip()).lower()
                if word:
                    words.add(word)
    except FileNotFoundError:
        print(f'[utils] warning: stopwords file not found: {Config.stopwords_file}',
              file=sys.stderr)
    return frozenset(words)


def tokenize(text: str) -> str:
    """jieba 精确模式分词：过滤纯标点 token，剔除停用词，返回空格连接的分词文本。

    数字、英文词素（如 Macy's、OL、98）属于语义内容，予以保留。
    """
    stopwords = load_stopwords()
    kept = []
    for token in jieba.lcut(text):
        # 与停用词在同一规范空间比较：全角转半角 + 小写
        token = _fullwidth_to_halfwidth(token).lower()
        if not token:
            continue
        if _SYMBOL_ONLY_RE.fullmatch(token):
            continue
        if token in stopwords:
            continue
        kept.append(token)
    return ' '.join(kept)


def split_tokens(text: str) -> list:
    """把已分词（空格分隔）的文本拆成 token 列表。

    用于向量化器的 analyzer。定义在可导入模块的顶层，
    使 Pipeline 能随模型被 joblib 正常序列化与跨进程加载。
    """
    return text.split()


def preprocess_text(text: str) -> str:
    """预处理入口：清洗 → 分词去停用词。清洗后无有效词时返回空串（保留行位）。"""
    return tokenize(clean_text(text))
