# ==============================================================
# 1. IMPORTS
# ==============================================================

import json
import random
import re
import unicodedata

from collections import defaultdict, Counter
from typing import List, Dict
import torch
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# ==============================================================
# 2. CONFIG
# ==============================================================

DATA_PATH = "data/vietnamese_vqa_dataset.json"

PERSIST_DIR = "./chroma_db"

EMBED_MODEL = "intfloat/multilingual-e5-base"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# mỗi keyword lấy k image
SAMPLES_PER_KEYWORD = 5

# mỗi sample lấy tối đa k QA
QA_PER_SAMPLE = 3

# retrieval
TOP_K = 5

# reproducibility
SEED = 42

random.seed(SEED)


# ==============================================================
# 3. NORMALIZATION
# ==============================================================

"""
NORMALIZATION STRATEGY
----------------------

Dataset có vấn đề:

- keyword không dấu:
    banh chung tet

- question/explanation có dấu:
    bánh chưng tết

- đôi lúc có English:
    dragon dance

=> cần normalize để:

1. BM25 match tốt hơn
2. deduplicate tốt hơn
3. group keyword tốt hơn
4. query không dấu vẫn retrieval được
"""

def normalize_text(text: str) -> str:

    if not text:
        return ""

    # lowercase
    text = text.lower().strip()

    # unicode normalize
    text = unicodedata.normalize("NFC", text)

    # remove accents
    text = ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )

    # remove special chars
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # collapse spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==============================================================
# 4. LOAD DATASET
# ==============================================================

def load_dataset(path: str):

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"[loaded] {len(data)} samples")

    return data


# ==============================================================
# 5. GROUP BY KEYWORD
# ==============================================================

"""
IMPORTANT:
----------

Không sample first 100/category nữa.

Vì dataset dạng:

category
    -> keyword
        -> nhiều image gần giống nhau

=> phải balance theo keyword.
"""

def group_by_keyword(data):

    keyword_groups = defaultdict(list)

    for sample in data:

        category = sample.get("category", "")

        raw_keyword = sample.get("keyword", "")

        normalized_keyword = normalize_text(raw_keyword)

        key = (category, normalized_keyword)

        keyword_groups[key].append(sample)

    print(f"[keywords] {len(keyword_groups)} unique keywords")

    return keyword_groups


# ==============================================================
# 6. BALANCED KEYWORD SAMPLING
# ==============================================================

def balanced_sampling(
    keyword_groups,
    samples_per_keyword=5
):

    final_samples = []

    for key, samples in keyword_groups.items():

        random.shuffle(samples)

        chosen = samples[:samples_per_keyword]

        final_samples.extend(chosen)

    print(f"[balanced] {len(final_samples)} samples")

    return final_samples


# ==============================================================
# 7. PICK BEST QA
# ==============================================================

"""
Tại sao không lấy hết QA?

Vì:

- nhiều QA redundant
- retrieval noise tăng
- index phình to

Nhưng chỉ lấy 1 QA/sample thì quá ít semantic coverage.

=> sweet spot:
    2-3 QA/sample
"""

DIFF_RANK = {
    "hard": 0,
    "medium": 1,
    "easy": 2
}

TYPE_RANK = {
    "analysis": 0,
    "cultural": 1,
    "comparison": 2,
    "description": 3,
    "identification": 4
}


def pick_best_qa(questions, k=3):

    def score(q):

        return (
            DIFF_RANK.get(q.get("difficulty", "easy"), 2),
            TYPE_RANK.get(q.get("question_type", ""), 4)
        )

    questions = sorted(questions, key=score)

    results = []

    seen = set()

    for q in questions:

        question = q.get("question", "")

        norm_q = normalize_text(question)

        if norm_q in seen:
            continue

        seen.add(norm_q)

        results.append(q)

        if len(results) >= k:
            break

    return results


# ==============================================================
# 8. CHUNKING
# ==============================================================

"""
DESIGN:
-------

1 QA = 1 chunk

Chunk rất simple:

- keyword
- normalized keyword
- category
- question
- answer
- explanation

Không dùng:
    - image_analysis
    - cultural_context

vì mostly redundant.
"""

def build_chunks(samples, qa_per_sample=3):

    docs = []

    dedup = set()

    for sample in samples:

        raw_keyword = sample.get("keyword", "")

        normalized_keyword = normalize_text(raw_keyword)

        category = sample.get("category", "")

        image_id = sample.get("image_id", "")

        questions = sample.get("questions", [])

        selected_qa = pick_best_qa(
            questions,
            k=qa_per_sample
        )

        for q in selected_qa:

            question = q.get("question", "")
            answer = q.get("answer", "")
            explanation = q.get("detailed_explanation", "")

            # deduplicate
            dedup_key = (
                normalized_keyword,
                normalize_text(question)
            )

            if dedup_key in dedup:
                continue

            dedup.add(dedup_key)

            chunk = f"""
Keyword: {raw_keyword}

Normalized keyword: {normalized_keyword}

Category: {category}

Question:
{question}

Answer:
{answer}

Explanation:
{explanation}
"""

            metadata = {
                "image_id": image_id,
                "category": category,
                "keyword": raw_keyword,
                "normalized_keyword": normalized_keyword,
                "question_type": q.get("question_type", ""),
                "difficulty": q.get("difficulty", "")
            }

            docs.append(
                Document(
                    page_content=chunk.strip(),
                    metadata=metadata
                )
            )

    print(f"[chunks] {len(docs)} chunks")

    return docs


# ==============================================================
# 9. EMBEDDING
# ==============================================================

# Khởi tạo mô hình nhúng của Google (Cực nhẹ, chạy trên mây)
def get_embedding_model():
    return GoogleGenerativeAIEmbeddings(model="models/embedding-001")


# ==============================================================
# 10. BUILD VECTORSTORE
# ==============================================================

def build_vectorstore(docs):
    print("--- ĐANG NẠP DỮ LIỆU VÀO CHROMADB BẰNG GOOGLE API ---")
    embedding = get_embedding_model()
    
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embedding,
        persist_directory="./chroma_db",
        collection_name="vietnam_culture_tourism" # ĐẶT TÊN CHO KHỚP VỚI CODE CỦA BẠN
    )
    print(f"[saved] ./chroma_db")
    return vectorstore


# ==============================================================
# 11. LOAD VECTORSTORE
# ==============================================================

# def load_vectorstore():

#     embedding = E5Embedding(device=DEVICE)

#     vectorstore = Chroma(

#         persist_directory=PERSIST_DIR,

#         embedding_function=embedding
#     )

#     return vectorstore


# ==============================================================
# 12. RETRIEVAL
# ==============================================================

def search(vectorstore, query, k=5):

    docs = vectorstore.similarity_search(
        query,
        k=k
    )

    print("\n" + "="*60)
    print("QUERY")
    print("="*60)

    print(query)

    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)

    for i, doc in enumerate(docs):

        print(f"\n[{i+1}]")
        print(doc.metadata)

        print()

        print(doc.page_content[:700])

        print("-" * 60)

    return docs


# ==============================================================
# 13. DEBUG KEYWORDS
# ==============================================================

def debug_keywords(data):

    counter = Counter()

    for s in data:

        kw = normalize_text(
            s.get("keyword", "")
        )

        counter[kw] += 1

    print(f"\nTOTAL KEYWORDS: {len(counter)}\n")

    for k, v in counter.most_common(100):

        print(f"{k:40s} {v}")


# ==============================================================
# 14. MAIN
# ==============================================================

if __name__ == "__main__":

    # ----------------------------------------------------------
    # LOAD
    # ----------------------------------------------------------

    data = load_dataset(DATA_PATH)

    # ----------------------------------------------------------
    # DEBUG KEYWORDS
    # ----------------------------------------------------------

    debug_keywords(data)

    # ----------------------------------------------------------
    # GROUP
    # ----------------------------------------------------------

    keyword_groups = group_by_keyword(data)

    # ----------------------------------------------------------
    # BALANCED SAMPLING
    # ----------------------------------------------------------

    samples = balanced_sampling(
        keyword_groups,
        samples_per_keyword=SAMPLES_PER_KEYWORD
    )

    # ----------------------------------------------------------
    # BUILD CHUNKS
    # ----------------------------------------------------------

    docs = build_chunks(
        samples,
        qa_per_sample=QA_PER_SAMPLE
    )

    # ----------------------------------------------------------
    # BUILD VECTORSTORE
    # ----------------------------------------------------------

    vectorstore = build_vectorstore(docs)

    # ----------------------------------------------------------
    # TEST
    # ----------------------------------------------------------

    TEST_QUERIES = [

        "ý nghĩa văn hóa của bánh chưng",

        "võ cổ truyền bình định",

        "áo dài truyền thống",

        "đàn bầu là gì",

        "gốm sứ bát tràng",

        "múa rối nước",

        "xích lô việt nam"
    ]

    for q in TEST_QUERIES:

        search(
            vectorstore,
            q,
            k=TOP_K
        )
