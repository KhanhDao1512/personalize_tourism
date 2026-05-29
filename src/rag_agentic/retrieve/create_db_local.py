import os
import json
import time
from langchain_core.documents import Document
from langchain_chroma import Chroma

os.environ["CHROMA_TELEMETRY_DISABLED"] = "1"

DATA_PATH   = "src/rag_agentic/chatbot_tourism/data/vietnamese_vqa_dataset.json"
PERSIST_DIR = "./chroma_db"
COLLECTION  = "vietnam_culture_tourism"

# ==========================================
# CHỌN EMBEDDING MODE
# "local"  → HuggingFace multilingual-e5-base (nhanh, miễn phí, offline)
# "google" → Gemini embedding-001 (chất lượng cao hơn, cần API key)
# ==========================================
EMBEDDING_MODE = "local"   # ← Đổi thành "google" khi muốn dùng Google API

# Cấu hình riêng cho từng mode
if EMBEDDING_MODE == "google":
    os.environ["GOOGLE_API_KEY"] = "AIzaSyAhxXpzp33Sw6g0XFT6ZpJJxt8XM9Wa4hE"
    BATCH_SIZE = 20
    SLEEP_SEC  = 5
else:
    BATCH_SIZE = 100   # Local không bị rate limit → batch lớn hơn
    SLEEP_SEC  = 0


# ==========================================
# KHỞI TẠO EMBEDDING
# ==========================================
def get_embeddings():
    if EMBEDDING_MODE == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        print("🌐 Dùng Google Gemini Embedding (gemini-embedding-001)")
        return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    else:
        from langchain_huggingface import HuggingFaceEmbeddings
        print("💻 Dùng HuggingFace Local Embedding (multilingual-e5-base)")
        print("   Lần đầu sẽ tải model ~500MB, các lần sau dùng cache...")
        return HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-base",
            model_kwargs={"device": "cpu"},   # Đổi thành "cuda" nếu có GPU
            encode_kwargs={"normalize_embeddings": True},
        )


# ==========================================
# BƯỚC 1: ĐỌC & XỬ LÝ DỮ LIỆU
# ==========================================
def load_and_process_data(file_path: str) -> list[Document]:
    print(f"\n📂 Đang đọc dữ liệu từ: {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        data = [data]

    docs = []
    for item in data:
        keyword  = item.get("keyword", "")
        category = item.get("category", "")

        cultural_ctx = item.get("cultural_context", {})
        history      = cultural_ctx.get("historical_context", "")
        significance = cultural_ctx.get("regional_significance", "")

        for q_obj in item.get("questions", []):
            question    = q_obj.get("question", "")
            answer      = q_obj.get("answer", "")
            explanation = q_obj.get("detailed_explanation", "")
            difficulty  = q_obj.get("difficulty", "normal")

            if not question or not answer:
                continue

            # Thêm prefix "passage:" theo chuẩn của multilingual-e5
            prefix = "passage: " if EMBEDDING_MODE == "local" else ""

            page_content = f"""{prefix}Từ khóa: {keyword}
Thể loại: {category}
Bối cảnh văn hóa - lịch sử: {history} {significance}
Câu hỏi: {question}
Câu trả lời: {answer}
Giải thích chi tiết: {explanation}"""

            metadata = {
                "keyword":        keyword,
                "category":       category,
                "difficulty":     difficulty,
                "embedding_mode": EMBEDDING_MODE,
            }

            docs.append(Document(page_content=page_content, metadata=metadata))

    print(f"✅ Bóc tách thành công {len(docs)} chunks từ {len(data)} mục.")
    return docs


# ==========================================
# BƯỚC 2: NẠP VÀO CHROMADB THEO BATCH
# ==========================================
def build_vectorstore(documents: list[Document], embeddings) -> Chroma:
    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION,
    )

    # Kiểm tra DB đã có dữ liệu chưa
    existing_count = len(vectorstore.get()["documents"])
    if existing_count > 0:
        print(f"\n⚠️  DB đã có {existing_count} documents.")
        answer = input("Nạp thêm (a) hay xóa sạch nạp lại (r)? [a/r]: ").strip().lower()
        if answer == "r":
            print("🗑️  Đang xóa collection cũ...")
            vectorstore.delete_collection()
            vectorstore = Chroma(
                persist_directory=PERSIST_DIR,
                embedding_function=embeddings,
                collection_name=COLLECTION,
            )
            print("✅ Đã xóa xong.")
        else:
            print("➕ Sẽ nạp thêm vào DB hiện tại.")

    total = len(documents)
    mode_info = f"batch={BATCH_SIZE}, sleep={SLEEP_SEC}s" if SLEEP_SEC > 0 else f"batch={BATCH_SIZE}, no sleep"
    print(f"\n🚀 Bắt đầu embed & nạp {total} documents ({mode_info})...")

    for i in range(0, total, BATCH_SIZE):
        batch = documents[i : i + BATCH_SIZE]
        try:
            vectorstore.add_documents(batch)
            print(f"   [{i + len(batch):>5}/{total}] ✅ Nạp xong batch")
        except Exception as e:
            print(f"   [{i + len(batch):>5}/{total}] ❌ Lỗi: {e}")
            wait = 15 if EMBEDDING_MODE == "google" else 3
            print(f"   Đợi {wait} giây rồi thử lại...")
            time.sleep(wait)
            vectorstore.add_documents(batch)

        if SLEEP_SEC > 0 and i + BATCH_SIZE < total:
            time.sleep(SLEEP_SEC)

    return vectorstore


# ==========================================
# BƯỚC 3: KIỂM TRA KẾT QUẢ
# ==========================================
def verify_vectorstore(vectorstore: Chroma) -> int:
    print("\n🔍 Kiểm tra DB sau khi nạp...")
    all_data = vectorstore.get()
    count = len(all_data["documents"])
    print(f"   Tổng số documents: {count}")

    if count > 0:
        print(f"   Metadata mẫu  : {all_data['metadatas'][0]}")
        print(f"   Nội dung mẫu  : {all_data['documents'][0][:300]}")

    return count


# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    print("=" * 55)
    print("🚀 BẮT ĐẦU QUÁ TRÌNH TẠO VECTORSTORE DATABASE")
    print(f"   Mode: {EMBEDDING_MODE.upper()}")
    print("=" * 55)

    documents  = load_and_process_data(DATA_PATH)
    embeddings = get_embeddings()
    vectorstore = build_vectorstore(documents, embeddings)
    count = verify_vectorstore(vectorstore)

    print("\n" + "=" * 55)
    if count > 0:
        print(f"✅ HOÀN THÀNH! DB có {count} documents.")
        print(f"   Embedding mode : {EMBEDDING_MODE}")
        print(f"   Lưu tại        : {PERSIST_DIR}")
        print(f"\n⚠️  Lưu ý: retrieve.py phải dùng cùng embedding mode '{EMBEDDING_MODE}'")
    else:
        print("❌ DB vẫn trống — kiểm tra lại lỗi ở trên.")
    print("=" * 55)