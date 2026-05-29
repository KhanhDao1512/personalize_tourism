import os
import json
import time
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

os.environ["GOOGLE_API_KEY"] = "AIzaSyAhxXpzp33Sw6g0XFT6ZpJJxt8XM9Wa4hE"
os.environ["CHROMA_TELEMETRY_DISABLED"] = "1"

DATA_PATH   = "src/rag_agentic/chatbot_tourism/data/vietnamese_vqa_dataset.json"
PERSIST_DIR = "./chroma_db"
COLLECTION  = "vietnam_culture_tourism"
BATCH_SIZE  = 20   # số doc mỗi lần gọi API
SLEEP_SEC   = 5    # giây nghỉ giữa các batch (tránh lỗi 429)


# ==========================================
# BƯỚC 1: ĐỌC & XỬ LÝ DỮ LIỆU
# ==========================================
def load_and_process_data(file_path: str) -> list[Document]:
    print(f"\n📂 Đang đọc dữ liệu từ: {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Nếu file chứa 1 object thay vì list thì bọc vào list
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

            # Bỏ qua nếu câu hỏi hoặc câu trả lời rỗng
            if not question or not answer:
                continue

            page_content = f"""Từ khóa: {keyword}
Thể loại: {category}
Bối cảnh văn hóa - lịch sử: {history} {significance}
Câu hỏi: {question}
Câu trả lời: {answer}
Giải thích chi tiết: {explanation}"""

            metadata = {
                "keyword":    keyword,
                "category":   category,
                "difficulty": difficulty,
            }

            docs.append(Document(page_content=page_content, metadata=metadata))

    print(f"✅ Bóc tách thành công {len(docs)} chunks từ {len(data)} mục.")
    return docs


# ==========================================
# BƯỚC 2: NẠP VÀO CHROMADB THEO BATCH
# ==========================================
def build_vectorstore(documents: list[Document], reset: bool = False):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION,
    )

    # Kiểm tra DB đã có dữ liệu chưa
    existing = vectorstore.get()
    existing_count = len(existing["documents"])

    if existing_count > 0 and not reset:
        print(f"\n⚠️  DB đã có {existing_count} documents.")
        answer = input("Bạn muốn nạp thêm (a) hay xóa sạch và nạp lại (r)? [a/r]: ").strip().lower()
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

    # Nạp theo batch
    total = len(documents)
    print(f"\n🚀 Bắt đầu embed & nạp {total} documents (batch={BATCH_SIZE})...")

    for i in range(0, total, BATCH_SIZE):
        batch = documents[i : i + BATCH_SIZE]
        try:
            vectorstore.add_documents(batch)
            print(f"   [{i + len(batch):>5}/{total}] ✅ Nạp xong batch")
        except Exception as e:
            print(f"   [{i + len(batch):>5}/{total}] ❌ Lỗi: {e}")
            print("   Đợi 15 giây rồi thử lại...")
            time.sleep(15)
            vectorstore.add_documents(batch)  # retry 1 lần

        if i + BATCH_SIZE < total:
            time.sleep(SLEEP_SEC)

    return vectorstore


# ==========================================
# BƯỚC 3: KIỂM TRA KẾT QUẢ
# ==========================================
def verify_vectorstore(vectorstore: Chroma):
    print("\n🔍 Kiểm tra DB sau khi nạp...")
    all_data = vectorstore.get()
    count = len(all_data["documents"])
    print(f"   Tổng số documents trong DB: {count}")

    if count > 0:
        print(f"\n   Ví dụ document đầu tiên:")
        print(f"   Metadata : {all_data['metadatas'][0]}")
        print(f"   Nội dung : {all_data['documents'][0][:300]}")

    return count


# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    print("=" * 55)
    print("🚀 BẮT ĐẦU QUÁ TRÌNH TẠO VECTORSTORE DATABASE")
    print("=" * 55)

    # 1. Đọc dữ liệu
    documents = load_and_process_data(DATA_PATH)

    # 2. Nạp vào ChromaDB
    vectorstore = build_vectorstore(documents)

    # 3. Xác nhận kết quả
    count = verify_vectorstore(vectorstore)

    print("\n" + "=" * 55)
    if count > 0:
        print(f"✅ HOÀN THÀNH! DB tại '{PERSIST_DIR}' có {count} documents.")
        print(f"   Collection: {COLLECTION}")
    else:
        print("❌ Có vấn đề — DB vẫn trống sau khi nạp. Kiểm tra lại lỗi ở trên.")
    print("=" * 55)