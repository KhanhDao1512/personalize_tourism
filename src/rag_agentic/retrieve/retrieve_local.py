import os
from typing import List
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

os.environ["CHROMA_TELEMETRY_DISABLED"] = "1"
os.environ["GOOGLE_API_KEY"] = "AIzaSyAhxXpzp33Sw6g0XFT6ZpJJxt8XM9Wa4hE"

# ==========================================
# ⚠️ PHẢI KHỚP VỚI EMBEDDING_MODE TRONG create_db.py
# "local"  → HuggingFace multilingual-e5-base
# "google" → Gemini embedding-001
# ==========================================
EMBEDDING_MODE = "local"

PERSIST_DIR = "../chroma_db"
COLLECTION  = "vietnam_culture_tourism"


# ==========================================
# KHỞI TẠO EMBEDDING (giống hệt create_db.py)
# ==========================================
def get_embeddings():
    if EMBEDDING_MODE == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        print("🌐 Embedding: Google Gemini (gemini-embedding-001)")
        return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    else:
        from langchain_huggingface import HuggingFaceEmbeddings
        print("💻 Embedding: HuggingFace local (multilingual-e5-base)")
        return HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-base",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


def format_query(query: str) -> str:
    """Thêm prefix chuẩn cho e5 khi dùng local embedding."""
    if EMBEDDING_MODE == "local":
        return f"query: {query}"   # e5 dùng "query:" cho search, "passage:" cho docs
    return query


# ==========================================
# KHỞI TẠO LLM & VECTORSTORE
# ==========================================
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

embeddings  = get_embeddings()
vectorstore = Chroma(
    persist_directory=PERSIST_DIR,
    embedding_function=embeddings,
    collection_name=COLLECTION,
)


# ==========================================
# CẤU TRÚC STATE CHO LANGGRAPH
# ==========================================
class GraphState(TypedDict):
    question: str
    documents: List[Document]


# ==========================================
# HÀM 1: RETRIEVE
# ==========================================
def retrieve(state: GraphState):
    """Node LangGraph: nhận state, trả về state với documents đã tìm được."""
    print("\n--- [NODE] TRUY XUẤT TÀI LIỆU (RETRIEVE) ---")
    question = format_query(state["question"])

    docs = vectorstore.max_marginal_relevance_search(
        query=question,
        k=5,
        fetch_k=20,
    )

    print(f"-> Tìm thấy {len(docs)} tài liệu.")
    return {"documents": docs, "question": state["question"]}


def retrieve_raw(query: str, k: int = 5) -> List[Document]:
    """Hàm tiện ích: tìm kiếm trực tiếp, dùng để test độc lập."""
    return vectorstore.max_marginal_relevance_search(
        query=format_query(query),
        k=k,
        fetch_k=20,
    )


def show_results(query: str, k: int = 5) -> List[Document]:
    """In kết quả retrieve ra màn hình để debug."""
    docs = retrieve_raw(query, k)
    print("\n" + "=" * 60)
    print(f"Query: {query}")
    print(f"Tìm thấy {len(docs)} tài liệu")
    print("=" * 60)

    for i, doc in enumerate(docs, start=1):
        print(f"\n--- Document {i} ---")
        print(f"Metadata: {doc.metadata}")
        print(f"Nội dung:\n{doc.page_content[:500]}")
        print("-" * 40)

    return docs


# ==========================================
# HÀM 2: GRADE DOCUMENTS
# ==========================================
class GradeDoc(BaseModel):
    relevance: str = Field(
        description="Chỉ trả lời 'yes' nếu tài liệu có thông tin trả lời câu hỏi, ngược lại trả lời 'no'"
    )


def grade_documents(state: GraphState):
    """Node LangGraph: lọc các tài liệu không liên quan, giữ lại tài liệu hữu ích."""
    print("\n--- [NODE] ĐÁNH GIÁ TÀI LIỆU (GRADE DOCUMENTS) ---")
    question  = state["question"]
    documents = state["documents"]

    parser = JsonOutputParser(pydantic_object=GradeDoc)
    prompt = PromptTemplate(
        template="""Bạn là người chấm điểm mức độ liên quan của tài liệu so với câu hỏi của người dùng.
{format_instructions}

Tài liệu đang xét:
{document}

Câu hỏi của người dùng: {question}""",
        input_variables=["document", "question"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    grading_chain = prompt | llm | parser

    filtered_docs = []
    for doc in documents:
        content = doc.page_content
        result  = grading_chain.invoke({"document": content, "question": question})
        score   = result.get("relevance", "no")

        if score == "yes":
            print(f"-> [GIỮ LẠI]: {content[:80]}...")
            filtered_docs.append(doc)
        else:
            print(f"-> [LOẠI BỎ]: {content[:80]}...")

    print(f"-> Còn lại {len(filtered_docs)}/{len(documents)} tài liệu sau khi lọc.")
    return {"documents": filtered_docs, "question": question}


# ==========================================
# HÀM 3: TRANSFORM QUERY
# ==========================================
def transform_query(state: GraphState):
    """Node LangGraph: viết lại câu hỏi rõ hơn để cải thiện kết quả tìm kiếm."""
    print("\n--- [NODE] TÁI TẠO CÂU HỎI (TRANSFORM QUERY) ---")
    question  = state["question"]
    documents = state["documents"]

    prompt = PromptTemplate(
        template="""Bạn là chuyên gia tối ưu truy vấn cho hệ thống RAG về du lịch và văn hóa Việt Nam.
Hãy viết lại câu hỏi sau: sửa lỗi chính tả nếu có, bổ sung từ khóa trọng tâm, làm rõ ý hơn.
Chỉ trả về nội dung câu hỏi mới, không giải thích thêm.

Câu hỏi gốc: {question}
Câu hỏi tối ưu:""",
        input_variables=["question"],
    )

    transform_chain  = prompt | llm | StrOutputParser()
    better_question  = transform_chain.invoke({"question": question})

    print(f"-> Câu hỏi cũ : {question}")
    print(f"-> Câu hỏi mới: {better_question}")
    return {"documents": documents, "question": better_question}


# ==========================================
# HÀM 4: GENERATE
# ==========================================
def generate(state: GraphState):
    """Node LangGraph: sinh câu trả lời dựa trên tài liệu đã lọc."""
    print("\n--- [NODE] SINH CÂU TRẢ LỜI (GENERATE) ---")
    question  = state["question"]
    documents = state["documents"]

    if not documents:
        print("-> Không có tài liệu nào để trả lời.")
        answer = "Xin lỗi, tôi không tìm thấy thông tin liên quan trong cơ sở dữ liệu."
    else:
        context = "\n\n".join([doc.page_content for doc in documents])
        prompt  = PromptTemplate(
            template="""Bạn là một hướng dẫn viên du lịch ảo am hiểu văn hóa Việt Nam.
Hãy dựa CHỈ VÀO các thông tin được cung cấp dưới đây để trả lời câu hỏi.
Nếu thông tin không đủ, hãy nói rõ điều đó.

THÔNG TIN:
{context}

CÂU HỎI: {question}

CÂU TRẢ LỜI:""",
            input_variables=["context", "question"],
        )

        rag_chain = prompt | llm | StrOutputParser()
        answer    = rag_chain.invoke({"context": context, "question": question})

    print("\n" + "=" * 50)
    print("🤖 AI TRẢ LỜI:")
    print("=" * 50)
    print(answer)
    print("=" * 50)
    return {"documents": documents, "question": question, "answer": answer}


# ==========================================
# KIỂM TRA DB & CHẠY THỬ
# ==========================================
if __name__ == "__main__":
    cau_hoi_test = "bánh chưng là gì?"

    # BƯỚC 0: Kiểm tra DB
    print("\n🔍 KIỂM TRA VECTORSTORE...")
    print(f"   Embedding mode: {EMBEDDING_MODE}")
    all_data = vectorstore.get()
    total    = len(all_data["documents"])
    print(f"   Tổng số documents: {total}")

    if total == 0:
        print("⚠️  DB TRỐNG! Hãy chạy create_db.py trước.")
        exit()

    # Kiểm tra embedding mode có khớp không
    sample_meta = all_data["metadatas"][0] if all_data["metadatas"] else {}
    db_mode     = sample_meta.get("embedding_mode", "unknown")
    if db_mode != EMBEDDING_MODE and db_mode != "unknown":
        print(f"\n❌ CẢNH BÁO: DB được tạo với mode '{db_mode}' nhưng đang dùng '{EMBEDDING_MODE}'!")
        print("   Kết quả retrieve sẽ sai. Hãy đổi EMBEDDING_MODE cho khớp hoặc tạo lại DB.")
        exit()

    print(f"✅ DB OK. Ví dụ:\n   {all_data['documents'][0][:200]}")

    # BƯỚC 1: Retrieve thô
    print("\n" + "=" * 60)
    print("📄 KẾT QUẢ RETRIEVE THÔ (chưa qua grade):")
    show_results(cau_hoi_test, k=3)

    # BƯỚC 2: Full flow
    print("\n" + "=" * 60)
    print("🚀 CHẠY FULL FLOW: retrieve → grade → generate")
    print("=" * 60)

    state: GraphState = {"question": cau_hoi_test, "documents": []}
    state = retrieve(state)
    state = grade_documents(state)

    if state["documents"]:
        generate(state)
    else:
        print("\n⚠️  Không có doc hữu ích → transform_query và thử lại...")
        state = transform_query(state)
        state = retrieve(state)
        state = grade_documents(state)
        generate(state)