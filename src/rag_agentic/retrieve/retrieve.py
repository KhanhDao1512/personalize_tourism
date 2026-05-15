from typing import List
from typing_extensions import TypedDict
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
# from langchain_google_genai import ChatGoogleGenerativeAI # Import LLM cho bước sau

os.environ["GOOGLE_API_KEY"] = "KHÓA_API"

# 1. KHỞI TẠO CÁC CÔNG CỤ CƠ BẢN
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
vectorstore = Chroma(
    persist_directory="./chroma_db", 
    embedding_function=embeddings,
    collection_name="vietnam_culture_tourism"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash") # Mở comment khi dùng LLM thật

# 2. ĐỊNH NGHĨA STATE
class GraphState(TypedDict):
    question: str
    documents: List[Document] # Khai báo rõ đây là List của các object Document

# 3. ĐỊNH NGHĨA CÁC NODE (HÀM)
def retrieve(state: GraphState):
    print("---ĐANG TRUY XUẤT TỪ CHROMADB---")
    question = state["question"]
    
    documents = retriever.invoke(question)
    print(f"Tìm thấy {len(documents)} tài liệu liên quan cho câu hỏi: '{question}'")
    
    return {"documents": documents, "question": question}

def grade_documents(state: GraphState):
    print("---ĐANG ĐÁNH GIÁ TÀI LIỆU---")
    question = state["question"]
    documents = state["documents"]
    
    filtered_docs = []
    
    for doc in documents:
        # Lấy nội dung text từ object Document
        content = doc.page_content 
        
        # Phần code dùng LLM thật (tạm thời comment lại)
        # prompt = f"Tài liệu: {content}\nCâu hỏi: {question}\nTài liệu này có trả lời được câu hỏi không? Trả lời 'yes' hoặc 'no'."
        # score = llm.invoke(prompt).content.strip().lower()
        
        # Logic giả lập tạm thời để test luồng
        score = "yes" if "Huế" in content else "no" 
        
        if score == "yes":
            print(f"Tài liệu hữu ích: {content[:50]}...") # In ra 50 ký tự đầu của text
            filtered_docs.append(doc) # Vẫn giữ lại nguyên object Document
        else:
            print(f"Tài liệu bị loại bỏ: {content[:50]}...")
            
    return {"documents": filtered_docs, "question": question}

def transform_query(state: GraphState):
    print("---ĐANG TÁI TẠO CÂU HỎI---")
    question = state["question"]
    documents = state["documents"]
    
    # Code chạy LLM thật
    # prompt = f"Viết lại câu hỏi này cho rõ ràng hơn để tìm kiếm: {question}"
    # better_question = llm.invoke(prompt).content.strip()
    
    # Mock data
    better_question = "Món ăn đặc sản truyền thống của thành phố Huế là gì?"
    print(f"Câu hỏi cũ: {question} --> Câu mới: {better_question}")
    
    return {"documents": documents, "question": better_question}