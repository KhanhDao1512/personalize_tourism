import os
from typing import List
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# Cấu hình API Key (Thay bằng key thật của bạn)
os.environ["GOOGLE_API_KEY"] = "YOUR_GEMINI_API_KEY"

# Khởi tạo Mô hình LLM (Dùng temperature=0 để câu trả lời chính xác, không bay bổng)
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)

# Khởi tạo VectorStore (Như bạn đã làm)
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
vectorstore = Chroma(
    persist_directory="./chroma_db", 
    embedding_function=embeddings,
    collection_name="vietnam_culture_tourism"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Cấu trúc State
class GraphState(TypedDict):
    question: str
    documents: List[Document]
    
# ==========================================
# HÀM 1: RETRIEVE (Giữ nguyên logic cơ bản)
# ==========================================
def retrieve(state: GraphState):
    print("\n--- [NODE] TRUY XUẤT TÀI LIỆU (RETRIEVE) ---")
    question = state["question"]
    
    documents = retriever.invoke(question)
    print(f"-> Tìm thấy {len(documents)} tài liệu liên quan.")
    
    return {"documents": documents, "question": question}


# ==========================================
# HÀM 2: GRADE DOCUMENTS (Nâng cấp với Pydantic & JsonOutputParser)
# ==========================================
# Định nghĩa cấu trúc JSON mà LLM BẮT BUỘC phải trả về
class GradeDoc(BaseModel):
    relevance: str = Field(description="Chỉ trả lời 'yes' nếu tài liệu có chứa thông tin trả lời câu hỏi, ngược lại trả lời 'no'")

def grade_documents(state: GraphState):
    print("\n--- [NODE] ĐÁNH GIÁ TÀI LIỆU (GRADE DOCUMENTS) ---")
    question = state["question"]
    documents = state["documents"]
    
    # Thiết lập Parser ép kiểu JSON
    parser = JsonOutputParser(pydantic_object=GradeDoc)
    
    # Khởi tạo Prompt (có chứa format_instructions hướng dẫn LLM trả về JSON)
    prompt = PromptTemplate(
        template="""Bạn là người chấm điểm mức độ liên quan của tài liệu so với câu hỏi của người dùng.
        \n{format_instructions}
        \nTài liệu đang xét: {document}
        \nCâu hỏi của người dùng: {question}""",
        input_variables=["document", "question"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    
    # Tạo chuỗi xử lý (Chain) bằng LCEL chuẩn LangChain
    grading_chain = prompt | llm | parser
    
    filtered_docs = []
    
    for doc in documents:
        content = doc.page_content
        # Chạy chain để lấy kết quả dạng JSON dict
        result = grading_chain.invoke({"document": content, "question": question})
        score = result['relevance'] # Lúc này result chắc chắn là dict: {'relevance': 'yes'/'no'}
        
        if score == "yes":
            print(f"-> [GIỮ LẠI]: {content[:50]}...")
            filtered_docs.append(doc)
        else:
            print(f"-> [LOẠI BỎ]: {content[:50]}...")
            
    return {"documents": filtered_docs, "question": question}


# ==========================================
# HÀM 3: TRANSFORM QUERY (Nâng cấp với StrOutputParser)
# ==========================================
def transform_query(state: GraphState):
    print("\n--- [NODE] TÁI TẠO CÂU HỎI (TRANSFORM QUERY) ---")
    question = state["question"]
    documents = state["documents"]
    
    # Prompt yêu cầu viết lại câu hỏi
    prompt = PromptTemplate(
        template="""Bạn là một chuyên gia tạo truy vấn tối ưu cho hệ thống RAG về du lịch Việt Nam.
        Hãy phân tích câu hỏi sau và viết lại nó sao cho rõ ràng hơn, sửa lỗi chính tả nếu có, và bổ sung các từ khóa trọng tâm để việc tìm kiếm trong Vector Database chính xác nhất.
        Chỉ trả về nội dung câu hỏi mới, không giải thích gì thêm.
        \nCâu hỏi gốc: {question}
        \nCâu hỏi tối ưu:""",
        input_variables=["question"],
    )
    
    # Tạo chuỗi xử lý và ép kết quả trả về dạng chuỗi thuần túy (String)
    transform_chain = prompt | llm | StrOutputParser()
    
    # Gọi LLM
    better_question = transform_chain.invoke({"question": question})
    
    print(f"-> Câu hỏi cũ: {question}")
    print(f"-> Câu hỏi mới: {better_question}")
    
    return {"documents": documents, "question": better_question}