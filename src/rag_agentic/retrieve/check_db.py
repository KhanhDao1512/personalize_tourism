import chromadb

print("--- ĐANG MỞ KHÓA DATABASE ---")
# 1. Kết nối thẳng vào thư mục DB 
client = chromadb.PersistentClient(path="./chroma_db")

# 2. xem đặt tên Collection là gì
collections = client.list_collections()
print(f"Tìm thấy {len(collections)} collection.")

for col in collections:
    print(f"-> TÊN COLLECTION LÀ: '{col.name}'")

# 3. 'Lén' xem nội dung đã nạp mà không cần mô hình Embedding
if collections:
    first_collection_name = collections[0].name
    collection = client.get_collection(name=first_collection_name)
    
    # Lấy thử 2 đoạn văn bản đầu tiên
    data = collection.get(limit=2)
    print("\n--- DỮ LIỆU BÊN TRONG ---")
    print("Nội dung (Documents):", data['documents'])
    print("Siêu dữ liệu (Metadatas):", data['metadatas'])