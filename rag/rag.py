import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions
from config import DEEPSEEK_API_KEY,BASE_URL,MODEL_NAME,KNOWLEDGE_DIR,CHROMA_DB_PATH,COLLECTION_NAME,EMBED_MODEL,CHUNK_OVERLAP,CHUNK_SIZE,TOP_K,RAG_PROMPT_TEMPLATE

import os,re



# ============================
# 1. 文档加载与文本切分模块
# ============================

# 加载文档
def load_documents_from_dir(directory: Path) -> list:
    """
    从指定目录加载所有 .txt 和 .md 文件的内容
    返回: list of dict, 每个元素包含 {'content': str, 'source': str}
    """
    documents = []
    if not directory.exists():
        print(f"⚠️ 知识库目录不存在，已创建: {directory}")
        directory.mkdir(parents=True,exist_ok=True)
        return documents


#  .iterdir()方法:
#  枚举当前目录下的所有子目录
#  pathlib.path的方法，一般只用作路径

    for file_path in directory.iterdir():
        if file_path.suffix.lower in ['.txt','.md']:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                if content:
                    documents.append({'content': content, 'source': file_path.name})
                    print(f"✅ 已加载: {file_path.name}")
            except Exception as e:
                print(f"❌ 读取失败 {file_path.name}: {e}")
    return documents


# return
# documents[
#        {'content': content1, 'source': file_path.name},//例如：管理条例1,这里就是content
#        {'content': content2, 'source': file_path.name},
#        ...
# ]



def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    """
    将长文本按固定大小切分成块，块与块之间有重叠
    返回: list of str
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    
    return chunks

# return
# chunks[
#        "拆分的知识库中第一段文字",
#        "拆分的知识库中第二段文字",
#        ...
# ]



# ============================
# 2. 向量数据库操作模块
# ============================
def get_vector_collection():
    """
    初始化 ChromaDB 客户端，获取或创建 Collection
    """
    # 初始化嵌入函数（使用 DeepSeek Embedding）
    embed_fn = embedding_functions.OpenAIEmbeddingFunction(
        api_key=DEEPSEEK_API_KEY, 
        model_name=MODEL_NAME,
        api_base=BASE_URL
    )

    # 持久化客户端
    client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))

    # 获取或创建 Collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
    )

    return collection


def build_knowledge_base(force_rebuild: bool = False):
    """
    离线建库：加载文档 → 切分 → 向量化 → 存入 ChromaDB
    force_rebuild: 是否强制重建（清空已有数据）
    """
    collection = get_vector_collection()

    existing_count = collection.count()

    # 检查是否已有数据
    if existing_count > 0 and not force_rebuild:
        print(f"✅ 知识库已存在，共 {existing_count} 条向量记录，跳过建库")
        return collection

    # 如果强制重建，先清空
    if force_rebuild and existing_count > 0:
        print("🗑️ 正在清空旧知识库...")

        all_ids = collection.get()['ids']
        if all_ids:
            collection.delete(ids=all_ids)

    # 加载文档
    print(f"📂 正在加载知识库文档: {KNOWLEDGE_DIR}")
    docs = load_documents_from_dir(KNOWLEDGE_DIR)

    # 切分并入库 
    chunks_to_add = []
    for doc in docs:
        chunks = chunk_text(doc['content'])
        for i, chunk in enumerate(chunks):
            chunks_to_add.append({
                'content': chunk,
                'source': doc['source'],
                'chunk_index': i
            })

        print(f"📝 共切分为 {len(chunks_to_add)} 个文本块，正在向量化并存入数据库...")
        
        # 批量添加（每批 100 条）
        batch_size = 100
        for i in range(0, len(chunks_to_add), batch_size):
            batch = chunks_to_add[i:i+batch_size]
            ids = [f"doc_{i + j}" for j in range(len(batch))]
            documents = [item['content'] for item in batch]
            metadatas = [
                {"source": item['source'], "chunk_index": item['chunk_index']}
                for item in batch
            ]
            collection.add(
                documents=documents,
                ids=ids,
                metadatas=metadatas
            )
            print(f" ✅ 已存入 {i + len(batch)}/{len(chunks_to_add)} 条")
        
        print(f"🎉 知识库构建完成！共 {collection.count()} 条向量记录")
        return collection


# 返回值结构化展示
# collection[
#     {
#         documents=document1,
#         ids=id1,
#         metadatas=metadata1[  //source：分块内容源文件名，chunk_index：分块索引
#                               {"source": item['source'], "chunk_index": item['chunk_index']}, 
#                               {"source": item['source'], "chunk_index": item['chunk_index']}
#                   ]
#     },
#     {
#         documents=document2,
#         ids=id2,
#         metadatas=metadata2[
#                               {"source": item['source'], "chunk_index": item['chunk_index']}, 
#                               {"source": item['source'], "chunk_index": item['chunk_index']}
#                   ]
#     }
# ]
    
# ============================
# 3. 问答模块（检索 + 生成）
# ============================

def retrieve_context(collection, question: str, top_k: int = TOP_K) -> str:
    """
    检索最相关的文本片段
    返回: 拼接后的上下文字符串
    检索 + 召回
    """
    results = collection.query(
        query_texts = [question],
        n_results = top_k
    )

    if not results['documents'] or not results['documents'][0]:
        return ""
    
    # 提取检索到的文档内容
    retrieved_docs = results['documents'][0]
    # 附带相似度分数（便于调试）
    distances = results['distances'][0] if 'distances' in results else []

    # 构建上下文字符串
    context_parts = []
    for i,doc in enumerate(retrieved_docs):
        score = distances[i] if i < len(distances) else None
        score_info = f"(相似度{score:.4f})" if score is not None else ""
        context_parts.append(f"【片段 {i+1}】{doc}{score_info}")
    
    return "\n\n".join(context_parts)


def ask_rag(question: str, collection=None, top_k: int = TOP_K) -> str:
    """
    RAG 问答主函数
    """
    # 如果未传入 collection，自动初始化
    if collection is None:
        collection = get_vector_collection()
    
    # Step 1: 检索相关上下文
    context = retrieve_context(collection, question, top_k)

    if not context:
        return "📭 知识库为空或未找到相关内容，请先添加文档到 rag/knowledge/ 目录并执行建库。"
    
    # Step 2: 构造提示词（使用 config 中的模板）
    prompt = RAG_PROMPT_TEMPLATE.format(
        context = context,
        question = question
    )

    # Step 3: 调用大模型生成答案
    client = OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=BASE_URL
    )

    try:
        response = client.chat.completions.create(
            model= MODEL_NAME,
            messages=[
                {"role": "system", "content": "你是一个专业的知识助手，严格基于提供的参考资料回答用户问题。"},
                {"role": "user", "content": prompt}
            ],
            temperature = 0.1,  # 低温度，减少幻觉
            max_tokens = 2048,
        )
        answer = response.choices[0].message.content
        return answer
    except Exception as e:
        return f"❌ 调用大模型失败: {e}"


# ============================
# 4. 交互式 CLI（命令行界面）
# ============================

def interactive_chat():
    """
    交互式问答循环
    """
    print("=" * 60)
    print("🤖 RAG 智能问答系统")
    print(f"📂 知识库目录: {KNOWLEDGE_DIR}")
    print(f"💾 向量数据库: {CHROMA_DB_PATH}")
    print("=" * 60)

    # 检查是否需要建库
    collection = get_vector_collection()
    if collection.count() == 0:
        print("\n⚠️ 知识库为空，正在自动建库...")
        build_knowledge_base()
        collection = get_vector_collection()
    else:
        print(f"\n✅ 知识库已加载，共 {collection.count()} 条向量记录")

    print("\n💬 输入问题开始提问，输入 'exit' 退出，输入 'rebuild' 重建知识库")
    print("-" * 60)

    while True:
        try:
            question = input("\n🧑 你: ").strip()
            if not question:
                continue

            if question.lower() == 'exit':
                print("👋 再见！")
                break

            if question.lower() == 'rebuild':
                build_knowledge_base(force_rebuild=True)
                collection = get_vector_collection()
                continue

            # 调用 RAG 问答
            answer = ask_rag(question, collection)
            print(f"\n🤖 AI: {answer}")

        except KeyboardInterrupt:
            print("\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 发生错误: {e}")


# ============================
# 5. 主入口
# ============================

def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description="RAG 知识库问答系统")
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="仅执行建库，不启动交互问答"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重建知识库（清空旧数据）"
    )
    parser.add_argument(
        "-q", "--query",
        type=str,
        help="单次查询模式，直接提问并退出"
    )

    args = parser.parse_args()

    # 强制重建
    if args.force:
        build_knowledge_base(force_rebuild=True)
        if args.build_only:
            return
        
    # 仅建库
    if args.build_only:
        build_knowledge_base()
        return
    
    # 单次查询
    if args.query:
        collection = get_vector_collection()
        if collection.count() == 0:
            print("⚠️ 知识库为空，请先执行建库")
            return
        answer = ask_rag(args.query, collection)
        print(answer)
        return
    
    # 默认：交互模式
    interactive_chat()

if __name__ == "__main__":
    main()
    












