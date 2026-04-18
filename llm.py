import ollama
import chromadb
import os
import chardet
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import hashlib
from typing import List, Dict
from pypdf import PdfReader
from docx import Document
import pandas as pd
from tqdm import tqdm
import gc
import threading
from queue import Queue
from datetime import datetime

# ===================== 配置 =====================
OLLAMA_MODEL = "qwen2.5:latest"
VECTOR_DB_DIR = r"D:\llm_data\llm_local_db"
LOG_FILE = r"D:\llm_data\file_process_log.json"
META_FILE = r"D:\llm_data\parsed_files_meta.json"
LLM_LOG_PATH = r"D:\llm_data\llm.log"
DATA_ROOT = r"./data2"
MAX_ROWS_PER_CHUNK = 20
THREADS = 5
CHUNK_MAX_LEN = 500
MIN_CHUNK_CONTENT_LEN = 10
MAX_BATCH_SIZE = 500

# 支持的文件类型
ALLOW_EXTS = {".txt", ".pdf", ".docx", ".xlsx", ".xls", ".csv", ".php", ".sql"}

# ===================== 线程安全 =====================
task_queue = Queue()
vector_write_lock = threading.Lock()

# ===================== 统一系统日志 =====================
def write_llm_log(msg: str):
    try:
        log_dir = os.path.dirname(LLM_LOG_PATH)
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_str = f"[{timestamp}] {msg}\n"
        with open(LLM_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(log_str)
    except:
        pass

# ===================== 日志工具 =====================
def load_log():
    if not os.path.exists(LOG_FILE):
        return []
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return []

def write_log(file_path, status, err=""):
    log_entry = {
        "file": file_path,
        "status": status,
        "error": str(err)[:200],
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    logs = load_log()
    logs.append(log_entry)
    try:
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)
    except:
        pass

# ===================== 元数据工具 =====================
def load_meta():
    if not os.path.exists(META_FILE):
        return {}
    try:
        with open(META_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return {}

def save_meta(meta):
    try:
        with open(META_FILE, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except:
        pass

def get_file_md5_mtime(file_path):
    try:
        stat = os.stat(file_path)
        with open(file_path, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        return {"mtime": stat.st_mtime, "size": stat.st_size, "md5": md5}
    except:
        return None

# ===================== 文本分块 =====================
def split_text(text: str) -> List[str]:
    chunks = []
    while len(text) > CHUNK_MAX_LEN:
        chunks.append(text[:CHUNK_MAX_LEN])
        text = text[CHUNK_MAX_LEN:]
    if text:
        chunks.append(text)
    return chunks

# ===================== 文件解析 =====================

# ===================== 文本分片 =====================
def smart_chunk_text(text: str) -> List[str]:
    max_len = 384
    chunks = []
    while len(text) > max_len:
        chunks.append(text[:max_len])
        text = text[max_len:]
    if text:
        chunks.append(text)
    return chunks

def parse_file(file_path):
    try:
        ext = os.path.splitext(file_path)[1].lower()
        text = ""

        if ext in [".txt", ".php", ".sql"]:
            # 自动检测编码
            raw = open(file_path, "rb").read()
            detect = chardet.detect(raw)
            enc = detect.get("encoding", "utf-8")
            try:
                text = raw.decode(enc)
            except:
                for enc_try in ["utf-8", "gbk", "gb2312", "gb18030", "latin-1"]:
                    try:
                        text = raw.decode(enc_try, errors="ignore")
                        break
                    except:
                        continue

        elif ext == ".pdf":
            reader = PdfReader(file_path)
            text = "\n".join([page.extract_text() or "" for page in reader.pages])

        elif ext == ".docx":
            doc = Document(file_path)
            text = "\n".join([p.text for p in doc.paragraphs])

        elif ext in [".xlsx", ".xls", ".csv"]:
            if ext in [".xlsx", ".xls"]:
                df = pd.read_excel(file_path)
            else:
                # ========== CSV 核心修复 ==========
                # 1. 先读取二进制
                with open(file_path, "rb") as f:
                    raw_data = f.read(10000)  # 取前10k判断编码
                # 2. 自动检测编码
                detect = chardet.detect(raw_data)
                enc = detect.get("encoding", "utf-8")
                # 3. 尝试编码列表
                encodings = [enc, "utf-8", "gbk", "gb2312", "gb18030", "latin-1"]
                # 4. 尝试读取
                df = None
                for e in encodings:
                    try:
                        df = pd.read_csv(file_path, encoding=e, low_memory=False)
                        break
                    except:
                        continue
                if df is None:
                    raise Exception("所有编码均无法读取该CSV")
            text = df.to_string(max_rows=MAX_ROWS_PER_CHUNK)

        elif ext in [".mdb", ".accdb"]:
            return [f"Access文件: {file_path}"]

        return smart_chunk_text(text.strip())
    except Exception as e:
        raise e  # 抛出异常给日志记录

# ===================== 🔥 安全写入向量库（自动拆分批次，彻底解决超限） =====================
def write_to_db(collection, file_path, chunks, meta):
    with vector_write_lock:
        try:
            all_ids = collection.get(include=[])["ids"]
            next_id = 1
            if all_ids:
                max_id = max(int(i.replace("doc_", "")) for i in all_ids)
                next_id = max_id + 1

            doc_ids = [f"doc_{next_id + i}" for i in range(len(chunks))]
            file_meta = get_file_md5_mtime(file_path)

            # 🔥 核心修复：自动拆分大批次，避免 Chroma 超限
            for i in range(0, len(chunks), MAX_BATCH_SIZE):
                batch_chunks = chunks[i:i+MAX_BATCH_SIZE]
                batch_ids = doc_ids[i:i+MAX_BATCH_SIZE]
                collection.add(documents=batch_chunks, ids=batch_ids)

            meta[file_path] = {**file_meta, "chunk_ids": doc_ids}
            save_meta(meta)
            write_llm_log(f"[VECTOR_WRITE] 写入成功：{file_path}，块数={len(chunks)}")

        except Exception as e:
            write_llm_log(f"[VECTOR_ERROR] 写入失败：{file_path}，{str(e)}")
            raise

# ===================== 工作线程 =====================
def worker(collection, meta):
    write_llm_log(f"[WORKER] 线程启动：{threading.current_thread().name}")
    while True:
        file_path, pbar = task_queue.get()
        try:
            write_llm_log(f"[PARSE] 解析文件：{file_path}")
            chunks = parse_file(file_path)
            chunks = [c for c in chunks if len(c.strip()) >= MIN_CHUNK_CONTENT_LEN]

            if chunks:
                write_to_db(collection, file_path, chunks, meta)
                write_log(file_path, "success")
            else:
                write_log(file_path, "empty", "无有效内容")
        except Exception as e:
            write_log(file_path, "error", str(e))
            write_llm_log(f"[FAIL] 处理失败：{file_path} {str(e)}")
        finally:
            pbar.update(1)
            task_queue.task_done()

# ===================== 增量扫描 =====================
def scan_need_update_files(meta):
    write_llm_log("[SCAN] 开始扫描文件")
    need = {}
    if not os.path.exists(DATA_ROOT):
        return need

    for root, _, files in os.walk(DATA_ROOT):
        for file in files:
            fp = os.path.abspath(os.path.join(root, file))
            ext = os.path.splitext(fp)[1].lower()
            if ext not in ALLOW_EXTS:
                continue

            fm = get_file_md5_mtime(fp)
            if not fm:
                continue

            if fp not in meta or meta[fp]["md5"] != fm["md5"]:
                need[fp] = fm

    write_llm_log(f"[SCAN] 扫描完成，待处理：{len(need)}")
    return need

# ===================== 向量库初始化 =====================
def init_vector_db():
    write_llm_log("[DB] 初始化向量库")
    os.makedirs(VECTOR_DB_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    coll = client.get_or_create_collection(name="local_data_collection")
    write_llm_log(f"[DB] 向量库就绪，总数：{coll.count()}")
    return coll

# ===================== 主更新流程 =====================
def run_update():
    coll = init_vector_db()
    meta = load_meta()
    need_files = scan_need_update_files(meta)

    if not need_files:
        print(f"✅ 无需更新 | 向量总数: {coll.count()}")
        write_llm_log("[UPDATE] 无文件需要更新")
        return coll

    print(f"🚀 待处理文件：{len(need_files)}")
    write_llm_log(f"[UPDATE] 开始处理 {len(need_files)} 个文件")

    for _ in range(THREADS):
        t = threading.Thread(target=worker, args=(coll, meta), daemon=True)
        t.start()

    with tqdm(total=len(need_files)) as pbar:
        for fp in need_files:
            task_queue.put((fp, pbar))
        task_queue.join()

    print(f"🎉 处理完成 | 向量总数: {coll.count()}")
    write_llm_log(f"[UPDATE] 全部完成，向量总数：{coll.count()}")
    gc.collect()
    return coll

# ===================== 问答 =====================
def chat(collection, question):
    write_llm_log(f"[QUESTION] {question}")
    docs = []
    if collection.count() > 0:
        res = collection.query(query_texts=[question], n_results=3)
        docs = res["documents"][0]

    prompt = f"参考资料：\n{'\n'.join(docs)}\n\n问题：{question}"
    print("\n🤖 回答：")
    resp = ""
    for part in ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}], stream=True):
        c = part["message"]["content"]
        resp += c
        print(c, end="", flush=True)
    write_llm_log(f"[ANSWER] 生成完成，长度={len(resp)}")
    return resp

# ===================== 入口 =====================
if __name__ == "__main__":
    print("="*50)
    print(" RAG 知识库 · 实时入库 · 多线程解析 · 不删库")
    print("="*50)
    write_llm_log("="*40)
    write_llm_log("[SYSTEM] 系统启动")

    coll = run_update()

    while True:
        q = input("\n你：").strip()
        if q in ("q", "exit", "quit"):
            write_llm_log("[SYSTEM] 程序退出")
            break
        if not q:
            continue
        chat(coll, q)
        print("\n" + "-"*50)