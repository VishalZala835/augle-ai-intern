"""Persistent annotation/metric retrieval and deterministic Python audit tools."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np


class PersistentVectorStore:
    """Durable dense-vector store using SQLite and exact cosine ranking."""
    def __init__(self, path="vector_store.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, document TEXT NOT NULL, embedding BLOB NOT NULL, dimensions INTEGER NOT NULL)")
            db.commit()

    def upsert(self, ids, documents, embeddings):
        rows = []
        for chunk_id, document, embedding in zip(ids, documents, embeddings):
            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
            rows.append((chunk_id, document, vector.tobytes(), len(vector)))
        with closing(sqlite3.connect(self.path)) as db:
            db.executemany("INSERT INTO chunks(id,document,embedding,dimensions) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET document=excluded.document, embedding=excluded.embedding, dimensions=excluded.dimensions", rows)
            db.commit()

    def count(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def query(self, vector, n_results=5):
        query = np.asarray(vector, dtype=np.float32).reshape(-1)
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT document,embedding,dimensions FROM chunks").fetchall()
        scored = []
        for document, blob, dimensions in rows:
            if dimensions != len(query):
                continue
            candidate = np.frombuffer(blob, dtype=np.float32)
            denom = float(np.linalg.norm(query) * np.linalg.norm(candidate))
            similarity = float(np.dot(query, candidate) / denom) if denom else 0.0
            scored.append((similarity, document))
        scored.sort(key=lambda row: row[0], reverse=True)
        return [document for _, document in scored[:n_results]]


def load_coco(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit_small_boxes(path, fraction=.01):
    coco=load_coco(path); by_id={i["id"]:i for i in coco["images"]}; rows=[]
    for a in coco["annotations"]:
        im=by_id[a["image_id"]]; ratio=a["area"]/(im["width"]*im["height"])
        if ratio < fraction: rows.append({"annotation_id":a["id"],"image_id":a["image_id"],"fraction":ratio,"bbox":a["bbox"]})
    return {"threshold_fraction":fraction,"suspicious_count":len(rows),"examples":rows[:20]}


def class_imbalance(path):
    coco=load_coco(path); names={c["id"]:c["name"] for c in coco["categories"]}; counts={n:0 for n in names.values()}
    for a in coco["annotations"]: counts[names[a["category_id"]]]+=1
    total=sum(counts.values()); return {"counts":counts,"total":total,"shares":{k:v/total if total else 0 for k,v in counts.items()}}


def average_box_area(path):
    anns=load_coco(path)["annotations"]; areas=[a["bbox"][2]*a["bbox"][3] for a in anns]
    return {"count":len(areas),"mean_pixels":sum(areas)/len(areas) if areas else None}


def training_summary(path="metrics.json"):
    p=Path(path)
    if not p.exists(): return {"status":"training metrics not found"}
    rows=json.loads(p.read_text(encoding="utf-8")); best=min(rows,key=lambda x:x["val_loss"])
    return {"epochs":len(rows),"best_epoch":best["epoch"],"best_val_loss":best["val_loss"],"final_train_loss":rows[-1]["train_loss"],"final_val_loss":rows[-1]["val_loss"]}


TOOLS={"small_boxes":audit_small_boxes,"class_imbalance":class_imbalance,"average_area":average_box_area,"training_summary":training_summary}
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class Auditor:
    """Retriever-backed responses; optional live OpenAI function calling when key is set."""
    def __init__(self, coco_path="data/annotations.json", metrics_path="metrics.json", store_dir="vector_store.sqlite3"):
        self.coco_path,self.metrics_path=coco_path,metrics_path
        self.store=None; self.embedder=None
        try:
            cache_root = Path(__file__).resolve().parent / ".cache" / "huggingface"
            os.environ.setdefault("HF_HOME", str(cache_root))
            os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_root / "hub"))
            from sentence_transformers import SentenceTransformer
            self.embedder=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", revision=EMBEDDING_MODEL_REVISION)
            self.store=PersistentVectorStore(store_dir)
            self._ingest()
        except Exception as exc: print(f"Vector-store initialization unavailable: {exc}")

    def _ingest(self):
        coco=load_coco(self.coco_path); docs=[]; ids=[]
        images_by_id={i["id"]:i for i in coco["images"]}
        for ann in coco["annotations"]:
            docs.append(json.dumps({"annotation":ann,"image":images_by_id[ann["image_id"]],"category":coco["categories"]},ensure_ascii=False)); ids.append(f"annotation-{ann['id']}")
        mp=Path(self.metrics_path)
        if mp.exists(): docs.append(mp.read_text(encoding="utf-8")); ids.append("training-metrics")
        if docs:
            embeddings=self.embedder.encode(docs).tolist()
            self.store.upsert(ids,docs,embeddings)

    def ask(self, query):
        retrieved=[]
        if self.store is not None and self.embedder is not None:
            q=self.embedder.encode([query]).tolist()
            retrieved=self.store.query(q[0],n_results=min(5,max(1,self.store.count())))
        if not retrieved:
            coco=load_coco(self.coco_path); retrieved=[json.dumps({"images":len(coco["images"]),"annotations":len(coco["annotations"]),"categories":coco["categories"]})]
        try:
            from openai import OpenAI
            import os
            if os.getenv("OPENAI_API_KEY"): return self._ask_openai(query,retrieved)
        except ImportError: pass
        low=query.lower()
        if "small" in low or "suspicious" in low: name="small_boxes"; result=audit_small_boxes(self.coco_path)
        elif "imbalance" in low or "class" in low: name="class_imbalance"; result=class_imbalance(self.coco_path)
        elif "average" in low or "area" in low: name="average_area"; result=average_box_area(self.coco_path)
        else: name="training_summary"; result=training_summary(self.metrics_path)
        return {"tool_called":name,"result":result,"retrieved_context":retrieved[:3],"answer":f"Computed from the dataset using {name}: {json.dumps(result)}"}

    def _ask_openai(self, query, retrieved):
        from openai import OpenAI
        client=OpenAI()
        specs=[{"type":"function","function":{"name":n,"description":"Compute a factual dataset or training metric with Python.","parameters":{"type":"object","properties":{},"required":[]}}} for n in TOOLS]
        response=client.chat.completions.create(model="gpt-4o-mini",messages=[{"role":"system","content":"Answer using retrieved dataset context and call a Python function for numeric dataset questions. Context: "+"\n".join(retrieved)},{"role":"user","content":query}],tools=specs,tool_choice="auto")
        calls=response.choices[0].message.tool_calls or []
        outputs=[]
        for call in calls:
            fn=TOOLS[call.function.name]; result=fn(self.coco_path) if call.function.name!="training_summary" else fn(self.metrics_path); outputs.append({"tool_called":call.function.name,"result":result})
            follow=client.chat.completions.create(model="gpt-4o-mini",messages=[{"role":"system","content":"Answer using tool output and retrieved context. Do not invent."},{"role":"user","content":query},{"role":"assistant","tool_calls":[call.model_dump()]},{"role":"tool","tool_call_id":call.id,"content":json.dumps(result) }])
            return {"answer":follow.choices[0].message.content,"retrieved_context":retrieved[:3],"tool_outputs":outputs}
        return {"answer":response.choices[0].message.content,"retrieved_context":retrieved[:3],"tool_outputs":outputs}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--coco",default="data/annotations.json"); ap.add_argument("--metrics",default="metrics.json"); args=ap.parse_args()
    auditor=Auditor(args.coco,args.metrics)
    for q in ["Find suspiciously small bounding boxes in my dataset.","Analyze class imbalance in my dataset.","What is the average bounding box area?","Summarize my model's training and validation performance."]:
        print(json.dumps({"query":q,**auditor.ask(q)},indent=2))


if __name__=="__main__": main()
