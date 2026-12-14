# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 Search-R1 Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from https://github.com/PeterGriffinJin/Search-R1/blob/main/search_r1/search/retrieval_server.py
"""Serve Search-R1's local e5 dense retriever over HTTP."""

import argparse
import asyncio

import datasets
import faiss
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer


class QueryRequest(BaseModel):
    queries: list[str]
    topk: int | None = None
    return_scores: bool = False


class DenseRetriever:
    """Encode queries with e5 and look them up in a FAISS index of the wiki corpus."""

    def __init__(self, *, index_path: str, corpus_path: str, model_path: str, topk: int, faiss_gpu: bool):
        self.index = faiss.read_index(index_path)
        if faiss_gpu:
            options = faiss.GpuMultipleClonerOptions()
            options.useFloat16 = True
            options.shard = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co=options)
        self.corpus = datasets.load_dataset("json", data_files=corpus_path, split="train", num_proc=4)
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True).eval().cuda().half()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
        self.topk = topk

    @torch.no_grad()
    def search(self, queries: list[str], topk: int) -> tuple[list[list[dict]], list[list[float]]]:
        """Return the top documents and their scores for every query."""

        results, scores = [], []
        for start in range(0, len(queries), 512):
            # e5 expects the "query: " prefix on search queries.
            batch = [f"query: {query}" for query in queries[start : start + 512]]
            inputs = self.tokenizer(batch, max_length=256, padding=True, truncation=True, return_tensors="pt")
            inputs = {key: value.cuda() for key, value in inputs.items()}
            output = self.model(**inputs, return_dict=True)

            # Mean-pool token states over the attention mask, then L2-normalize, as e5 does.
            mask = inputs["attention_mask"]
            hidden = output.last_hidden_state.masked_fill(~mask[..., None].bool(), 0.0)
            embeddings = torch.nn.functional.normalize(hidden.sum(dim=1) / mask.sum(dim=1)[..., None], dim=-1)
            embeddings = embeddings.detach().cpu().numpy().astype(np.float32, order="C")

            batch_scores, batch_indices = self.index.search(embeddings, k=topk)
            for row_indices, row_scores in zip(batch_indices.tolist(), batch_scores.tolist(), strict=True):
                results.append([self.corpus[int(index)] for index in row_indices])
                scores.append(row_scores)

            del inputs, output
            torch.cuda.empty_cache()
        return results, scores


app = FastAPI()

# faiss-GPU is NOT thread-safe: concurrent index.search() calls corrupt its
# device-memory stack and crash the process. Serialize all retrieval through a
# single lock so concurrent requests queue instead of racing on the GPU.
RETRIEVE_LOCK = asyncio.Lock()


@app.post("/retrieve")
async def retrieve(request: QueryRequest):
    """Return `{"result": [...]}` with one list per query.

    Each list holds documents, or `{"document": ..., "score": ...}` items when
    `return_scores` is true.
    """
    retriever = app.state.retriever
    async with RETRIEVE_LOCK:
        results, scores = retriever.search(request.queries, request.topk or retriever.topk)

    if not request.return_scores:
        return {"result": results}
    return {
        "result": [
            [{"document": document, "score": score} for document, score in zip(documents, row, strict=True)]
            for documents, row in zip(results, scores, strict=True)
        ]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the local faiss retriever.")
    parser.add_argument("--index_path", required=True, help="Corpus indexing file.")
    parser.add_argument("--corpus_path", required=True, help="Local corpus file.")
    parser.add_argument("--topk", type=int, default=3, help="Number of retrieved passages for one query.")
    parser.add_argument("--retriever_model", default="intfloat/e5-base-v2", help="Path of the e5 retriever model.")
    parser.add_argument("--faiss_gpu", action="store_true", help="Use GPU for computation")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve on.")
    args = parser.parse_args()

    # Load the index, corpus, and model once; every request reuses them.
    app.state.retriever = DenseRetriever(
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        model_path=args.retriever_model,
        topk=args.topk,
        faiss_gpu=args.faiss_gpu,
    )
    uvicorn.run(app, host="0.0.0.0", port=args.port)
