## Local Dense Retriever ([Search-R1](https://github.com/PeterGriffinJin/Search-R1) local search on WIKI)

Sets up the Search-R1 local dense retriever backend and verifies it from the terminal.

### 1. Create the retriever environment

```bash
conda create -n retriever python=3.10 -y
conda activate retriever

conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia -y
pip install transformers datasets huggingface_hub
conda install faiss-gpu=1.8.0 -c pytorch -c nvidia -y
pip install uvicorn fastapi
```

### 2. Download index and corpus

About 60–70 GB to download and 132 GB extracted — check disk space first.

```bash
save_path=./Index

python examples/search/local_dense_retriever/download.py --save_path $save_path

cat $save_path/part_* > $save_path/e5_Flat.index
gzip -d $save_path/wiki-18.jsonl.gz
```

Result: index `$save_path/e5_Flat.index`, corpus `$save_path/wiki-18.jsonl`.

### 3. Start the retrieval server

```bash
conda activate retriever

save_path=./Index
index_file=$save_path/e5_Flat.index
corpus_file=$save_path/wiki-18.jsonl
retriever_path=intfloat/e5-base-v2

python examples/search/local_dense_retriever/retrieval_server.py \
  --index_path $index_file \
  --corpus_path $corpus_file \
  --topk 3 \
  --retriever_model $retriever_path \
  --faiss_gpu
```

Listens on port 8000 by default; `--port` changes it (then pass the matching `--retriever-url` to the search examples). First startup downloads the model and loads the FAISS index (a few minutes); later starts take ~1–2 minutes and use ≈5–7 GB per GPU.

### 4. Test the API

```bash
curl -X POST "http://localhost:8000/retrieve" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["Java is?", "Python is?"],
    "topk": 2,
    "return_scores": true
  }'
```

Normal results mean the retriever is ready.
