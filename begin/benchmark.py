import faiss
import numpy as np
import time

np.random.seed(42)

DIMENSION = 384
TOTAL_VECTORS = 50000
TOTAL_QUERIES = 100
TOP_K = 10

vectors = np.random.random(
    (TOTAL_VECTORS, DIMENSION)
).astype("float32")

queries = np.random.random(
    (TOTAL_QUERIES, DIMENSION)
).astype("float32")

faiss.normalize_L2(vectors)
faiss.normalize_L2(queries)

flat_index = faiss.IndexFlatIP(DIMENSION)

flat_index.add(vectors)

start = time.perf_counter()

flat_scores, flat_ids = flat_index.search(
    queries,
    TOP_K
)

flat_time = time.perf_counter() - start

print("FLAT:", flat_time)

quantizer = faiss.IndexFlatIP(DIMENSION)

ivf_index = faiss.IndexIVFFlat(
    quantizer,
    DIMENSION,
    128,
    faiss.METRIC_INNER_PRODUCT
)

ivf_index.train(vectors)
ivf_index.add(vectors)

ivf_index.nprobe = 16

start = time.perf_counter()

ivf_scores, ivf_ids = ivf_index.search(
    queries,
    TOP_K
)

ivf_time = time.perf_counter() - start

print("IVF:", ivf_time)

hnsw_index = faiss.IndexHNSWFlat(
    DIMENSION,
    16,
    faiss.METRIC_INNER_PRODUCT
)

hnsw_index.hnsw.efConstruction = 100

hnsw_index.add(vectors)

hnsw_index.hnsw.efSearch = 64

start = time.perf_counter()

hnsw_scores, hnsw_ids = hnsw_index.search(
    queries,
    TOP_K
)

hnsw_time = time.perf_counter() - start

print("HNSW:", hnsw_time)

def calculate_recall(ground_truth, predictions):
    recalls = []

    for truth, pred in zip(
        ground_truth,
        predictions
    ):
        matches = set(truth) & set(pred)

        recall = len(matches) / len(truth)

        recalls.append(recall)

    return np.mean(recalls)


print("\nRecall@10")

print(
    "IVF:",
    calculate_recall(flat_ids, ivf_ids)
)

print(
    "HNSW:",
    calculate_recall(flat_ids, hnsw_ids)
)
