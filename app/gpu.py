"""One lock for every model that may run on the GPU.

On Apple Silicon (MPS), two threads submitting GPU work at once can abort the
whole process ("failed assertion ... MTLCommandBuffer"). That happened when
two colleges refreshed in parallel: one OCR-ing a PDF with Docling while the
other embedded chunks. Embedding, reranking and OCR therefore take turns on
the GPU; crawling, downloads and PDF reading still run in parallel.
"""
import threading

GPU_LOCK = threading.RLock()
