import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer
from core import library

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
enc = lambda t: model.encode(t, normalize_embeddings=True)

for s in library.list_subjects():
    if s["name"] == "tmp test":
        library.delete_subject(s["slug"])

pdf = Path(sys.argv[1])
slug = library.create_subject("tmp test")
try:
    print(library.add_pdf(slug, pdf.name, pdf.read_bytes(), enc))
    idx = library.load_index(slug)
    if idx:
        q = "What is this project about?"
        for h in library.search(idx, q, enc([q])[0]):
            print(h["page"], round(h["score"], 2), h["text"][:80].replace("\n", " "))
    else:
        print("No slides were indexed (the PDF has no readable text)")
finally:
    library.delete_subject(slug)
    print("done, temporary subject deleted")
