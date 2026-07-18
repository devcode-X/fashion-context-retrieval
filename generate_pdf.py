"""
generate_pdf.py -- Generate the Glance ML Internship Assignment PDF report.

Creates a comprehensive PDF answering all questions from Points 5 & 6
of the assignment document.

Run:  python generate_pdf.py
"""

import os
from fpdf import FPDF


def _ascii(text):
    """Replace common Unicode chars with ASCII for core-font compatibility."""
    return (
        text.replace("\u2014", "--")
            .replace("\u2013", "-")
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2192", "->")
            .replace("\u2194", "<->")
            .replace("\u2026", "...")
            .replace("\u2022", "-")
            .replace("\u00d7", "x")
            .replace("\u2190", "<-")
    )


class ReportPDF(FPDF):
    """Custom PDF with header/footer styling."""

    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(100, 100, 100)
        self.cell(
            0, 8,
            "Glance ML Internship Assignment -- Multimodal Fashion & Context Retrieval",
            align="C",
        )
        self.ln(4)
        self.set_draw_color(129, 140, 248)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(6)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, title):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(50, 50, 120)
        self.cell(0, 10, _ascii(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(129, 140, 248)
        self.set_line_width(0.3)
        self.line(10, self.get_y(), 100, self.get_y())
        self.ln(4)

    def sub_title(self, title):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(70, 70, 70)
        self.cell(0, 8, _ascii(title), new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def body_text(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 5.5, _ascii(text))
        self.ln(3)

    def bullet(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        x = self.get_x()
        self.cell(6, 5.5, "-")
        self.multi_cell(0, 5.5, _ascii(text))
        self.ln(1)


def build_pdf(output_path):
    pdf = ReportPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)

    # ─── Title Page ──────────────────────────────────────────────────────
    pdf.add_page()
    pdf.ln(40)
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_text_color(50, 50, 120)
    pdf.cell(0, 15, "Multimodal Fashion &", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 15, "Context Retrieval", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    pdf.set_font("Helvetica", "", 14)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(
        0, 10,
        "Glance ML Internship Assignment Report",
        align="C", new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 12)
    pdf.cell(
        0, 10,
        "Approach: Compositional Attribute-Grounded Retrieval (CAGR)",
        align="C", new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(20)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 8, "FashionCLIP + Pose-Based Region Scoring + FAISS", align="C", new_x="LMARGIN", new_y="NEXT")

    # ═══════════════════════════════════════════════════════════════════
    # POINT 5 — SUBMISSION DELIVERABLES
    # ═══════════════════════════════════════════════════════════════════

    # ─── 5.1 Approaches ─────────────────────────────────────────────────
    pdf.add_page()
    pdf.section_title("1. Approaches Considered")

    pdf.sub_title("Approach A: Vanilla CLIP Zero-Shot (Baseline)")
    pdf.body_text(
        "Use a pre-trained CLIP model (e.g. openai/clip-vit-base-patch32) to embed "
        "every image into a single global vector. At query time, embed the text query "
        "and retrieve images by cosine similarity.\n\n"
        "Pros: Simplest to build; strong zero-shot baseline for generic image-text matching.\n"
        "Cons: Fails compositional queries — 'red shirt with blue pants' and 'blue shirt "
        "with red pants' score almost identically because the whole image/sentence is "
        "collapsed into one vector, losing which attribute binds to which garment. Also "
        "weak on fine-grained fashion vocabulary (fabric, cut, style).\n"
        "Verdict: Baseline only."
    )

    pdf.sub_title("Approach B: Fine-Tune CLIP on Fashion Captions")
    pdf.body_text(
        "Take a pre-trained CLIP and fine-tune it on Fashionpedia or DeepFashion2 "
        "image-caption pairs to improve fashion-specific vocabulary.\n\n"
        "Pros: Could improve recognition of specific garment types, fabrics, and cuts.\n"
        "Cons: Requires labelled caption data + GPU training time. Does not fix the "
        "compositionality problem architecturally — the model still produces a single "
        "global vector.\n"
        "Verdict: Skipped due to scope/time constraints."
    )

    pdf.sub_title("Approach C: Object-Detector Crops (YOLO) + CLIP Per Crop")
    pdf.body_text(
        "Run a fashion-specific object detector (e.g. YOLO trained on DeepFashion2) "
        "to localize individual garments, then embed each crop separately with CLIP.\n\n"
        "Pros: Precise garment localization; each garment gets its own embedding.\n"
        "Cons: Requires a trained fashion detector (extra dependency, heavier inference). "
        "May miss non-garment context (environment, vibe).\n"
        "Verdict: Considered, but swapped for a lighter pose-based approach."
    )

    pdf.sub_title("Approach D: FashionCLIP + Pose-Based Region Split + Query Decomposition (CHOSEN)")
    pdf.body_text(
        "Our chosen approach uses three additions on top of a strong fashion-CLIP baseline:\n\n"
        "1. FashionCLIP (patrickjohncyh/fashion-clip) — CLIP fine-tuned on fashion data, "
        "better at garment/colour/fine-grained attributes than vanilla CLIP.\n\n"
        "2. Pose-grounded region cropping (MediaPipe, zero training) — every image is "
        "split into upper-body and lower-body crops using shoulder/hip/ankle landmarks.\n\n"
        "3. Query decomposition + region-matched scoring — the query is parsed into "
        "(colour, garment) pairs using spaCy, each pair is matched against the correct "
        "region crop (not the whole image), and combined with the global context similarity "
        "for the final score.\n\n"
        "Pros: 100% zero-shot (no fine-tuning, no labels needed). Directly targets the "
        "compositionality gap. Lightweight (pose detection is fast). Scales via FAISS.\n"
        "Cons: Pose-based split is a heuristic — assumes a person is visible. Falls back "
        "gracefully to global embedding for flat-lay product shots.\n"
        "Verdict: CHOSEN."
    )

    # ─── 5.2 Chosen Approach Write-Up ────────────────────────────────────
    pdf.add_page()
    pdf.section_title("2. Chosen Approach — Architecture & Fashion Query Handling")

    pdf.sub_title("Architecture Overview")
    pdf.body_text(
        "The system has two distinct pipelines:\n\n"
        "PART A — THE INDEXER:\n"
        "For each image in the dataset:\n"
        "  (a) Compute a global FashionCLIP embedding (512-d, L2-normalised).\n"
        "  (b) Run MediaPipe Pose to detect shoulder/hip/ankle landmarks.\n"
        "  (c) Crop the image into upper-body and lower-body regions.\n"
        "  (d) Compute separate FashionCLIP embeddings for each crop.\n"
        "  (e) Tag dominant colour and environment zero-shot using pre-computed "
        "vocabulary embeddings.\n"
        "  (f) Store all embeddings + metadata in a record dict.\n"
        "  (g) Build a FAISS IndexFlatIP over the global embeddings for fast ANN search.\n\n"
        "PART B — THE RETRIEVER:\n"
        "Given a natural-language query:\n"
        "  (a) Parse the query with spaCy to extract (colour, garment) pairs.\n"
        "  (b) Map each garment to its body region (upper/lower/full).\n"
        "  (c) Embed the full query with FashionCLIP → FAISS shortlist (top 30).\n"
        "  (d) For each candidate, compute a region-grounded score by matching each "
        "parsed (colour, garment) phrase against the correct region crop embedding.\n"
        "  (e) Final score = w_global * global_sim + w_region * avg_region_sim.\n"
        "  (f) Return the top-k results."
    )

    pdf.sub_title("How It Handles Fashion Queries")
    pdf.body_text(
        "1. ATTRIBUTE SPECIFIC ('A person in a bright yellow raincoat'):\n"
        "   'raincoat' is parsed as an upper garment with colour 'yellow'. The "
        "   region-grounded score compares 'yellow raincoat' against the upper-body "
        "   crop embedding, ensuring colour-garment binding.\n\n"
        "2. CONTEXTUAL/PLACE ('Professional business attire inside a modern office'):\n"
        "   No specific garments are parsed → falls back to global semantic matching, "
        "   which captures the overall 'office + professional' vibe.\n\n"
        "3. COMPLEX SEMANTIC ('Someone wearing a blue shirt sitting on a park bench'):\n"
        "   'shirt' is parsed with colour 'blue' and matched against the upper crop. "
        "   The global embedding captures the 'park bench' context.\n\n"
        "4. STYLE INFERENCE ('Casual weekend outfit for a city walk'):\n"
        "   Abstract style query — no specific garments parsed, so global FashionCLIP "
        "   handles the style inference zero-shot.\n\n"
        "5. COMPOSITIONAL ('A red tie and a white shirt in a formal setting'):\n"
        "   Two pairs parsed: (red, tie, upper) and (white, shirt, upper). Each is "
        "   scored against the upper-body crop independently, solving the binding problem "
        "   that vanilla CLIP cannot handle."
    )

    # ─── 5.3 Codebase ───────────────────────────────────────────────────
    pdf.add_page()
    pdf.section_title("3. Codebase Structure")
    pdf.body_text(
        "The project is organized into clean, modular files:\n\n"
        "fashion_retrieval/\n"
        "  config.py         — Central configuration (paths, vocabularies, device)\n"
        "  model.py          — FashionCLIP loading & embedding functions\n"
        "  pose_cropper.py   — MediaPipe pose-based upper/lower body cropping\n"
        "  indexer.py        — Part A: Image indexing pipeline\n"
        "  retriever.py      — Part B: Query parsing & compositional retrieval\n"
        "  app.py            — Streamlit interactive demo\n"
        "  generate_pdf.py   — This PDF report generator\n"
        "  requirements.txt  — Python dependencies\n"
        "  README.md         — Documentation & setup instructions\n"
        "  index_data/       — Saved FAISS index + records (generated)\n\n"
        "Key design: Logic is fully separated from data. config.py holds all paths "
        "and constants. model.py is agnostic to indexing or retrieval. The indexer "
        "and retriever are independent pipelines sharing only the model and config.\n\n"
        "GitHub: https://github.com/devcode-X/fashion-context-retrieval"
    )

    # ─── 5.4 Future Work ────────────────────────────────────────────────
    pdf.section_title("4. Approaches for Future Work")

    pdf.sub_title("4a. Adding Locations (Cities, Places) and Weather")
    pdf.body_text(
        "Current state: The system already tags images with a coarse environment "
        "label (office, street, park, etc.) using zero-shot CLIP matching.\n\n"
        "Extension plan:\n"
        "1. LOCATION TAXONOMY: Extend the ENVIRONMENTS vocabulary with a city/place "
        "taxonomy (e.g. 'New York street', 'Paris cafe', 'Tokyo district'). Use "
        "reverse-geocoded landmark names if images carry EXIF GPS data.\n\n"
        "2. WEATHER VOCABULARY: Add a weather vocabulary (rainy, sunny, snowy, foggy, "
        "overcast). Tag each image zero-shot the same way colour/env are tagged now.\n\n"
        "3. EXIF-BASED HARD METADATA: If images carry EXIF GPS/timestamp, call a "
        "weather API (e.g. OpenWeatherMap) to get real historical weather for that "
        "place/time. Store as hard metadata — more reliable than visual inference.\n\n"
        "4. QUERY PARSING EXTENSION: Add a third parsed slot (location/weather) to "
        "parse_query(), scored against the global embedding same as environment.\n\n"
        "5. MULTI-MODAL FUSION: Combine visual weather inference with EXIF-based "
        "data using a confidence-weighted fusion for robust weather tagging."
    )

    pdf.sub_title("4b. How to Improve Precision")
    pdf.body_text(
        "1. BETTER GARMENT SEGMENTATION: Replace the heuristic pose-based upper/lower "
        "split with an actual fashion segmentation model (e.g. SegFormer fine-tuned on "
        "DeepFashion2) for pixel-accurate garment regions instead of horizontal-band "
        "approximation.\n\n"
        "2. LLM-BASED QUERY PARSER: Replace the window-based spaCy parser with a "
        "small LLM (e.g. function-calling / JSON mode) for more robust colour-garment "
        "binding on complex or ambiguous sentences.\n\n"
        "3. LEARNED FUSION WEIGHTS: Learn the w_global / w_region weights on a small "
        "labelled validation set instead of using fixed 0.5/0.5.\n\n"
        "4. HARD-NEGATIVE FINE-TUNING: Fine-tune FashionCLIP using mined compositional "
        "pairs (e.g. swapped-colour negatives like 'red shirt, blue pants' vs "
        "'blue shirt, red pants') to push the base embedding space itself toward "
        "better compositionality.\n\n"
        "5. RE-RANKING WITH CROSS-ENCODER: Add a cross-attention re-ranker (e.g. "
        "BLIP-2 ITM head) on the FAISS shortlist for finer-grained matching.\n\n"
        "6. ENSEMBLE OF CROPS: Instead of just upper/lower, use overlapping crops "
        "or attention-based region proposals to capture accessories (bags, hats, shoes)."
    )

    # ═══════════════════════════════════════════════════════════════════
    # POINT 6 — WHAT WE ARE LOOKING FOR
    # ═══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.section_title("5. Assessment Criteria — Responses")

    pdf.sub_title("5a. Thoughtful Solution")
    pdf.body_text(
        "WHY FASHIONCLIP OVER VANILLA CLIP:\n"
        "Vanilla CLIP (openai/clip-vit-base-patch32) is trained on generic web data. "
        "FashionCLIP is fine-tuned specifically on fashion image-text pairs, giving it "
        "a stronger vocabulary for garment types, fabrics, cuts, and colours. This "
        "directly improves retrieval quality for fashion queries without any additional "
        "training on our part.\n\n"
        "THE COMPOSITIONALITY GAP:\n"
        "The core insight is that single-vector models cannot bind attributes to objects. "
        "'Red tie + white shirt' and 'white tie + red shirt' produce nearly identical "
        "embeddings. Our solution decomposes the query into (colour, garment) pairs and "
        "matches each against the correct body region, solving this binding problem.\n\n"
        "SHORTCOMINGS & MITIGATIONS:\n"
        "- Pose detection fails on flat-lay/product shots → automatic fallback to global "
        "embedding (graceful degradation, never crashes).\n"
        "- The spaCy-based parser uses a simple window lookup → works for the assignment's "
        "evaluation queries but would need an LLM parser for production.\n"
        "- Fixed 0.5/0.5 fusion weights → could be learned on a validation set.\n"
        "- Region split is horizontal bands, not pixel-accurate segmentation → works well "
        "for standard standing poses, less precise for unusual poses."
    )

    pdf.sub_title("5b. Fashion Query Performance")
    pdf.body_text(
        "The region-grounded scoring directly addresses fashion-specific challenges:\n"
        "- Colour-garment binding: Each (colour, garment) pair is scored against the "
        "correct body region crop, not the whole image.\n"
        "- Environment awareness: The global embedding captures scene context (office, "
        "park, street) which is fused with garment-level scores.\n"
        "- Style inference: Abstract queries ('casual weekend outfit') are handled by "
        "FashionCLIP's fashion-tuned global embedding.\n\n"
        "Self-evaluation metric: For queries mentioning specific colours, we compute "
        "colour-tag precision@5 — checking if the auto-tagged dominant colour of each "
        "returned image matches the queried colour."
    )

    pdf.sub_title("5c. Modular Code")
    pdf.body_text(
        "Logic is fully separated from data:\n"
        "- config.py: All configuration in one place — change paths/vocabularies without "
        "touching any logic.\n"
        "- model.py: Pure model utilities — no knowledge of indexing or retrieval.\n"
        "- pose_cropper.py: Self-contained pose processing — could be swapped for a "
        "different cropping strategy without touching other modules.\n"
        "- indexer.py: Standalone indexing pipeline — run once, outputs files.\n"
        "- retriever.py: Standalone retrieval — loads index files, no coupling to indexer.\n"
        "- app.py: UI layer — imports retriever logic, adds no ML logic of its own.\n\n"
        "Each module can be tested, replaced, or extended independently."
    )

    pdf.sub_title("5d. Scalability")
    pdf.body_text(
        "Current: FAISS IndexFlatIP (exact search). Handles the test dataset trivially.\n\n"
        "Scaling to 1M+ images:\n"
        "1. Swap IndexFlatIP for IndexIVFFlat (inverted-file approximate search) — "
        "builds cluster centroids at index time, searches only nearby clusters at query "
        "time. Sub-millisecond retrieval on 1M vectors.\n"
        "2. For 10M+, use IndexIVFPQ (product quantisation) to compress vectors from "
        "512 x 4 bytes = 2 KB each to ~64 bytes each — fits 10M images in ~640 MB RAM.\n"
        "3. The indexer already processes images one-by-one with tqdm — trivially "
        "parallelisable with multiprocessing or batched GPU inference.\n"
        "4. Records can be stored in a database (SQLite, PostgreSQL) instead of pickle "
        "for production-scale metadata management.\n"
        "5. The retrieval pipeline's FAISS shortlist + re-scoring architecture is "
        "already the standard two-stage pattern used in production systems."
    )

    pdf.sub_title("5e. Zero-Shot Capability")
    pdf.body_text(
        "The entire system requires ZERO training labels:\n"
        "- FashionCLIP is used as-is (pre-trained, no fine-tuning).\n"
        "- Colour and environment tags are inferred zero-shot by comparing image "
        "embeddings against pre-computed vocabulary embeddings.\n"
        "- Pose detection (MediaPipe) is a general-purpose model, not fashion-specific.\n"
        "- Query parsing uses spaCy's general English model with a predefined vocabulary.\n\n"
        "This means the system can handle descriptions it has never seen in any training "
        "label. FashionCLIP's contrastive training on 800K+ fashion image-text pairs "
        "gives it broad coverage of fashion concepts, and the compositional scoring "
        "generalises to novel colour-garment combinations without retraining.\n\n"
        "Limitation: Highly domain-specific terms not in FashionCLIP's training data "
        "(e.g. very niche fabric names) may have weaker representations. This could be "
        "addressed by vocabulary-augmented prompting or fine-tuning."
    )

    # ─── Save ────────────────────────────────────────────────────────────
    pdf.output(output_path)
    print(f"PDF saved to: {output_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output = os.path.join(base_dir, "Glance_ML_Assignment_Report.pdf")
    build_pdf(output)
