import io
import json
import os
import time
from typing import List, Dict, Tuple, Any, Optional

# Quieter TensorFlow logs on Windows (still loads the same; only verbosity changes).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from dotenv import load_dotenv
import numpy as np

load_dotenv()

# ---------------------------------------------------------------------------
# Product Recommendation Service (Module 1 - Endpoint 1)
# ---------------------------------------------------------------------------

# Blocklist for queries we should not process (sensitive / non-product intent)
QUERY_BLOCKLIST = {
    "password", "passwords", "credit card", "creditcard", "ssn", "social security",
    "api key", "apikey", "secret", "token", "login", "credentials",
}
MIN_RELEVANCE_SCORE = 0.65


class ProductRecommendationService:
    """Handles natural language product search using Pinecone and SentenceTransformer."""

    def __init__(self):
        self._model = None
        self._index = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._model

    def _get_index(self):
        if self._index is None:
            import pinecone
            api_key = os.getenv("PINECONE_API_KEY")
            if not api_key:
                raise RuntimeError("PINECONE_API_KEY not set in environment")
            pc = pinecone.Pinecone(api_key=api_key)
            self._index = pc.Index("product-recommendations")
        return self._index

    def validate_query(self, query: str) -> Tuple[bool, str]:
        """
        Validate query. Returns (ok, error_message).
        Bad or sensitive queries get a safe error message.
        """
        if not query or not isinstance(query, str):
            return False, "Please provide a search query."
        text = query.strip()
        if not text:
            return False, "Please provide a non-empty search query."
        if len(text) > 500:
            return False, "Query is too long. Please shorten your search."
        lower = text.lower()
        for term in QUERY_BLOCKLIST:
            if term in lower:
                return False, "Your query could not be processed. Please try a product-related search."
        return True, ""

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Encode query, search Pinecone, return list of product dicts.
        Each dict has: id, name, description, price, category, score (optional).
        """
        model = self._get_model()
        index = self._get_index()
        embedding = model.encode(query.strip(), convert_to_numpy=True)
        results = index.query(
            vector=embedding.tolist(),
            top_k=top_k,
            include_metadata=True,
        )
        matches = getattr(results, "matches", None) or results.get("matches") or []
        products = []
        for match in matches:
            meta = getattr(match, "metadata", None) or (match.get("metadata") if isinstance(match, dict) else {}) or {}
            mid = getattr(match, "id", None) or (match.get("id") if isinstance(match, dict) else None)
            score = getattr(match, "score", None) or (match.get("score") if isinstance(match, dict) else None)
            name = meta.get("name") or meta.get("description") or ""
            products.append({
                "id": mid,
                "name": name,
                "description": meta.get("description") or "",
                "price": meta.get("price"),
                "category": meta.get("category") or "",
                "score": score,
            })
        return products

    def filter_relevant_products(
        self, products: List[Dict[str, Any]], min_score: float = MIN_RELEVANCE_SCORE
    ) -> List[Dict[str, Any]]:
        """
        Keep only products whose similarity score is above threshold.
        If score is missing, keep the product to avoid dropping unexpectedly.
        """
        filtered: List[Dict[str, Any]] = []
        for p in products:
            score = p.get("score")
            if score is None:
                filtered.append(p)
                continue
            try:
                if float(score) >= min_score:
                    filtered.append(p)
            except (TypeError, ValueError):
                # Non-numeric score; keep product rather than crashing.
                filtered.append(p)
        return filtered

    def build_response_text(self, query: str, products: List[Dict[str, Any]]) -> str:
        """Build a short natural language response for the user."""
        if not products:
            return "We couldn't find any products matching your search. Try different keywords or a shorter phrase."
        names = [p.get("name") or p.get("description") or "Product" for p in products[:3]]
        if len(names) == 1:
            return f"We found a matching product: {names[0]}."
        return f"Here are some products that match your search: {', '.join(names)}."

    def has_relevant_match(
        self, products: List[Dict[str, Any]], min_score: float = MIN_RELEVANCE_SCORE
    ) -> bool:
        """Quick relevance guard using top score when available."""
        if not products:
            return False
        top = products[0].get("score")
        if top is None:
            return True
        try:
            return float(top) >= min_score
        except (TypeError, ValueError):
            return True

    def warmup(self) -> None:
        """Load embedding model + Pinecone index once (avoids a long first HTTP request)."""
        self._get_model()
        self._get_index()


# Singleton service (lazy init on first request)
_recommendation_service = None


def get_recommendation_service() -> ProductRecommendationService:
    global _recommendation_service
    if _recommendation_service is None:
        _recommendation_service = ProductRecommendationService()
    return _recommendation_service


# ---------------------------------------------------------------------------
# OCR (Module 2 - Task 4) – extract text from images for handwritten queries
# ---------------------------------------------------------------------------

def extract_text_from_image(image_stream) -> Tuple[Optional[str], Optional[str]]:
    """
    Run OCR on an image file. Returns (extracted_text, error_message).
    If successful, error_message is None. If failure, extracted_text is None.
    """
    try:
        from PIL import Image
        import pytesseract
        raw = image_stream.read()
        if not raw:
            return (None, "Image file is empty.")
        img = Image.open(io.BytesIO(raw))
        img = img.convert("L")  # grayscale can improve OCR
        text = pytesseract.image_to_string(img).strip()
        return (text or None, None)
    except Exception as e:
        err = str(e).lower()
        if "tesseract" in err or "not found" in err or "install" in err:
            return (
                None,
                "Tesseract OCR is not installed. On Windows, install from https://github.com/UB-Mannheim/tesseract/wiki and add it to PATH.",
            )
        return (None, f"OCR failed: {str(e)}")


# ---------------------------------------------------------------------------
# CNN Inference (Module 3 - Task 6 / Endpoint 3)
# ---------------------------------------------------------------------------

class ProductImageClassifierService:
    """Loads CNN model and predicts product class from uploaded product images."""

    def __init__(self):
        self._model = None
        self._index_to_label = None
        self._class_descriptions = None
        self._image_size = (128, 128)

    def _load_assets(self):
        if self._model is not None:
            return

        model_path = os.getenv("CNN_MODEL_PATH", "models/cnn_product_classifier.keras")
        labels_path = os.getenv("CNN_LABELS_PATH", "models/cnn_label_map.json")
        class_meta_path = os.getenv("CNN_CLASS_META_PATH", "models/cnn_class_metadata.json")

        if not os.path.exists(model_path):
            raise RuntimeError(
                f"CNN model not found at '{model_path}'. Train it first using train_cnn_model.py."
            )
        if not os.path.exists(labels_path):
            raise RuntimeError(
                f"CNN label map not found at '{labels_path}'. Train it first using train_cnn_model.py."
            )

        import tensorflow as tf
        self._model = tf.keras.models.load_model(model_path)

        with open(labels_path, "r", encoding="utf-8") as f:
            labels_payload = json.load(f)
        self._index_to_label = labels_payload.get("index_to_label", {})
        image_size = labels_payload.get("image_size")
        if isinstance(image_size, list) and len(image_size) == 2:
            self._image_size = (int(image_size[0]), int(image_size[1]))

        if os.path.exists(class_meta_path):
            with open(class_meta_path, "r", encoding="utf-8") as f:
                class_payload = json.load(f)
            self._class_descriptions = class_payload.get("class_descriptions", {})
        else:
            self._class_descriptions = {}

    def predict(self, image_stream) -> Dict[str, Any]:
        self._load_assets()
        from PIL import Image

        raw = image_stream.read()
        if not raw:
            raise ValueError("Image file is empty.")

        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img = img.resize(self._image_size)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        x = np.expand_dims(arr, axis=0)

        probs = self._model.predict(x, verbose=0)[0]
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])
        label = self._index_to_label.get(str(class_idx), "")
        if not label:
            raise RuntimeError(f"Class index '{class_idx}' missing from label map.")

        class_description = ""
        if isinstance(self._class_descriptions, dict):
            class_description = self._class_descriptions.get(label, "")

        return {
            "label": label,
            "confidence": confidence,
            "class_description": class_description,
        }

    def warmup(self) -> None:
        """Load Keras CNN weights once (first load can take tens of seconds on CPU)."""
        self._load_assets()


_product_image_classifier = None


def get_product_image_classifier() -> ProductImageClassifierService:
    global _product_image_classifier
    if _product_image_classifier is None:
        _product_image_classifier = ProductImageClassifierService()
    return _product_image_classifier


def warmup_heavy_models() -> None:
    """
    Preload CNN + SentenceTransformer + Pinecone before handling traffic.
    Call once at process start so the first /image-product-search is not a multi-minute wait.
    """
    print("Warming up models (TensorFlow CNN + embeddings + Pinecone). This can take 30–90s on CPU…")
    t0 = time.time()
    try:
        get_product_image_classifier().warmup()
        print(f"  CNN ready ({time.time() - t0:.1f}s elapsed)")
    except Exception as e:
        print(f"  CNN warmup skipped/failed: {e}")
    t1 = time.time()
    try:
        get_recommendation_service().warmup()
        print(f"  Search stack ready ({time.time() - t1:.1f}s for this step)")
    except Exception as e:
        print(f"  Search warmup skipped/failed (check PINECONE_API_KEY / network): {e}")
    print(f"Warmup finished in {time.time() - t0:.1f}s total.")


# ---------------------------------------------------------------------------
# Flask app and routes
# ---------------------------------------------------------------------------

app = Flask(__name__)
CORS(app)  # Allow frontend (e.g. Vite on :5173) to call this API


@app.route("/product-recommendation", methods=["POST"])
def product_recommendation():
    """
    Endpoint for product recommendations based on natural language queries.
    Input: Form or JSON with 'query' (string). Optional 'top_k' (int, default 5).
    Output: JSON with 'products' (array) and 'response' (string).
    """
    # Accept both form and JSON
    if request.is_json:
        data = request.get_json() or {}
        query = data.get("query", "")
        top_k = min(max(int(data.get("top_k", 5)), 1), 20)
    else:
        query = request.form.get("query", "")
        try:
            top_k = min(max(int(request.form.get("top_k", 5)), 1), 20)
        except (TypeError, ValueError):
            top_k = 5

    service = get_recommendation_service()
    ok, err = service.validate_query(query)
    if not ok:
        return jsonify({
            "products": [],
            "response": err,
            "error": err,
        }), 400

    try:
        products = service.search(query, top_k=top_k)
        if not service.has_relevant_match(products):
            return jsonify({
                "products": [],
                "response": "No relevant products were found for this query. Try a more specific product keyword.",
            })
        products = service.filter_relevant_products(products)
        response_text = service.build_response_text(query, products)
        return jsonify({
            "products": products,
            "response": response_text,
        })
    except Exception as e:
        return jsonify({
            "products": [],
            "response": "Something went wrong. Please try again later.",
            "error": str(e),
        }), 500


@app.route("/ocr-query", methods=["POST"])
def ocr_query():
    """
    Endpoint 2: Extract text from image (OCR), then recommend products (same logic as Endpoint 1).
    Input: image_data (file) – image with handwritten or printed query.
    Output: products, response, extracted_text (the text read from the image).
    """
    image_file = request.files.get("image_data")
    if not image_file or image_file.filename == "":
        return jsonify({
            "products": [],
            "response": "Please upload an image containing your search query.",
            "extracted_text": "",
        }), 400

    try:
        extracted_text, ocr_error = extract_text_from_image(image_file.stream)
    except Exception as e:
        return jsonify({
            "products": [],
            "response": "Could not process the image.",
            "extracted_text": "",
            "error": str(e),
        }), 500

    if ocr_error:
        return jsonify({
            "products": [],
            "response": ocr_error,
            "extracted_text": "",
            "error": ocr_error,
        }), 503

    if not extracted_text or not extracted_text.strip():
        return jsonify({
            "products": [],
            "response": "No text could be read from the image. Try a clearer image or ensure the image contains visible text.",
            "extracted_text": "",
        })

    service = get_recommendation_service()
    ok, err = service.validate_query(extracted_text)
    if not ok:
        return jsonify({
            "products": [],
            "response": err,
            "extracted_text": extracted_text,
        }), 400

    try:
        top_k = 5
        if request.form.get("top_k"):
            try:
                top_k = min(max(int(request.form.get("top_k")), 1), 20)
            except (TypeError, ValueError):
                pass
        products = service.search(extracted_text, top_k=top_k)
        if not service.has_relevant_match(products):
            return jsonify({
                "products": [],
                "response": "No relevant products were found for the extracted text. Try a clearer image or different query.",
                "extracted_text": extracted_text,
            })
        products = service.filter_relevant_products(products)
        response_text = service.build_response_text(extracted_text, products)
        return jsonify({
            "products": products,
            "response": response_text,
            "extracted_text": extracted_text,
        })
    except Exception as e:
        return jsonify({
            "products": [],
            "response": "Search failed. Please try again.",
            "extracted_text": extracted_text,
            "error": str(e),
        }), 500


@app.route("/image-product-search", methods=["POST"])
def image_product_search():
    """
    Endpoint 3: Identify product class from image via CNN and suggest similar products.
    Input: product_image (file)
    Output: detected_class, products, response, confidence
    """
    product_image = request.files.get("product_image")
    if not product_image or product_image.filename == "":
        return jsonify({
            "products": [],
            "response": "Please upload a product image.",
            "detected_class": "",
        }), 400

    try:
        classifier = get_product_image_classifier()
        prediction = classifier.predict(product_image.stream)
        detected_class = prediction["label"]
        confidence = prediction["confidence"]
        class_description = prediction.get("class_description") or detected_class
    except Exception as e:
        return jsonify({
            "products": [],
            "response": str(e),
            "detected_class": "",
            "error": str(e),
        }), 503

    try:
        service = get_recommendation_service()
        search_query = class_description if class_description else detected_class
        products = service.search(search_query, top_k=5)
        if not service.has_relevant_match(products):
            return jsonify({
                "products": [],
                "response": (
                    f"CNN detected class '{detected_class}' "
                    f"(confidence {confidence:.2%}), but no relevant products were found in the index."
                ),
                "detected_class": detected_class,
                "confidence": confidence,
            })
        products = service.filter_relevant_products(products)
        response = (
            f"CNN detected class '{detected_class}' "
            f"(confidence {confidence:.2%}). Here are related product matches."
        )
        return jsonify({
            "products": products,
            "response": response,
            "detected_class": detected_class,
            "confidence": confidence,
        })
    except Exception as e:
        # Keep endpoint usable even if Pinecone lookup fails:
        # return the CNN prediction so frontend does not hard-fail.
        fallback_response = (
            f"CNN detected class '{detected_class}' "
            f"(confidence {confidence:.2%}), but related product lookup is currently unavailable."
        )
        return jsonify({
            "products": [],
            "response": fallback_response,
            "detected_class": detected_class,
            "confidence": confidence,
            "lookup_status": "failed",
            "error": str(e),
        }), 200


@app.route("/sample_response", methods=["GET"])
def sample_response():
    """Sample JSON response page."""
    return render_template("sample_response.html")


if __name__ == "__main__":
    warmup_heavy_models()
    app.run(debug=False)
