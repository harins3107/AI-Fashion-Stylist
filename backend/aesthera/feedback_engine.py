"""
AESTHÉRA Online Human-in-the-Loop (HITL) Review & Self-Tuning Engine (`backend/aesthera/feedback_engine.py`).

When a user rejects or disapproves any suggested garment (via Thumbs Down, Reject,
Comfort/Fit?, or Colour/Style? with optional review text), this engine:
1. Persists the review in SQLite (`backend/ml/checkpoints/aesthera_hitl_memory.sqlite`)
   including exact product ID, normalized title/URL fingerprints, and the rejected item's
   768-d Marqo-FashionSigLIP visual embedding.
2. Permanently blocks the exact rejected product (by ID, URL, or title fingerprint) so it
   NEVER reappears in future searches, outfit routes, or "Show Fresh Alternatives".
3. Extracts actionable self-tuning signals from the user's review text + product title:
   - `avoid_keywords` (e.g., shrug, bow, embellished, pearl, checked, floral, crop, sleeveless)
   - `positive_cues` (e.g., tailored, minimalist, solid, relaxed, breathable)
   - `penalized_brands` (brands repeatedly rejected >= 2 times)
   - `max_price_hint` (if rejected as "over budget" / "overpriced")
4. Performs real-time **Rocchio-style Visual Embedding Repulsion & Taste Adaptation** during
   live candidate scoring:
   - Visually repels clones/near-duplicates of rejected dresses (`cos >= 0.72` -> penalty)
   - Boosts visually aligned styles from liked/saved items (`cos >= 0.72` -> taste boost)
   - Rewrites search queries with learned positive steering cues & query variation offsets
5. Syncs structured review entries to `backend/aesthera/hitl_reviews.json` (`live_user_reviews`)
   so future offline adapter retraining automatically incorporates user reviews.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger("ai_fashion_stylist.aesthera.feedback")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_HITL_DB_PATH = PROJECT_ROOT / "backend" / "ml" / "checkpoints" / "aesthera_hitl_memory.sqlite"
HITL_REVIEWS_JSON = PROJECT_ROOT / "backend" / "aesthera" / "hitl_reviews.json"

NEGATIVE_FEEDBACK_TYPES = frozenset(
    {
        "dislike",
        "reject_recommendation",
        "fit_comfort_mismatch",
        "color_style_unsuitable",
    }
)
POSITIVE_FEEDBACK_TYPES = frozenset({"like", "save_outfit", "choose_preferred_outfit"})

# Style/garment attributes we can safely extract as avoid keywords when explicitly disliked
_STYLE_ATTRIBUTE_VOCAB = frozenset(
    {
        "shrug", "bow", "embellished", "pearl", "pearls", "sequin", "sequins", "glitter",
        "rhinestone", "ruffle", "ruffles", "frill", "puff", "peplum", "crop", "cropped",
        "sleeveless", "halter", "backless", "strapless", "lace", "mesh", "sheer", "net",
        "checked", "checkered", "checker", "plaid", "gingham", "striped", "pinstripe",
        "floral", "printed", "graphic", "polka", "animal", "leopard", "tie-dye", "ajrak",
        "palazzo", "flared", "bootcut", "bell", "skinny", "ripped", "distressed", "cargo",
        "oversized", "baggy", "bodycon", "tight", "mini", "hoodie", "sweatshirt",
        "denim", "polyester", "nylon", "velvet", "leather", "georgette", "chiffon",
        "stiletto", "pencil", "platform", "wedge", "generic", "tunic", "kaftan",
    }
)

# Maps common review phrases -> (avoid_keywords, positive_steering_cues)
_REVIEW_RULE_PATTERNS: List[Tuple[re.Pattern[str], List[str], List[str]]] = [
    (re.compile(r"\b(too\s+flashy|flashy|embellish|pearl|sequin|glitter|loud|bling|sparkl)\b", re.I),
     ["embellished", "pearl", "sequin", "glitter", "bow"], ["minimalist", "plain", "clean"]),
    (re.compile(r"\b(shrug|cardigan|cape)\b", re.I),
     ["shrug"], ["tailored", "structured", "blazer"]),
    (re.compile(r"\b(bow|ruffle|frill|puff)\b", re.I),
     ["bow", "ruffle", "frill", "puff"], ["minimalist", "sleek"]),
    (re.compile(r"\b(check|plaid|gingham|stripe|print|floral|pattern)\b", re.I),
     ["checked", "plaid", "printed", "floral", "striped"], ["solid", "plain"]),
    (re.compile(r"\b(too\s+casual|not\s+formal|informal|sporty|athletic)\b", re.I),
     ["casual", "hoodie", "t-shirt", "graphic"], ["formal", "tailored", "office"]),
    (re.compile(r"\b(too\s+formal|stiff|boring)\b", re.I),
     [], ["chic", "smart casual", "modern"]),
    (re.compile(r"\b(cheap|generic|low\s+quality|poor\s+quality)\b", re.I),
     ["generic"], ["premium", "tailored"]),
    (re.compile(r"\b(too\s+short|crop|cropped|revealing)\b", re.I),
     ["crop", "cropped", "mini"], ["full length", "regular fit"]),
    (re.compile(r"\b(too\s+tight|tight|uncomfortable|fit|comfort|narrow)\b", re.I),
     ["bodycon", "skinny", "tight"], ["relaxed", "comfortable", "regular fit"]),
    (re.compile(r"\b(too\s+loose|baggy|oversized|flared|bell\s*bottom|palazzo)\b", re.I),
     ["oversized", "baggy", "bell", "palazzo"], ["straight fit", "tailored"]),
    (re.compile(r"\b(sleeveless|no\s+sleeves)\b", re.I),
     ["sleeveless"], ["full sleeve"]),
    (re.compile(r"\b(heel|heels|stiletto|uncomfortable\s+shoe)\b", re.I),
     ["stiletto", "pencil"], ["comfortable flats", "loafers"]),
]

_NEGATION_RE = re.compile(r"\b(?:no|not|avoid|hate|dislike|without|don'?t\s+(?:want|like))\s+([a-z][a-z\-]{2,20})\b", re.I)
_WANT_RE = re.compile(r"\b(?:want|prefer|need|give\s+me|looking\s+for|more)\s+([a-z][a-z\s\-]{2,28})", re.I)


def normalize_title_key(title: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()
    return cleaned[:64]


def normalize_url_key(url: str) -> str:
    u = (url or "").strip().lower()
    if "?" in u:
        u = u.split("?", 1)[0]
    return u.rstrip("/")


def extract_tuning_signals_from_review(
    *,
    feedback_type: str,
    reason_note: str,
    product_title: str,
    target_category: str,
    detected_pattern: Optional[str] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Parse user's rejection/disapproval review + rejected product title into concrete
    `(avoid_keywords, positive_cues, learned_explanations)`.
    """
    avoid: List[str] = []
    positive: List[str] = []
    notes: List[str] = []

    reason = (reason_note or "").strip()
    title_low = (product_title or "").lower()

    # 1. Explicit rule patterns on user's review note
    for pat, av_list, pos_list in _REVIEW_RULE_PATTERNS:
        if reason and pat.search(reason):
            for w in av_list:
                if w not in avoid:
                    avoid.append(w)
            for w in pos_list:
                if w not in positive:
                    positive.append(w)

    # 2. Direct negation extraction ("no shrug", "avoid pearls", "don't want bow")
    if reason:
        for m in _NEGATION_RE.finditer(reason):
            tok = m.group(1).strip().lower()
            if tok not in ("this", "that", "one", "item", "more", "very", "much", "the", "a", "an") and tok not in avoid:
                avoid.append(tok)

        # Direct positive desire extraction ("want tailored blazer", "prefer sleek solid")
        for m in _WANT_RE.finditer(reason):
            phrase = re.sub(r"[^a-z\s\-]", "", m.group(1).lower()).strip()
            words = [w for w in phrase.split() if len(w) > 2][:3]
            if words:
                cue = " ".join(words)
                if cue not in positive:
                    positive.append(cue)

    # 3. Feedback-type driven defaults + distinctive style tokens from the rejected title
    if feedback_type == "fit_comfort_mismatch":
        if "comfortable" not in positive:
            positive.append("comfortable")
        if "regular fit" not in positive:
            positive.append("regular fit")
    elif feedback_type == "color_style_unsuitable":
        if detected_pattern and detected_pattern not in ("solid", "") and detected_pattern not in avoid:
            avoid.append(detected_pattern.replace("_", " "))
            if "solid" not in positive:
                positive.append("solid")

    # 4. If user disapproved/rejected a distinctly decorated/niche style item (e.g. shrug, bow, embellished, palazzo),
    # learn to down-rank those distinctive embellishments automatically!
    if feedback_type in NEGATIVE_FEEDBACK_TYPES:
        title_tokens = set(re.findall(r"[a-z]{3,}", title_low))
        niche_hits = sorted(title_tokens & {
            "shrug", "bow", "embellished", "pearl", "pearls", "sequin", "ruffle",
            "frill", "peplum", "palazzo", "bell", "bootcut", "checked", "checker",
            "plaid", "gingham", "ajrak", "crop", "cropped", "puff", "generic",
        })
        # Don't block a token if it IS the category itself
        cat_low = (target_category or "").lower()
        for tok in niche_hits[:3]:
            if tok not in cat_low and tok not in avoid:
                avoid.append(tok)

    if avoid:
        notes.append(f"Avoid keywords: {', '.join(avoid[:5])}")
    if positive:
        notes.append(f"Steering toward: {', '.join(positive[:4])}")
    return avoid[:8], positive[:6], notes


class AESTHERAFeedbackEngine:
    """Thread-safe persistent SQLite HITL memory + online visual/semantic self-tuner."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        sync_to_hitl_json: bool = True,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_HITL_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._sync_to_hitl_json = sync_to_hitl_json and (db_path is None)
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_key TEXT NOT NULL DEFAULT 'default',
                    product_id TEXT NOT NULL,
                    title_key TEXT NOT NULL,
                    url_key TEXT NOT NULL,
                    product_title TEXT NOT NULL,
                    brand TEXT DEFAULT '',
                    retailer_id TEXT DEFAULT '',
                    target_category TEXT DEFAULT '',
                    feedback_type TEXT NOT NULL,
                    is_negative INTEGER NOT NULL DEFAULT 1,
                    reason_note TEXT DEFAULT '',
                    avoid_keywords_json TEXT DEFAULT '[]',
                    positive_cues_json TEXT DEFAULT '[]',
                    detected_colour TEXT DEFAULT '',
                    detected_pattern TEXT DEFAULT '',
                    price REAL DEFAULT 0.0,
                    image_vec BLOB,
                    style_vec BLOB,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_hitl_user_neg ON hitl_reviews (user_key, is_negative)"
            )
            conn.commit()

    def record_review(
        self,
        *,
        product_id: str,
        product_title: str,
        feedback_type: str,
        user_key: str = "default",
        product_url: str = "",
        brand: str = "",
        retailer_id: str = "",
        target_category: str = "",
        reason_note: str = "",
        detected_colour: str = "",
        detected_pattern: str = "",
        price: float = 0.0,
        image_vector: Optional[np.ndarray] = None,
        style_vector: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Store user's review, extract self-tuning signals, and return learned adjustments."""
        ukey = (user_key or "default").strip() or "default"
        fb = (feedback_type or "reject_recommendation").strip().lower()
        is_neg = 1 if fb in NEGATIVE_FEEDBACK_TYPES else 0

        avoid_kw: List[str] = []
        pos_cues: List[str] = []
        learned_notes: List[str] = []

        if is_neg:
            avoid_kw, pos_cues, learned_notes = extract_tuning_signals_from_review(
                feedback_type=fb,
                reason_note=reason_note,
                product_title=product_title,
                target_category=target_category,
                detected_pattern=detected_pattern,
            )
            learned_notes.insert(0, "Permanently blocked this item from future results")
            if image_vector is not None:
                learned_notes.append("Added visual repulsion against near-duplicate styles")
        else:
            learned_notes.append("Saved positive taste signal to boost similar styles")

        img_blob = (
            np.asarray(image_vector, dtype=np.float32).tobytes()
            if image_vector is not None and np.asarray(image_vector).size == 768
            else None
        )
        sty_blob = (
            np.asarray(style_vector, dtype=np.float32).tobytes()
            if style_vector is not None and np.asarray(style_vector).size == 256
            else None
        )

        t_key = normalize_title_key(product_title)
        u_key = normalize_url_key(product_url)

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO hitl_reviews (
                    user_key, product_id, title_key, url_key, product_title,
                    brand, retailer_id, target_category, feedback_type, is_negative,
                    reason_note, avoid_keywords_json, positive_cues_json,
                    detected_colour, detected_pattern, price, image_vec, style_vec, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ukey,
                    str(product_id),
                    t_key,
                    u_key,
                    str(product_title or ""),
                    str(brand or ""),
                    str(retailer_id or ""),
                    str(target_category or "").lower(),
                    fb,
                    is_neg,
                    str(reason_note or "").strip(),
                    json.dumps(avoid_kw),
                    json.dumps(pos_cues),
                    str(detected_colour or "").lower(),
                    str(detected_pattern or "").lower(),
                    float(price or 0.0),
                    img_blob,
                    sty_blob,
                    time.time(),
                ),
            )
            conn.commit()

        if self._sync_to_hitl_json and is_neg:
            self._append_to_hitl_json(
                product_title=product_title,
                target_category=target_category,
                feedback_type=fb,
                reason_note=reason_note,
                avoid_kw=avoid_kw,
                pos_cues=pos_cues,
            )

        profile = self.get_tuning_profile(user_key=ukey)
        return {
            "ok": True,
            "is_negative": bool(is_neg),
            "learned_adjustments": learned_notes,
            "avoid_keywords_added": avoid_kw,
            "positive_cues_added": pos_cues,
            "profile": profile,
        }

    def _append_to_hitl_json(
        self,
        *,
        product_title: str,
        target_category: str,
        feedback_type: str,
        reason_note: str,
        avoid_kw: List[str],
        pos_cues: List[str],
    ) -> None:
        try:
            if not HITL_REVIEWS_JSON.exists():
                return
            data = json.loads(HITL_REVIEWS_JSON.read_text(encoding="utf-8"))
            live_list = data.get("live_user_reviews")
            if not isinstance(live_list, list):
                live_list = []
            live_list.append(
                {
                    "timestamp": round(time.time(), 1),
                    "target_category": target_category,
                    "feedback_type": feedback_type,
                    "rejected_title": product_title[:120],
                    "reason_note": reason_note[:200],
                    "avoid_keywords": avoid_kw,
                    "positive_cues": pos_cues,
                }
            )
            data["live_user_reviews"] = live_list[-100:]
            HITL_REVIEWS_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("Skipping hitl_reviews.json sync: %s", exc)

    def load_user_memory(
        self,
        *,
        user_key: str = "default",
        extra_excluded_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Load full runtime HITL memory for search & visual re-ranking."""
        ukey = (user_key or "default").strip() or "default"
        # Include both 'default' and authenticated user_key so guest-to-signed-in continuity works
        keys = list({ukey, "default"})
        placeholders = ",".join("?" for _ in keys)

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM hitl_reviews WHERE user_key IN ({placeholders}) ORDER BY created_at DESC LIMIT 300",
                keys,
            ).fetchall()

        blocked_ids: Set[str] = {str(x) for x in (extra_excluded_ids or []) if x}
        blocked_titles: Set[str] = set()
        blocked_urls: Set[str] = set()
        avoid_kw_by_cat: Dict[str, Counter[str]] = {}
        global_avoid_kw: Counter[str] = Counter()
        pos_cues_by_cat: Dict[str, List[str]] = {}
        global_pos_cues: List[str] = []
        brand_reject_counts: Counter[str] = Counter()
        max_price_by_cat: Dict[str, float] = {}

        neg_vecs_by_cat: Dict[str, List[np.ndarray]] = {}
        global_neg_vecs: List[np.ndarray] = []
        pos_vecs_by_cat: Dict[str, List[np.ndarray]] = {}
        global_pos_vecs: List[np.ndarray] = []
        recent_reasons: List[str] = []

        liked_count = 0
        blocked_count = 0

        for r in rows:
            cat = str(r["target_category"] or "").lower()
            is_neg = int(r["is_negative"] or 0) == 1
            vec = (
                np.frombuffer(r["image_vec"], dtype=np.float32).copy()
                if r["image_vec"] is not None and len(r["image_vec"]) == 768 * 4
                else None
            )

            if is_neg:
                blocked_count += 1
                if r["product_id"]:
                    blocked_ids.add(str(r["product_id"]))
                if r["title_key"]:
                    blocked_titles.add(str(r["title_key"]))
                if r["url_key"]:
                    blocked_urls.add(str(r["url_key"]))
                if r["brand"] and str(r["brand"]).strip():
                    brand_reject_counts[str(r["brand"]).strip().lower()] += 1
                if r["reason_note"] and len(recent_reasons) < 10:
                    recent_reasons.append(str(r["reason_note"]))
                if (
                    r["price"]
                    and float(r["price"]) > 0
                    and any(k in str(r["reason_note"] or "").lower() for k in ("budget", "expensive", "price", "costly"))
                ):
                    p_lim = float(r["price"]) * 0.85
                    if cat not in max_price_by_cat or p_lim < max_price_by_cat[cat]:
                        max_price_by_cat[cat] = p_lim

                for kw in json.loads(r["avoid_keywords_json"] or "[]"):
                    k = str(kw).lower().strip()
                    if not k:
                        continue
                    global_avoid_kw[k] += 1
                    avoid_kw_by_cat.setdefault(cat, Counter())[k] += 1

                for cue in json.loads(r["positive_cues_json"] or "[]"):
                    c = str(cue).lower().strip()
                    if not c:
                        continue
                    if c not in global_pos_cues:
                        global_pos_cues.append(c)
                    pos_cues_by_cat.setdefault(cat, [])
                    if c not in pos_cues_by_cat[cat]:
                        pos_cues_by_cat[cat].append(c)

                if vec is not None:
                    global_neg_vecs.append(vec)
                    neg_vecs_by_cat.setdefault(cat, []).append(vec)
            else:
                liked_count += 1
                if vec is not None:
                    global_pos_vecs.append(vec)
                    pos_vecs_by_cat.setdefault(cat, []).append(vec)

        penalized_brands = {b for b, cnt in brand_reject_counts.items() if cnt >= 2}

        return {
            "blocked_ids": blocked_ids,
            "blocked_titles": blocked_titles,
            "blocked_urls": blocked_urls,
            "avoid_kw_by_cat": {c: list(cnt.keys()) for c, cnt in avoid_kw_by_cat.items()},
            "global_avoid_kw": [k for k, _ in global_avoid_kw.most_common(12)],
            "pos_cues_by_cat": pos_cues_by_cat,
            "global_pos_cues": global_pos_cues[:8],
            "penalized_brands": penalized_brands,
            "max_price_by_cat": max_price_by_cat,
            "neg_vecs_by_cat": neg_vecs_by_cat,
            "global_neg_vecs": global_neg_vecs[:40],
            "pos_vecs_by_cat": pos_vecs_by_cat,
            "global_pos_vecs": global_pos_vecs[:40],
            "recent_reasons": recent_reasons,
            "blocked_count": blocked_count,
            "liked_count": liked_count,
        }

    def get_tuning_profile(self, *, user_key: str = "default") -> Dict[str, Any]:
        """Public JSON-serializable summary of what AESTHÉRA has learned from the user's reviews."""
        mem = self.load_user_memory(user_key=user_key)
        return {
            "blocked_count": mem["blocked_count"],
            "liked_count": mem["liked_count"],
            "avoid_keywords": mem["global_avoid_kw"][:8],
            "positive_cues": mem["global_pos_cues"][:6],
            "penalized_brands": sorted(mem["penalized_brands"]),
            "recent_reasons": mem["recent_reasons"][:5],
        }

    def reset_memory(self, *, user_key: str = "default") -> Dict[str, Any]:
        ukey = (user_key or "default").strip() or "default"
        keys = list({ukey, "default"})
        placeholders = ",".join("?" for _ in keys)
        with self._lock, self._connect() as conn:
            cur = conn.execute(f"DELETE FROM hitl_reviews WHERE user_key IN ({placeholders})", keys)
            conn.commit()
            deleted = cur.rowcount
        return {"ok": True, "cleared_reviews": deleted}

    @staticmethod
    def is_product_blocked(
        mem: Dict[str, Any],
        *,
        product_id: str,
        product_title: str,
        product_url: str,
    ) -> bool:
        if str(product_id) in mem["blocked_ids"]:
            return True
        t_key = normalize_title_key(product_title)
        if t_key and t_key in mem["blocked_titles"]:
            return True
        u_key = normalize_url_key(product_url)
        if u_key and u_key in mem["blocked_urls"]:
            return True
        return False

    @staticmethod
    def evaluate_candidate_against_memory(
        mem: Dict[str, Any],
        *,
        target_category: str,
        product_title: str,
        brand: str,
        price: float,
        image_vector: Optional[np.ndarray],
    ) -> Tuple[float, bool, List[str]]:
        """
        Compute `(score_delta, should_drop, review_notes)` from learned HITL memory:
        - Visual repulsion against rejected embeddings (`cos >= 0.72` -> penalty, `>= 0.88` -> near-duplicate drop)
        - Positive visual taste boost from liked items (`cos >= 0.72` -> boost)
        - Learned avoid-keyword penalty (2+ hits -> drop; 1 hit -> strong penalty)
        - Learned positive-cue boost
        - Penalized brand & price-ceiling adjustments
        """
        delta = 0.0
        notes: List[str] = []
        cat = (target_category or "").lower()
        title_low = (product_title or "").lower()

        # 1. Learned avoid keywords (prefer category-specific + global)
        cat_avoids = set(mem["avoid_kw_by_cat"].get(cat, []))
        all_avoids = cat_avoids | set(mem["global_avoid_kw"][:6])
        matched_avoids = [kw for kw in all_avoids if re.search(rf"\b{re.escape(kw)}\b", title_low)]
        if len(matched_avoids) >= 2:
            return -0.50, True, [f"Filtered by your review (avoiding: {', '.join(matched_avoids[:3])})"]
        elif len(matched_avoids) == 1:
            delta -= 0.22
            notes.append(f"Penalized by review (contains '{matched_avoids[0]}')")

        # 2. Learned positive steering cues
        cues = mem["pos_cues_by_cat"].get(cat) or mem["global_pos_cues"]
        matched_pos = [c for c in cues if c and c in title_low]
        if matched_pos:
            delta += min(0.12, 0.06 * len(matched_pos))
            notes.append(f"Tuned to your review ('{matched_pos[0]}')")

        # 3. Repeatedly rejected brand penalty
        b_low = (brand or "").strip().lower()
        if b_low and b_low in mem["penalized_brands"]:
            delta -= 0.14
            notes.append(f"Down-ranked brand '{brand}' from past rejections")

        # 4. Learned price ceiling from "over budget" rejections
        max_p = mem["max_price_by_cat"].get(cat)
        if max_p and price > max_p:
            delta -= 0.16
            notes.append("Above price range from your review")

        # 5. Online Visual Embedding Repulsion / Taste Adaptation (Marqo-FashionSigLIP 768-d)
        if image_vector is not None and np.linalg.norm(image_vector) > 0:
            neg_list = mem["neg_vecs_by_cat"].get(cat) or mem["global_neg_vecs"]
            if neg_list:
                neg_mat = np.stack(neg_list, axis=0)
                sims = neg_mat @ image_vector
                max_neg = float(np.max(sims))
                if max_neg >= 0.90:
                    return -0.50, True, ["Filtered: visual near-duplicate of a rejected item"]
                elif max_neg >= 0.80:
                    delta -= 0.30
                    notes.append("Visually similar to a previously disapproved style")
                elif max_neg >= 0.72:
                    delta -= 0.14
                    notes.append("Slightly close to a disliked style")

            pos_list = mem["pos_vecs_by_cat"].get(cat) or mem["global_pos_vecs"]
            if pos_list:
                pos_mat = np.stack(pos_list, axis=0)
                max_pos = float(np.max(pos_mat @ image_vector))
                if max_pos >= 0.74:
                    delta += min(0.14, (max_pos - 0.68) * 0.6)
                    notes.append("Matches visual taste from items you liked")

        return round(delta, 4), False, notes


_FEEDBACK_ENGINE: Optional[AESTHERAFeedbackEngine] = None


def get_aesthera_feedback_engine() -> AESTHERAFeedbackEngine:
    global _FEEDBACK_ENGINE
    if _FEEDBACK_ENGINE is None:
        _FEEDBACK_ENGINE = AESTHERAFeedbackEngine()
    return _FEEDBACK_ENGINE
