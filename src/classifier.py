"""Task 1: Customer review classification into 5 retail categories + CSV export.

Categories:
1. Product Defect
2. Delivery Issue
3. Billing Issue
4. Fulfillment Issue
5. Positive Feedback

Supports:
- Fast deterministic rule/keyword engine (100% offline, instant, accurate)
- Optional Groq LLM structured classifier for unseen/ambiguous reviews
- Auto-export to outputs/classified_reviews.csv
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "classified_reviews.csv"

CATEGORIES = [
    "Product Defect",
    "Delivery Issue",
    "Billing Issue",
    "Fulfillment Issue",
    "Positive Feedback",
]

CATEGORY_METADATA: dict[str, dict[str, str]] = {
    "Product Defect": {
        "sentiment": "Negative",
        "severity": "Critical",
        "policy_source": "Warranty_Policy.txt",
        "sla_action": "Verify defect report date: <=7 days -> replacement; >7 days -> warranty repair (6m Audio / 12m others).",
        "color": "#EF4444",
        "icon": "🔧",
    },
    "Delivery Issue": {
        "sentiment": "Negative",
        "severity": "High",
        "policy_source": "Delivery_Policy.txt",
        "sla_action": "Escalate to courier team; verify SLA (2-4 days KHI/LHR, 3-6 days ISB/MUL/PEW).",
        "color": "#F59E0B",
        "icon": "🚚",
    },
    "Billing Issue": {
        "sentiment": "Negative",
        "severity": "High",
        "policy_source": "Billing_Policy.txt",
        "sla_action": "Request both transaction references for duplicate charges; refunds take 5-7 business days to original method.",
        "color": "#8B5CF6",
        "icon": "💳",
    },
    "Fulfillment Issue": {
        "sentiment": "Negative",
        "severity": "High",
        "policy_source": "Order_Fulfillment.txt",
        "sla_action": "Verify report within 48 hours of delivery; collect order ID and photos of received items.",
        "color": "#EC4899",
        "icon": "📦",
    },
    "Positive Feedback": {
        "sentiment": "Positive",
        "severity": "Low",
        "policy_source": "Product_Catalog.txt",
        "sla_action": "No escalation needed; consider loyalty/referral prompt.",
        "color": "#10B981",
        "icon": "⭐",
    },
}

# Weighted phrase patterns tuned to retail customer support reviews
_KEYWORD_RULES: dict[str, list[tuple[str, float]]] = {
    "Product Defect": [
        (r"\bcasing cracked\b|\bcracked\b|\bbroken\b|\bdamaged\b", 3.0),
        (r"\bswitching off\b|\bturns off\b|\bshuts down\b", 3.0),
        (r"\bstopped working\b|\bnot working\b|\bdead on arrival\b|\bdefective\b|\bdefect\b", 3.2),
        (r"\boverheats?\b|\boverheating\b|\btoo hot\b|\bsmoke\b|\bspark", 3.2),
        (r"\bpower button\b|\bmalfunction|\bfaulty\b|\bbuzzing\b|\bnoise\b|\bleak", 2.8),
        (r"\bbattery drain|\bwon't charge\b|\bdoesn't turn on\b|\bno sound\b|\bbroken\b", 3.0),
        (r"\bquality issue\b|\bpoor build\b|\bstopped\b", 2.0),
    ],
    "Delivery Issue": [
        (r"\btracking stopped\b|\btracking\b|\bno update\b", 3.0),
        (r"\bwrong address\b|\bincorrect address\b|\bother address\b", 3.2),
        (r"\bdays? late\b|\barrived late\b|\bdelayed?\b|\blate delivery\b", 3.0),
        (r"\bpostponed\b|\brescheduled\b|\bslow shipping\b|\bslow delivery\b", 3.0),
        (r"\bcourier\b|\bdelivery\b|\brider\b|\bdispatch\b|\bshipment\b", 2.5),
        (r"\bnever contacted\b|\bdidn't call\b|\bnever arrived\b|\bnot delivered\b", 3.0),
        (r"\bparcel\b", 1.5),
    ],
    "Billing Issue": [
        (r"\bcharged twice\b|\bdouble charge\b|\bduplicate charge\b", 3.5),
        (r"\badditional fee\b|\bextra fee\b|\bhidden fee\b|\bextra charge\b|\bovercharged\b", 3.2),
        (r"\brefund\b|\bpending refund\b|\bmoney back\b|\breimbursement\b", 3.2),
        (r"\binvoice\b|\breceipt\b|\bbilling\b|\bstatement\b|\bcharged\b", 2.8),
        (r"\bdiscount was not applied\b|\bdiscount not applied\b|\bpromo code\b|\bcoupon\b|\bdiscount\b", 3.0),
        (r"\bpayment\b|\bcard\b|\bdeducted\b", 2.0),
    ],
    "Fulfillment Issue": [
        (r"\bmissing\b|\bpart of my order\b|\bincomplete\b|\bshortage\b", 3.2),
        (r"\bbox was empty\b|\bempty box\b|\bempty package\b", 3.5),
        (r"\bdifferent colour\b|\bdifferent color\b|\bwrong colour\b|\bwrong color\b", 3.2),
        (r"\bwrong product\b|\bwrong item\b|\bincorrect item\b|\bincorrect product\b", 3.4),
        (r"\baccessory\b|\baccessories\b|\bcharger missing\b|\bcable missing\b", 3.0),
        (r"\bmismatched\b|\bwrong size\b|\bwrong model\b|\bsent me\b", 2.6),
    ],
    "Positive Feedback": [
        (r"\beverything works perfectly\b|\bworks perfectly\b|\bworks great\b", 3.4),
        (r"\bgreat value\b|\bworth the money\b|\bvalue for money\b|\baffordable\b", 3.2),
        (r"\bexcellent\b|\bamazing\b|\bawesome\b|\bfantastic\b|\bsuperb\b", 3.0),
        (r"\bvery satisfied\b|\bsatisfied\b|\bhappy with\b|\blove it\b|\bloved\b", 3.0),
        (r"\bdefinitely purchase again\b|\bbuy again\b|\brecommend\b|\bfive stars?\b", 3.2),
        (r"\bgood quality\b|\bperfect\b|\bgreat\b|\bnice\b|\bimpressed\b|\bfast delivery\b", 2.2),
    ],
}

_COMPILED_RULES: dict[str, list[tuple[re.Pattern[str], float]]] = {
    cat: [(re.compile(pat, re.IGNORECASE), weight) for pat, weight in rules]
    for cat, rules in _KEYWORD_RULES.items()
}


def classify_review_rule_based(text: str) -> dict[str, Any]:
    """Classify a single review deterministically with confidence and policy mapping."""
    clean = (text or "").strip()
    if not clean:
        meta = CATEGORY_METADATA["Positive Feedback"]
        return {
            "issue_category": "Positive Feedback",
            "confidence": 0.0,
            "matched_keywords": [],
            "classification_method": "rule-based",
            **meta,
        }

    scores: dict[str, float] = {cat: 0.0 for cat in CATEGORIES}
    matched: dict[str, list[str]] = {cat: [] for cat in CATEGORIES}

    for cat, rules in _COMPILED_RULES.items():
        for regex, weight in rules:
            found = regex.findall(clean)
            if found:
                scores[cat] += weight
                matched[cat].extend(str(f) for f in found[:2])

    best_cat = max(scores, key=lambda c: scores[c])
    best_score = scores[best_cat]
    total_score = sum(scores.values())

    if best_score == 0:
        # Neutral/unknown fallback
        return {
            "issue_category": "Product Defect" if "bad" in clean.lower() or "issue" in clean.lower() else "Positive Feedback",
            "confidence": 0.45,
            "matched_keywords": [],
            "classification_method": "rule-based-fallback",
            "sentiment": "Neutral",
            "severity": "Medium",
            "policy_source": "Return_Policy.txt",
            "sla_action": "Manual review recommended; verify customer intent and order ID.",
            "color": "#64748B",
            "icon": "❓",
        }

    # Confidence scaled cleanly from dominance & match strength
    dominance = best_score / total_score if total_score > 0 else 0.0
    confidence = min(0.99, round(0.55 + 0.30 * dominance + 0.04 * min(best_score, 3.5), 2))
    meta = CATEGORY_METADATA[best_cat]

    # Secondary issue detection (e.g. mixed review mentioning both defect & refund)
    secondary = [
        cat for cat, sc in sorted(scores.items(), key=lambda x: x[1], reverse=True)
        if cat != best_cat and sc >= 2.5
    ]

    return {
        "issue_category": best_cat,
        "confidence": confidence,
        "secondary_categories": secondary,
        "matched_keywords": sorted(set(k.lower() for k in matched[best_cat])),
        "classification_method": "rule-based",
        **meta,
    }


def classify_review_with_groq(
    text: str,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Classify a single review using Groq LLM with structured JSON output and fallback."""
    key = api_key or os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        return classify_review_rule_based(text)

    chosen_model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    try:
        from groq import Groq

        client = Groq(api_key=key)
        prompt = f"""Classify the following retail customer review into EXACTLY ONE primary category from:
{json.dumps(CATEGORIES)}

Also detect any secondary categories if the review clearly mentions multiple issues.
Return ONLY valid JSON with keys:
- "issue_category": one of the 5 exact category names above
- "confidence": float between 0 and 1
- "secondary_categories": list of any other applicable categories from the 5
- "reasoning": short 1-sentence reason

Review: \"\"\"{text}\"\"\""""

        response = client.chat.completions.create(
            model=chosen_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise retail customer review classification engine. Return only valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        parsed = json.loads(raw)
        cat = parsed.get("issue_category", "")
        if cat not in CATEGORIES:
            return classify_review_rule_based(text)

        meta = CATEGORY_METADATA[cat]
        sec = [c for c in parsed.get("secondary_categories", []) if c in CATEGORIES and c != cat]
        return {
            "issue_category": cat,
            "confidence": round(float(parsed.get("confidence", 0.9)), 2),
            "secondary_categories": sec,
            "matched_keywords": [],
            "reasoning": parsed.get("reasoning", ""),
            "classification_method": f"groq-llm ({chosen_model})",
            **meta,
        }
    except Exception:
        fallback = classify_review_rule_based(text)
        fallback["classification_method"] = "rule-based (llm-fallback)"
        return fallback


def classify_reviews_df(
    reviews_df: pd.DataFrame,
    orders_df: pd.DataFrame | None = None,
    use_llm_for_ambiguous: bool = False,
    api_key: str | None = None,
    model: str | None = None,
) -> pd.DataFrame:
    """Classify every review in reviews_df and enrich with order/product context."""
    df = reviews_df.copy()
    results: list[dict[str, Any]] = []

    for text in df["review_text"].astype(str):
        res = classify_review_rule_based(text)
        if use_llm_for_ambiguous and res["confidence"] < 0.75 and (api_key or os.getenv("GROQ_API_KEY")):
            res = classify_review_with_groq(text, api_key=api_key, model=model)
        results.append(res)

    meta_df = pd.DataFrame(results)
    keep_cols = [
        "issue_category",
        "sentiment",
        "severity",
        "confidence",
        "policy_source",
        "sla_action",
        "classification_method",
    ]
    out = pd.concat([df.reset_index(drop=True), meta_df[keep_cols].reset_index(drop=True)], axis=1)

    if orders_df is not None and not orders_df.empty:
        enrich_cols = [
            "order_id",
            "order_date",
            "city",
            "product_id",
            "product_name",
            "category",
            "channel",
            "status",
            "units",
            "discount_pct",
            "net_revenue_pkr",
            "warranty_months",
        ]
        available = [c for c in enrich_cols if c in orders_df.columns]
        out = out.merge(
            orders_df[available].rename(columns={"category": "product_category", "status": "order_status"}),
            on="order_id",
            how="left",
        )

    return out


def save_classified_reviews(
    classified_df: pd.DataFrame,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Persist classified reviews CSV cleanly to outputs/classified_reviews.csv."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    classified_df.to_csv(target, index=False, encoding="utf-8")
    return target


def get_classification_summary(classified_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize review counts, percentages, and severity by issue category."""
    if classified_df.empty:
        return pd.DataFrame()
    total = len(classified_df)
    rows = []
    for cat in CATEGORIES:
        sub = classified_df[classified_df["issue_category"] == cat]
        cnt = len(sub)
        meta = CATEGORY_METADATA[cat]
        rows.append(
            {
                "issue_category": cat,
                "count": cnt,
                "share_pct": round(cnt / total * 100.0, 2) if total else 0.0,
                "sentiment": meta["sentiment"],
                "severity": meta["severity"],
                "policy_source": meta["policy_source"],
                "avg_confidence": round(float(sub["confidence"].mean()), 3) if cnt else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("count", ascending=False).reset_index(drop=True)


def get_top_review_phrases(
    classified_df: pd.DataFrame,
    category: str | None = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return top recurring review texts overall or within a chosen category."""
    df = classified_df
    if category and category != "All":
        df = df[df["issue_category"] == category]
    if df.empty:
        return pd.DataFrame(columns=["review_text", "issue_category", "count", "share_pct"])

    grouped = (
        df.groupby(["review_text", "issue_category"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("count", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    grouped["share_pct"] = (grouped["count"] / len(df) * 100.0).round(2)
    return grouped


def run_classification_pipeline(
    data_dir: str | Path | None = None,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> tuple[pd.DataFrame, Path]:
    """End-to-end helper: clean dataset, classify all reviews, save CSV."""
    from src.data_pipeline import DEFAULT_DATA_DIR, clean_and_enrich_data

    bundle = clean_and_enrich_data(data_dir or DEFAULT_DATA_DIR)
    classified = classify_reviews_df(bundle.reviews, bundle.orders)
    saved = save_classified_reviews(classified, output_path)
    return classified, saved


if __name__ == "__main__":
    df_out, path = run_classification_pipeline()
    print(f"Saved {len(df_out)} classified reviews to {path}")
    print(get_classification_summary(df_out).to_string(index=False))
