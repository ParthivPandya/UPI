"""Lightweight offline split leakage checks for text/documents and image datasets."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field


class ModalitySplitAuditReport(BaseModel):
    """Structured leakage report for non-tabular text/image train-vs-test splits."""

    modality: str
    passed: bool
    has_failures: bool
    train_count: int
    test_count: int
    train_inspected_count: int = 0
    train_uninspected_count: int = 0
    test_inspected_count: int = 0
    test_uninspected_count: int = 0
    perceptual_status: Literal["EVALUATED", "PARTIAL", "NOT_EVALUATED"] = "EVALUATED"
    perceptual_reason: str | None = None
    exact_overlap_count: int = 0
    near_duplicate_count: int = 0
    group_overlap_count: int = 0
    within_train_duplicate_count: int = 0
    sample_matches: list[dict[str, Any]] = Field(default_factory=list)
    summary: str


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _char_shingles(text: str, k: int = 5) -> set[int]:
    if len(text) < k:
        return {hash(text)}
    # Stable 64-bit blake2b shingle hashes (process-independent, fast)
    return {
        int.from_bytes(hashlib.blake2b(text[i : i + k].encode("utf-8"), digest_size=8).digest(), "little")
        for i in range(len(text) - k + 1)
    }


def audit_text_splits(
    train_texts: list[str] | Any,
    test_texts: list[str] | Any,
    *,
    train_groups: list[Any] | Any | None = None,
    test_groups: list[Any] | Any | None = None,
    shingle_size: int = 5,
    jaccard_warn: float = 0.70,
    jaccard_fail: float = 0.88,
    max_compare: int = 1000,
) -> ModalitySplitAuditReport:
    """
    Detect exact duplicates, near-duplicate shingled documents (Jaccard similarity),
    and subject/author group overlap between text train and test splits.
    """
    tr_list = [str(t) for t in train_texts]
    te_list = [str(t) for t in test_texts]

    tr_norm = [_normalize_text(t) for t in tr_list]
    te_norm = [_normalize_text(t) for t in te_list]
    within_dup = len(tr_norm) - len(set(tr_norm))

    tr_set = set(tr_norm)
    exact_hits = [i for i, t in enumerate(te_norm) if t in tr_set]

    near_hits: list[dict[str, Any]] = []
    tr_sub = tr_norm[:max_compare]
    te_sub = te_norm[:max_compare]
    tr_shingles = [_char_shingles(t, k=shingle_size) for t in tr_sub]
    te_exact_set = set(exact_hits)

    for j, t_te in enumerate(te_sub):
        if j in te_exact_set or not t_te:
            continue
        sh_te = _char_shingles(t_te, k=shingle_size)
        if not sh_te:
            continue
        best_jac = 0.0
        best_i = -1
        for i, sh_tr in enumerate(tr_shingles):
            if not sh_tr:
                continue
            inter = len(sh_te & sh_tr)
            if inter == 0:
                continue
            jac = inter / max(1, len(sh_te | sh_tr))
            if jac > best_jac:
                best_jac = jac
                best_i = i
        if best_jac >= jaccard_warn:
            near_hits.append({"test_idx": j, "train_idx": best_i, "jaccard": round(best_jac, 4)})

    grp_ov = 0
    if train_groups is not None and test_groups is not None:
        g_tr = set(map(str, train_groups))
        g_te = set(map(str, test_groups))
        grp_ov = len(g_tr & g_te)

    high_near = [h for h in near_hits if h["jaccard"] >= jaccard_fail]
    has_fail = bool(exact_hits or high_near or grp_ov > 0)
    uninspected_tr = max(0, len(tr_list) - len(tr_sub))
    uninspected_te = max(0, len(te_list) - len(te_sub))
    perc_status: Literal["EVALUATED", "PARTIAL", "NOT_EVALUATED"] = (
        "PARTIAL" if (uninspected_tr > 0 or uninspected_te > 0) else "EVALUATED"
    )
    perc_reason = (
        f"Shingled near-duplicate check compared first {len(tr_sub)}/{len(tr_list)} train and {len(te_sub)}/{len(te_list)} test texts (exact hash ran on all rows)."
        if perc_status == "PARTIAL"
        else None
    )
    passed = not has_fail and len(near_hits) == 0 and within_dup == 0 and perc_status == "EVALUATED"
    summary = (
        f"Text split audit {'FAIL' if has_fail else ('WARN' if near_hits or within_dup or perc_status != 'EVALUATED' else 'PASS')}: "
        f"exact_overlap={len(exact_hits)}, near_duplicates={len(near_hits)}, "
        f"group_overlap={grp_ov}, within_train_dups={within_dup}, perceptual={perc_status}."
    )
    return ModalitySplitAuditReport(
        modality="text",
        passed=passed,
        has_failures=has_fail,
        train_count=len(tr_list),
        test_count=len(te_list),
        train_inspected_count=len(tr_sub),
        train_uninspected_count=uninspected_tr,
        test_inspected_count=len(te_sub),
        test_uninspected_count=uninspected_te,
        perceptual_status=perc_status,
        perceptual_reason=perc_reason,
        exact_overlap_count=len(exact_hits),
        near_duplicate_count=len(near_hits),
        group_overlap_count=grp_ov,
        within_train_duplicate_count=within_dup,
        sample_matches=near_hits[:10],
        summary=summary,
    )


def _image_to_gray_array(img: Any) -> tuple[np.ndarray | None, str | None]:
    if isinstance(img, (str, Path)):
        p = Path(img)
        if not p.exists():
            return None, "missing_file"
        try:
            from PIL import Image  # optional

            with Image.open(p) as im:
                return np.asarray(im.convert("L"), dtype=np.float32), None
        except ImportError:
            return None, "pillow_not_installed"
        except (OSError, ValueError):
            return None, "image_decode_failed"
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.ndim == 1:
        side = max(9, int(np.sqrt(len(arr))))
        pad = np.zeros(side * side, dtype=np.float32)
        pad[: min(len(arr), len(pad))] = arr[: min(len(arr), len(pad))]
        arr = pad.reshape(side, side)
    return arr, None


def _compute_dhash64(gray: np.ndarray) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) using only NumPy."""
    h, w = gray.shape
    row_idx = np.linspace(0, max(0, h - 1), num=8, dtype=int)
    col_idx = np.linspace(0, max(0, w - 1), num=9, dtype=int)
    resized = gray[np.ix_(row_idx, col_idx)]
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten().astype(np.uint64)
    val = 0
    for bit_idx, b in enumerate(bits):
        if b:
            val |= 1 << bit_idx
    return int(val)


def _exact_img_digest(img: Any) -> str:
    if isinstance(img, (str, Path)) and Path(img).exists():
        return hashlib.sha256(Path(img).read_bytes()).hexdigest()
    arr = np.ascontiguousarray(np.asarray(img))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def audit_image_splits(
    train_images: list[Any] | np.ndarray,
    test_images: list[Any] | np.ndarray,
    *,
    train_groups: list[Any] | Any | None = None,
    test_groups: list[Any] | Any | None = None,
    dhash_distance_fail: int = 2,
    dhash_distance_warn: int = 5,
    max_compare: int = 1000,
) -> ModalitySplitAuditReport:
    """
    Detect exact pixel/file overlaps, perceptual near-duplicates (64-bit dHash Hamming distance),
    and subject/patient/camera group overlap across train and test image splits.
    """
    tr_seq = list(train_images) if not isinstance(train_images, np.ndarray) or train_images.ndim == 0 else [train_images[i] for i in range(len(train_images))]
    te_seq = list(test_images) if not isinstance(test_images, np.ndarray) or test_images.ndim == 0 else [test_images[i] for i in range(len(test_images))]

    tr_digests = [_exact_img_digest(im) for im in tr_seq]
    te_digests = [_exact_img_digest(im) for im in te_seq]
    within_dup = len(tr_digests) - len(set(tr_digests))
    tr_dset = set(tr_digests)
    exact_hits = [j for j, d in enumerate(te_digests) if d in tr_dset]
    exact_set = set(exact_hits)

    tr_sub = tr_seq[:max_compare]
    te_sub = te_seq[:max_compare]
    decode_errors: list[str] = []
    tr_hashes: list[int | None] = []
    for im in tr_sub:
        g, err = _image_to_gray_array(im)
        if err and err not in decode_errors:
            decode_errors.append(err)
        tr_hashes.append(_compute_dhash64(g) if g is not None else None)
    te_hashes: list[int | None] = []
    for im in te_sub:
        g, err = _image_to_gray_array(im)
        if err and err not in decode_errors:
            decode_errors.append(err)
        te_hashes.append(_compute_dhash64(g) if g is not None else None)

    evaluated_tr = sum(1 for h in tr_hashes if h is not None)
    evaluated_te = sum(1 for h in te_hashes if h is not None)
    uninspected_tr = max(0, len(tr_seq) - evaluated_tr)
    uninspected_te = max(0, len(te_seq) - evaluated_te)

    near_matches: list[dict[str, Any]] = []
    for j, th in enumerate(te_hashes):
        if j in exact_set or th is None:
            continue
        best_dist = 64
        best_i = -1
        for i, rh in enumerate(tr_hashes):
            if rh is None:
                continue
            dist = (th ^ rh).bit_count()
            if dist < best_dist:
                best_dist = dist
                best_i = i
        if best_dist <= dhash_distance_warn:
            near_matches.append({"test_idx": j, "train_idx": best_i, "hamming_distance": best_dist})

    grp_ov = 0
    if train_groups is not None and test_groups is not None:
        grp_ov = len(set(map(str, train_groups)) & set(map(str, test_groups)))

    severe_near = [m for m in near_matches if m["hamming_distance"] <= dhash_distance_fail]
    has_fail = bool(exact_hits or severe_near or grp_ov > 0)
    if (len(tr_seq) > 0 and evaluated_tr == 0) or (len(te_seq) > 0 and evaluated_te == 0):
        perc_status: Literal["EVALUATED", "PARTIAL", "NOT_EVALUATED"] = "NOT_EVALUATED"
        perc_reason = f"Perceptual dHash marked NOT_EVALUATED ({', '.join(decode_errors) or 'decoding unavailable'}); byte SHA-256 overlap still evaluated."
    elif uninspected_tr > 0 or uninspected_te > 0:
        perc_status = "PARTIAL"
        perc_reason = f"Perceptual dHash evaluated {evaluated_tr}/{len(tr_seq)} train and {evaluated_te}/{len(te_seq)} test images."
    else:
        perc_status = "EVALUATED"
        perc_reason = None

    passed = not has_fail and len(near_matches) == 0 and within_dup == 0 and perc_status == "EVALUATED"
    summary = (
        f"Image split audit {'FAIL' if has_fail else ('WARN' if near_matches or within_dup or perc_status != 'EVALUATED' else 'PASS')}: "
        f"exact_overlap={len(exact_hits)}, perceptual_near_duplicates={len(near_matches)}, "
        f"group_overlap={grp_ov}, within_train_dups={within_dup}, perceptual={perc_status}."
    )
    return ModalitySplitAuditReport(
        modality="image",
        passed=passed,
        has_failures=has_fail,
        train_count=len(tr_seq),
        test_count=len(te_seq),
        train_inspected_count=evaluated_tr,
        train_uninspected_count=uninspected_tr,
        test_inspected_count=evaluated_te,
        test_uninspected_count=uninspected_te,
        perceptual_status=perc_status,
        perceptual_reason=perc_reason,
        exact_overlap_count=len(exact_hits),
        near_duplicate_count=len(near_matches),
        group_overlap_count=grp_ov,
        within_train_duplicate_count=within_dup,
        sample_matches=near_matches[:10],
        summary=summary,
    )
