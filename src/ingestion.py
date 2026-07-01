"""
src/ingestion.py
================
Data acquisition layer.

Functions
---------
load_catalog(csv_path, tmag_limit)
    Parse the TIC catalog CSV and return a filtered list of TIC IDs.

fetch_light_curve(tic_id, mission, exptime, sector)
    Download a TESS light curve from MAST via lightkurve and return a
    stitched ``lightkurve.LightCurve`` object.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import lightkurve as lk
from lightkurve import LightCurve

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Catalog loading
# ---------------------------------------------------------------------------


def _arr(col):
    """Extract plain numpy array from Quantity, MaskedNDArray, or ndarray."""
    import numpy as np
    if col is None:
        return np.array([])
    if hasattr(col, 'value'):
        return np.asarray(col.value, dtype=float)
    if hasattr(col, 'filled'):
        return np.asarray(col.filled(np.nan), dtype=float)
    return np.asarray(col, dtype=float)


def load_catalog(
    csv_path: str | Path,
    tmag_limit: float = 13.0,
    luminosity_class: Optional[str] = None,
) -> pd.DataFrame:
    """
    Parse a TIC catalog CSV and return a filtered DataFrame.

    Parameters
    ----------
    csv_path : str or Path
        Path to the catalog CSV. Expected columns include ``TIC_ID`` and
        ``Tmag``; other columns are preserved as metadata.
    tmag_limit : float
        Maximum TESS magnitude to include (fainter stars yield poor SNR).
    luminosity_class : str, optional
        If provided, filter rows where the ``luminosity`` column equals this
        value (e.g. ``"dwarf"``).

    Returns
    -------
    pd.DataFrame
        Filtered catalog with at least columns ``TIC_ID``, ``Tmag``.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Catalog not found: {csv_path}")

    df = pd.read_csv(csv_path, comment="#")

    # Normalise column names
    df.columns = [c.strip() for c in df.columns]
    if "TIC_ID" not in df.columns:
        raise ValueError("Catalog must contain a 'TIC_ID' column.")

    # Apply brightness cut
    if "Tmag" in df.columns:
        df = df[df["Tmag"] <= tmag_limit]

    # Optional luminosity class filter
    if luminosity_class and "luminosity" in df.columns:
        df = df[df["luminosity"].str.lower() == luminosity_class.lower()]

    df = df.dropna(subset=["TIC_ID"])
    df["TIC_ID"] = df["TIC_ID"].astype(int)

    logger.info("Loaded catalog: %d targets after filtering (Tmag ≤ %.1f).",
                len(df), tmag_limit)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Light-curve download
# ---------------------------------------------------------------------------

def fetch_light_curve(
    tic_id: int,
    mission: str = "TESS",
    exptime: int = 120,          # 2-minute cadence by default
    sector: Optional[int] = None,
    max_retries: int = 3,
    retry_delay: float = 5.0,
) -> Optional[LightCurve]:
    """
    Download a TESS light curve for a given TIC ID from MAST.

    The function searches for SPOC-pipeline products first; if none are
    found it falls back to any available 2-min cadence product.  All
    sectors are downloaded and stitched into a single ``LightCurve``.

    Parameters
    ----------
    tic_id : int
        TESS Input Catalog identifier.
    mission : str
        Passed directly to ``lightkurve.search_lightcurve``.
    exptime : int
        Exposure time in seconds (120 = 2-min, 600 = 10-min, 1800 = 30-min).
    sector : int, optional
        Restrict download to a single TESS sector.
    max_retries : int
        Number of download attempts before giving up.
    retry_delay : float
        Seconds to wait between retries.

    Returns
    -------
    lightkurve.LightCurve or None
        Stitched light curve, or ``None`` if download failed.
    """
    search_kwargs: dict = {"mission": mission}
    if sector is not None:
        search_kwargs["sector"] = sector

    # Try SPOC author first, then any author
    for author in ("SPOC", None):
        if author:
            search_kwargs["author"] = author
        else:
            search_kwargs.pop("author", None)

        for attempt in range(1, max_retries + 1):
            try:
                logger.info(
                    "Searching TIC %d (author=%s, attempt=%d/%d)...",
                    tic_id, author or "any", attempt, max_retries,
                )
                results = lk.search_lightcurve(
                    f"TIC {tic_id}", exptime=exptime, **search_kwargs
                )
                if len(results) == 0:
                    logger.warning("No results for TIC %d (author=%s).", tic_id, author)
                    break  # Try next author

                # Download all sectors and stitch
                lc_collection = results.download_all()
                if lc_collection is None or len(lc_collection) == 0:
                    logger.warning("Download returned empty collection for TIC %d.", tic_id)
                    break

                # Stitch sectors together
                lc: LightCurve = lc_collection.stitch()
                lc.meta["TIC_ID"] = tic_id
                logger.info(
                    "TIC %d: downloaded %d sector(s), %.0f data points, "
                    "time span %.1f days.",
                    tic_id,
                    len(lc_collection),
                    len(lc),
                    float(np.ptp(_arr(lc.time))) if len(lc) > 1 else 0.0,
                )
                return lc

            except Exception as exc:
                logger.warning(
                    "TIC %d attempt %d/%d failed: %s", tic_id, attempt, max_retries, exc
                )
                if attempt < max_retries:
                    time.sleep(retry_delay)

    logger.error("Could not fetch light curve for TIC %d after all attempts.", tic_id)
    return None
