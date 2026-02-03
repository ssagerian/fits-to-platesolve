import time
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS
from astropy.visualization import ZScaleInterval, ImageNormalize


ASTROMETRY_API_URL = "https://nova.astrometry.net/api"

def find_image_hdu_and_wcs(fits_path: Path):
    """
    Returns (hdu_index, data_array, wcs_or_none)
    - Picks the first HDU with 2D image data.
    - If celestial WCS exists in that HDU, returns it.
    """
    with fits.open(fits_path, memmap=False) as hdul:
        for i, hdu in enumerate(hdul):
            data = hdu.data
            if data is None:
                continue
            if not isinstance(data, np.ndarray):
                continue
            if data.ndim != 2:
                continue

            w = WCS(hdu.header)
            if w.has_celestial:
                return i, data, w
            else:
                return i, data, None

    raise RuntimeError("No 2D image HDU found in this FITS file.")


def wcs_center_radec_deg(wcs: WCS, shape):
    """
    Compute RA/Dec at the image center pixel using WCS.
    Returns (ra_deg, dec_deg)
    """
    ny, nx = shape
    x_center = (nx - 1) / 2.0
    y_center = (ny - 1) / 2.0
    ra_deg, dec_deg = wcs.pixel_to_world_values(x_center, y_center)
    return float(ra_deg), float(dec_deg)


def save_png_from_fits_data(data: np.ndarray, png_path: Path):
    """
    Save a viewable PNG with a robust stretch.
    - Uses ZScale for contrast
    - Handles NaNs/Infs
    """
    arr = np.asarray(data, dtype=np.float32)

    # Clean bad values
    finite = np.isfinite(arr)
    if not finite.any():
        raise RuntimeError("Image data contains no finite values (all NaN/Inf).")

    # Replace non-finite with median of finite to avoid display artifacts
    med = np.median(arr[finite])
    arr[~finite] = med

    # ZScale stretch (common astro default)
    interval = ZScaleInterval()
    vmin, vmax = interval.get_limits(arr)

    norm = ImageNormalize(vmin=vmin, vmax=vmax, clip=True)

    # Save PNG
    plt.figure(figsize=(8, 8))
    plt.imshow(arr, origin="lower", cmap="gray", norm=norm)
    plt.axis("off")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(png_path, bbox_inches="tight", pad_inches=0, dpi=200)
    plt.close()


# -------------------- Astrometry.net API helpers --------------------

def api_post(endpoint: str, payload: dict, session: requests.Session):
    url = f"{ASTROMETRY_API_URL}/{endpoint}"
    r = session.post(url, data=payload, timeout=60)
    r.raise_for_status()
    return r.json()


def api_get(url: str, session: requests.Session):
    r = session.get(url, timeout=60)
    r.raise_for_status()
    return r


def astrometry_login(api_key: str, session: requests.Session) -> str:
    """
    Returns session token string.
    """
    # The API expects: request-json=<json>
    req = {"apikey": api_key}
    resp = api_post("login", {"request-json": json.dumps(req)}, session)
    if resp.get("status") != "success":
        raise RuntimeError(f"Astrometry login failed: {resp}")
    return resp["session"]


def astrometry_upload(png_path: Path, session_token: str, session: requests.Session,
                      ra_hint=None, dec_hint=None, radius_deg=None):
    """
    Upload the PNG to astrometry.net.
    Optionally include RA/Dec hints to speed solving.
    Returns submission_id (int).
    """
    url = f"{ASTROMETRY_API_URL}/upload"

    # Optional solve hints
    # See: https://astrometry.net/doc/net/api.html
    opts = {"publicly_visible": "n"}  # keep private by default

    if ra_hint is not None and dec_hint is not None:
        opts["ra"] = str(ra_hint)
        opts["dec"] = str(dec_hint)
        # Search radius in degrees (e.g. 2 or 5 degrees)
        if radius_deg is not None:
            opts["radius"] = str(radius_deg)

    files = {"file": open(png_path, "rb")}
    data = {
        "request-json": json.dumps({
            "session": session_token,
            **opts
        })
    }

    r = session.post(url, data=data, files=files, timeout=120)
    r.raise_for_status()
    resp = r.json()

    if resp.get("status") != "success":
        raise RuntimeError(f"Upload failed: {resp}")

    sub_id = resp.get("subid")
    if sub_id is None:
        raise RuntimeError(f"Upload response missing subid: {resp}")

    return int(sub_id)


def astrometry_poll_submission(sub_id: int, session: requests.Session, poll_s=5, timeout_s=600):
    """
    Poll a submission until it yields at least one job id.
    Returns job_id (int).
    """
    url = f"{ASTROMETRY_API_URL}/submissions/{sub_id}"
    t0 = time.time()

    while True:
        resp = api_get(url, session).json()
        jobs = resp.get("jobs") or []
        # jobs list can contain None while queued
        jobs = [j for j in jobs if j is not None]
        if jobs:
            return int(jobs[0])

        if time.time() - t0 > timeout_s:
            raise TimeoutError("Timed out waiting for astrometry submission to create a job.")
        time.sleep(poll_s)


def astrometry_poll_job_solved(job_id: int, session: requests.Session, poll_s=10, timeout_s=1200):
    """
    Poll job status until solved or failure.
    Returns True if solved.
    """
    url = f"{ASTROMETRY_API_URL}/jobs/{job_id}"
    t0 = time.time()

    while True:
        resp = api_get(url, session).json()
        status = resp.get("status")

        if status == "success":
            return True
        if status == "failure":
            return False

        if time.time() - t0 > timeout_s:
            raise TimeoutError("Timed out waiting for astrometry job to solve.")
        time.sleep(poll_s)


def astrometry_download_annotated(job_id: int, out_path: Path, session: requests.Session, full: bool = True):
    """
    Download the annotated solution image.
    full=True -> annotated_full (hi-res)
    full=False -> annotated_display
    """
    kind = "annotated_full" if full else "annotated_display"
    url = f"https://nova.astrometry.net/{kind}/{job_id}"
    r = session.get(url, timeout=120)
    r.raise_for_status()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(r.content)


def astrometry_get_calibration(job_id: int, session: requests.Session):
    """
    Returns calibration JSON (center_ra, center_dec, pixscale, orientation, etc.)
    """
    url = f"{ASTROMETRY_API_URL}/jobs/{job_id}/calibration"
    return api_get(url, session).json()


def astrometry_download_wcs_fits(job_id: int, out_path: Path, session: requests.Session):
    """
    Downloads the WCS FITS file solution for the job (wcs.fits).
    """
    url = f"https://nova.astrometry.net/wcs_file/{job_id}"
    r = api_get(url, session)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(r.content)


# -------------------- Main workflow --------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Extract RA/Dec from FITS (if WCS exists), render PNG, and plate-solve via astrometry.net.")
    parser.add_argument("fits_file", type=str, help="Path to the FITS file to solve.")
    parser.add_argument("--api-key", type=str, required=True, help="Your astrometry.net API key.")
    parser.add_argument("--out-dir", type=str, default="solve_output", help="Output directory for PNG and solution files.")
    parser.add_argument("--hint-radius-deg", type=float, default=5.0, help="Search radius (deg) if RA/Dec hint is available.")
    args = parser.parse_args()

    fits_path = Path(args.fits_file)
    if not fits_path.exists():
        raise SystemExit(f"FITS file not found: {fits_path}")

    out_dir = Path(args.out_dir)
    png_path = out_dir / (fits_path.stem + ".png")
    wcs_out_path = out_dir / (fits_path.stem + ".wcs.fits")

    # 1) Load FITS + WCS
    hdu_index, data, wcs = find_image_hdu_and_wcs(fits_path)
    print(f"Using HDU {hdu_index} for image data. shape={data.shape}, dtype={data.dtype}")

    ra_hint = dec_hint = None
    if wcs is not None:
        ra_hint, dec_hint = wcs_center_radec_deg(wcs, data.shape)
        print(f"Header celestial WCS found. Center (deg): RA={ra_hint:.6f}, Dec={dec_hint:.6f}")
    else:
        print("No celestial WCS in header for that HDU. Proceeding without RA/Dec hint.")

    # 2) Render PNG
    save_png_from_fits_data(data, png_path)
    print(f"Saved PNG: {png_path}")

    # 3) Login + Upload + Solve
    sess = requests.Session()
    token = astrometry_login(args.api_key, sess)
    print("Logged in to astrometry.net.")

    sub_id = astrometry_upload(
        png_path,
        token,
        sess,
        ra_hint=ra_hint,
        dec_hint=dec_hint,
        radius_deg=args.hint_radius_deg if (ra_hint is not None and dec_hint is not None) else None
    )
    print(f"Uploaded. Submission ID: {sub_id}")

    job_id = astrometry_poll_submission(sub_id, sess)
    print(f"Job created: {job_id}")

    solved = astrometry_poll_job_solved(job_id, sess)
    if not solved:
        print("Solve failed.")
        return

    print("Solved!")
    annotated_path = out_dir / (fits_path.stem + ".annotated_full.jpg")
    astrometry_download_annotated(job_id, annotated_path, sess, full=True)
    print(f"Downloaded annotated image: {annotated_path}")

    # 4) Fetch calibration + WCS
    cal = astrometry_get_calibration(job_id, sess)
    if cal:
        print("Calibration:")
        for k in ["ra", "dec", "radius", "pixscale", "orientation"]:
            if k in cal:
                print(f"  {k}: {cal[k]}")
    else:
        print("No calibration JSON returned (unexpected, but not fatal).")

    astrometry_download_wcs_fits(job_id, wcs_out_path, sess)
    print(f"Downloaded WCS FITS: {wcs_out_path}")
    # annotated_url = f"https://nova.astrometry.net/annotated_full/{job_id}"
    # annotated_path = out_dir / (fits_path.stem + ".annotated_full.jpg")
    #
    # download_with_retry(annotated_url, annotated_path, sess)
    # print(f"Downloaded annotated image: {annotated_path}")


def download_with_retry(
    url: str,
    out_path: Path,
    session: requests.Session,
    retries: int = 5,
    delay_s: float = 3.0,
):
    """
    Download a file with simple retries.
    Verifies content-type looks like an image.
    """
    last_err = None

    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, timeout=120)
            r.raise_for_status()

            ctype = r.headers.get("Content-Type", "").lower()
            if not ctype.startswith("image/"):
                raise RuntimeError(f"Unexpected Content-Type: {ctype}")

            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(r.content)
            return  # success

        except Exception as e:
            last_err = e
            if attempt < retries:
                print(f"Annotated image not ready (attempt {attempt}/{retries}), retrying in {delay_s}s...")
                time.sleep(delay_s)

    raise RuntimeError(f"Failed to download annotated image after {retries} attempts: {last_err}")

if __name__ == "__main__":
    main()
