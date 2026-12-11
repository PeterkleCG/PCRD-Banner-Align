"""
banner_align.py - ปรับมุม/ขนาด/ตำแหน่งของภาพหลัก (still) ให้ตรงกับ Banner
แล้วใช้แทนพื้นหลังของ Banner ได้

ใช้งาน:
  python banner_align.py still.png banner.png                 # -> aligned_<banner>.png (ขนาดเท่า banner)
  python banner_align.py still.png banner.png --scale 4       # ส่งออกความละเอียดสูง 4 เท่าของ banner
  python banner_align.py still.png banner.png --composite     # วางข้อความ/กรอบของ banner ทับภาพคมชัดให้ด้วย
  python banner_align.py still.png banner.png --erase mask.png --scale 4   # ลบข้อความตาม mask
  python banner_align.py still.png banner.png --debug         # บันทึกภาพ match เพื่อตรวจสอบ

ต้องติดตั้ง:  pip install opencv-python numpy
"""
import argparse, os, sys
import cv2
import numpy as np


def load(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"เปิดไฟล์ไม่ได้ / cannot open: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def estimate_transform(still_bgr, banner_bgr, debug_path=None):
    """หา affine transform จาก still -> banner
    banner บางแบบถูกบีบแนวนอน (เช่น ภาพกว้างถูกเก็บเป็น 256x256) จึงลองยืดความกว้างหลายค่า
    แล้วเลือกผลที่ inlier มากสุด"""
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.02)
    ks, ds = sift.detectAndCompute(cv2.cvtColor(still_bgr, cv2.COLOR_BGR2GRAY), None)
    g_b = cv2.cvtColor(banner_bgr, cv2.COLOR_BGR2GRAY)
    if ds is None:
        raise RuntimeError("หา feature ไม่พอ / not enough features")
    best = None
    up = 4
    for wide in (1.0, 1.4, 1.9, 2.4):
        fx, fy = up * wide, up
        kb, db = sift.detectAndCompute(cv2.resize(g_b, None, fx=fx, fy=fy, interpolation=cv2.INTER_CUBIC), None)
        if db is None:
            continue
        raw = cv2.BFMatcher().knnMatch(ds, db, k=2)
        good = [p[0] for p in raw if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(good) < 6:
            continue
        src = np.float32([ks[m.queryIdx].pt for m in good])
        dst = np.float32([kb[m.trainIdx].pt for m in good]) / np.float32([fx, fy])
        M, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5,
                                      maxIters=20000, confidence=0.999)
        if M is not None and (best is None or inl.sum() > best[0]):
            best = (int(inl.sum()), M, len(good), kb, good, inl, fx, fy)
    if best is None or best[0] < 15:
        raise RuntimeError("จัดภาพไม่สำเร็จ (ภาพอาจไม่ใช่ต้นฉบับเดียวกัน) / alignment failed")
    n, M, total, kb, good, inl, fx, fy = best
    print(f"matches={total} inliers={n}  scale x={np.hypot(M[0,0], M[1,0]):.4f} y={np.hypot(M[0,1], M[1,1]):.4f}")
    if debug_path:
        vis = cv2.drawMatches(still_bgr, ks, cv2.resize(banner_bgr, None, fx=fx, fy=fy), kb,
                              [m for m, k in zip(good, inl.ravel()) if k], None,
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(debug_path, vis)
    return M


def refine_ecc(still_bgr, banner_bgra, M, affine=True):
    """ปรับละเอียดด้วย ECC (ใช้เฉพาะพื้นที่ภาพคน ไม่รวมข้อความ/กรอบ) คืนค่า matrix still->banner 3x3"""
    bh, bw = banner_bgra.shape[:2]
    Mf = np.vstack([M, [0, 0, 1]])
    B = cv2.cvtColor(banner_bgra[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    pre = cv2.warpAffine(still_bgr, M, (bw, bh), flags=cv2.INTER_AREA)
    P = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    # mask: เอาเฉพาะส่วนที่ทึบแสง และตัดโซนล่าง-ซ้ายที่เป็นข้อความ/กรอบ (ปรับได้ตามชนิด banner)
    m = np.zeros((bh, bw), np.uint8)
    m[: int(bh * 0.59), int(bw * 0.43):] = 1
    m[int(bh * 0.59): int(bh * 0.78), int(bw * 0.66):] = 1
    m &= (banner_bgra[..., 3] > 200).astype(np.uint8)
    w = np.eye(2, 3, dtype=np.float32)
    try:
        cc, w = cv2.findTransformECC(
            cv2.GaussianBlur(B, (0, 0), 1.5), cv2.GaussianBlur(P, (0, 0), 1.5), w,
            cv2.MOTION_AFFINE if affine else cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 1000, 1e-8), m, 5)
        print(f"ECC correlation={cc:.3f}")
    except cv2.error as e:
        print("ECC ไม่สำเร็จ ใช้ผล SIFT แทน:", str(e)[:60])
        return Mf
    return np.linalg.inv(np.vstack([w, [0, 0, 1]])) @ Mf


def erase_text(still, banner, T, mask, scale=1.0):
    """ลบข้อความตาม mask (ขนาดเท่า banner): 255 = เติมด้วยภาพจาก still, 128 = ทำให้โปร่งใส, 0 = คงเดิม
    ส่วนอื่นของ banner (ดาว กรอบ ฯลฯ) ไม่ถูกแตะ"""
    bh, bw = banner.shape[:2]
    if mask.shape[:2] != (bh, bw):
        raise RuntimeError("ขนาด mask ต้องเท่ากับ banner / mask size must equal banner size")
    W, H = int(round(bw * scale)), int(round(bh * scale))
    M = (np.diag([scale, scale, 1.0]) @ T)[:2]
    B = cv2.resize(banner, (W, H), interpolation=cv2.INTER_CUBIC)
    S = cv2.warpAffine(still[..., :3], M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    # เกลี่ยขอบบริเวณที่ still ครอบคลุมไม่ถึง
    cov = cv2.warpAffine(np.ones(still.shape[:2], np.float32), M, (W, H))
    c = np.clip(cv2.distanceTransform((cov > 0.99).astype(np.uint8), cv2.DIST_L2, 5) / (14 * scale), 0, 1)[..., None]
    S = (S * c + cv2.GaussianBlur(S, (0, 0), 5 * scale) * (1 - c)).astype(np.float32)

    up = lambda m: cv2.resize(m.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_LINEAR) > 127
    fill = up((mask > 192))
    clear = up((mask > 64) & (mask <= 192))
    out = B.copy()
    if fill.any():
        # ปรับสีภาพ still ให้กลืนกับ banner รอบ ๆ บริเวณที่ลบ (ไม่อ้างอิงสีทองของกรอบ/ดาว)
        k = int(6 * scale) | 1
        f8 = fill.astype(np.uint8)
        ring = cv2.dilate(f8, np.ones((k, k), np.uint8)) > 0
        hsv = cv2.cvtColor(B[..., :3], cv2.COLOR_BGR2HSV)
        gold = (hsv[..., 0] > 10) & (hsv[..., 0] < 35) & (hsv[..., 1] > 90)
        w = (ring & ~fill & ~clear & (B[..., 3] > 250) & ~gold).astype(np.float32)
        diff = np.clip(B[..., :3].astype(np.float32) - S, -90, 90)
        off = np.zeros_like(diff)
        for sig in (24, 12, 6, 3, 1.5):
            num = cv2.GaussianBlur(diff * w[..., None], (0, 0), sig * scale)
            den = cv2.GaussianBlur(w, (0, 0), sig * scale)
            t = np.clip(den / 0.08, 0, 1)[..., None]
            off = off * (1 - t) + num / np.maximum(den, 1e-6)[..., None] * t
        al = (cv2.GaussianBlur(f8.astype(np.float32), (0, 0), 0.5 * scale))[..., None]
        out[..., :3] = np.clip(out[..., :3] * (1 - al) + np.clip(S + off, 0, 255) * al, 0, 255).astype(np.uint8)
        out[..., 3][fill] = 255
    soft = cv2.GaussianBlur(clear.astype(np.float32), (0, 0), 0.6 * scale)  # ขอบโปร่งใสแบบนุ่ม
    out[..., 3] = (out[..., 3] * (1 - soft)).astype(np.uint8)
    return out


def align(still, banner, scale=1.0, refine=True, affine=True, composite=False, debug_path=None, erase=None):
    """ฟังก์ชันหลักสำหรับเรียกจากโปรแกรม GUI: รับภาพ BGRA คืนภาพ BGRA ที่จัดแล้ว"""
    bh, bw = banner.shape[:2]
    M = estimate_transform(still[..., :3], banner[..., :3], debug_path)
    T = refine_ecc(still[..., :3], banner, M, affine=affine) if refine else np.vstack([M, [0, 0, 1]])
    if erase is not None and erase.any():
        return erase_text(still, banner, T, erase, scale)
    M3 = np.diag([scale, scale, 1.0]) @ T
    W, H = int(round(bw * scale)), int(round(bh * scale))
    out = cv2.warpAffine(still, M3[:2], (W, H), flags=cv2.INTER_LANCZOS4,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    if composite:
        ref = cv2.resize(out, (bw, bh), interpolation=cv2.INTER_AREA)
        diff = cv2.absdiff(ref[..., :3], banner[..., :3]).max(axis=2)
        mask = (diff > 40).astype(np.uint8) * 255
        mask = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8))
        mask = cv2.resize(cv2.GaussianBlur(mask, (3, 3), 0), (W, H))
        ban_up = cv2.resize(banner, (W, H), interpolation=cv2.INTER_CUBIC)
        al = (mask.astype(np.float32) / 255.0)[..., None]
        out = (out * (1 - al) + ban_up * al).astype(np.uint8)
        out[..., 3] = np.maximum(out[..., 3], ban_up[..., 3])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("still")
    ap.add_argument("banner")
    ap.add_argument("-o", "--out")
    ap.add_argument("--scale", type=float, default=1.0, help="คูณขนาดผลลัพธ์ (เช่น 4 = 1024x1024 จาก banner 256)")
    ap.add_argument("--composite", action="store_true",
                    help="วางส่วนของ banner ที่ไม่ใช่ภาพ (ข้อความ/กรอบ) ทับบนภาพที่จัดแล้ว")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--erase", help="ไฟล์ mask ลบข้อความ (ขาว=เติมภาพ, เทา=โปร่งใส, ดำ=คงเดิม)")
    ap.add_argument("--no-refine", action="store_true", help="ข้ามการปรับละเอียด ECC (ได้แค่หมุน+ย่อขยาย)")
    ap.add_argument("--rigid", action="store_true", help="ECC แบบไม่บิดภาพ (หมุน+เลื่อนเท่านั้น)")
    a = ap.parse_args()

    still = load(a.still)
    banner = load(a.banner)
    base = os.path.splitext(os.path.basename(a.banner))[0]
    out = a.out or f"aligned_{base}.png"
    mask = None
    if a.erase:
        mask = cv2.imread(a.erase, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"เปิด mask ไม่ได้ / cannot open: {a.erase}")
    aligned = align(still, banner, scale=a.scale, refine=not a.no_refine, affine=not a.rigid,
                    composite=a.composite, debug_path=f"debug_{base}.png" if a.debug else None, erase=mask)

    cv2.imwrite(out, aligned)
    print("บันทึก:", out)


if __name__ == "__main__":
    main()
