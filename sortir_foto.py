"""
=============================================================
  SORTIR FOTO BERDASARKAN WAJAH (Face Clustering)
=============================================================
  Script ini mendeteksi wajah dalam kumpulan foto, 
  mengelompokkan wajah yang mirip, lalu menyalin foto 
  ke folder per orang. Hasilnya berupa folder terorganisir 
  dan file laporan ringkasan.

  Dependensi:
    pip install -r requirements.txt

  Cara pakai:
    python sortir_foto.py --input <folder_foto>
    python sortir_foto.py --input <folder_foto> --output <folder_output>
    python sortir_foto.py --input <folder_foto> --tolerance 0.6
=============================================================
"""

import os
import sys
import re
import argparse
import shutil
import time
import warnings
from datetime import datetime
from collections import defaultdict

import numpy as np
from sklearn.cluster import DBSCAN

# Suppress TensorFlow & DeepFace verbose logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")


# ─── Konstanta ────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
DEFAULT_TOLERANCE = 1.0        # Jarak maks antar wajah untuk dianggap sama
DEFAULT_OUTPUT_DIR = "hasil_sortir"

# Kategori klasifikasi untuk foto tanpa wajah
CATEGORY_KEYWORDS = {
    "Pemandangan": [
        "mountain", "lake", "ocean", "sea", "beach", "forest", "valley", "cliff",
        "volcano", "sunset", "sunrise", "landscape", "sky", "cloud", "river",
        "waterfall", "field", "meadow", "hill", "island", "coast", "shore",
        "alp", "promontory", "seashore", "lakeside", "sandbar"
    ],
    "Makanan": [
        "food", "pizza", "burger", "sushi", "cake", "bread", "soup", "salad",
        "pasta", "rice", "noodle", "fruit", "meat", "cheese", "sandwich",
        "ice_cream", "chocolate", "coffee", "tea", "plate", "bowl", "cup",
        "restaurant", "dining", "bakery", "grocery", "menu", "espresso",
        "carbonara", "guacamole", "burrito", "hotdog", "pretzel", "bagel",
        "cheeseburger", "trifle", "potpie"
    ],
    "Dokumen": [
        "document", "paper", "book", "letter", "envelope", "notebook",
        "binder", "page", "text", "newspaper", "magazine", "comic",
        "web_site", "screen", "monitor"
    ],
    "Desain": [
        "painting", "art", "drawing", "sketch", "illustration", "poster",
        "comic", "abstract", "pattern", "design", "quilt", "jigsaw_puzzle",
        "crossword", "canvas"
    ],
}
REPORT_FILENAME = "laporan_sortir.txt"

# Warna terminal
class Color:
    HEADER  = "\033[95m"
    BLUE    = "\033[94m"
    CYAN    = "\033[96m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    RED     = "\033[91m"
    BOLD    = "\033[1m"
    END     = "\033[0m"


def banner():
    """Tampilkan banner aplikasi."""
    print(f"""
{Color.CYAN}{Color.BOLD}╔══════════════════════════════════════════════════╗
║       📸  SORTIR FOTO BERDASARKAN WAJAH  📸      ║
║          Face Clustering & Grouping Tool          ║
╚══════════════════════════════════════════════════╝{Color.END}
""")


def get_image_files(input_dir: str) -> list:
    """Ambil semua file gambar dari folder input (termasuk subfolder)."""
    image_files = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                image_files.append(os.path.join(root, f))
    return sorted(image_files)


def detect_faces(image_files: list) -> tuple:
    """
    Deteksi wajah di semua gambar menggunakan DeepFace.
    Hanya ambil wajah TERBESAR per foto agar setiap foto hanya masuk 1 grup.
    
    Returns:
        encodings  : list of face embedding arrays (1 per foto)
        labels     : list of file paths (1 per foto)
        no_face    : list of file paths tanpa wajah terdeteksi
        errors     : list of (filepath, error_msg) tuples
    """
    # Import di sini supaya loading message muncul setelah banner
    print(f"\n{Color.BLUE}⏳ Memuat model deteksi wajah (pertama kali agak lama)...{Color.END}")
    from deepface import DeepFace

    encodings = []
    labels = []
    no_face = []
    errors = []

    total = len(image_files)
    print(f"{Color.BLUE}🔍 Mendeteksi wajah dari {total} foto...{Color.END}\n")

    for i, filepath in enumerate(image_files, 1):
        filename = os.path.basename(filepath)
        progress = f"[{i}/{total}]"

        try:
            # Gunakan enforce_detection=True untuk lebih ketat
            try:
                result = DeepFace.represent(
                    img_path=filepath,
                    model_name="Facenet",
                    enforce_detection=True,    # Ketat — harus benar-benar ada wajah
                    detector_backend="opencv",
                    align=True
                )
            except ValueError:
                # Tidak ada wajah terdeteksi
                result = []

            # Filter hasil — hanya ambil wajah TERBESAR (area terluas)
            # Minimal ukuran wajah 150x150 px supaya logo/icon tidak terdeteksi
            MIN_FACE_SIZE = 150
            best_face = None
            best_area = 0
            face_count = 0
            
            # Dapatkan ukuran gambar untuk cek proporsi wajah
            try:
                pil_img = Image.open(filepath)
                img_w, img_h = pil_img.size
                img_area = img_w * img_h
            except:
                img_area = 0
            
            for face_data in result:
                face_info = face_data.get("facial_area", {})
                w = face_info.get("w", 0)
                h = face_info.get("h", 0)
                area = w * h
                
                # Wajah harus cukup besar (bukan icon/logo kecil)
                if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
                    continue
                
                # Wajah harus minimal 2% dari total area gambar
                if img_area > 0 and (area / img_area) < 0.02:
                    continue
                
                face_count += 1
                if area > best_area:
                    best_area = area
                    best_face = np.array(face_data["embedding"])

            if best_face is None:
                no_face.append(filepath)
                print(f"  {Color.YELLOW}{progress} ⚠  {filename} — tidak ada wajah{Color.END}")
            else:
                encodings.append(best_face)
                labels.append(filepath)
                print(f"  {Color.GREEN}{progress} ✓  {filename} — {face_count} wajah (ambil terbesar){Color.END}")

        except Exception as e:
            errors.append((filepath, str(e)))
            print(f"  {Color.RED}{progress} ✗  {filename} — ERROR: {e}{Color.END}")

    # Ringkasan deteksi
    print(f"\n{Color.CYAN}{'─' * 50}")
    print(f"  Total foto diproses : {total}")
    print(f"  Foto dengan wajah   : {len(encodings)}")
    print(f"  Foto tanpa wajah    : {len(no_face)}")
    print(f"  Error               : {len(errors)}")
    print(f"{'─' * 50}{Color.END}\n")

    return encodings, labels, no_face, errors


def cluster_faces(encodings: list, tolerance: float) -> np.ndarray:
    """
    Clustering wajah menggunakan DBSCAN.
    
    Args:
        encodings : list of face embedding vectors
        tolerance : jarak maks (eps) — semakin kecil semakin ketat pencocokan
    
    Returns:
        Array of cluster labels (-1 = tidak dikenali / outlier)
    """
    if len(encodings) == 0:
        return np.array([])

    print(f"{Color.BLUE}🧠 Mengelompokkan wajah (tolerance={tolerance})...{Color.END}")

    encoding_matrix = np.array(encodings)
    
    # Normalisasi embeddings untuk konsistensi jarak
    norms = np.linalg.norm(encoding_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1  # Hindari division by zero
    encoding_matrix = encoding_matrix / norms

    clustering = DBSCAN(
        eps=tolerance,
        min_samples=1,          # minimal 1 foto untuk membentuk cluster
        metric="euclidean",
        n_jobs=-1               # gunakan semua CPU core
    ).fit(encoding_matrix)

    cluster_labels = clustering.labels_
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)

    print(f"{Color.GREEN}✓ Ditemukan {n_clusters} kelompok orang!{Color.END}\n")

    return cluster_labels


def is_screenshot(filepath: str) -> bool:
    """
    Deteksi apakah gambar adalah screenshot berdasarkan:
    - Rasio aspek layar HP (9:16, 9:19, dll)
    - Nama file mengandung 'screenshot', 'ss', 'screen'
    """
    try:
        img = Image.open(filepath)
        w, h = img.size
        
        # Cek nama file
        fname = os.path.basename(filepath).lower()
        if any(kw in fname for kw in ["screenshot", "screen_shot", "screen shot",
                                       "ss_", "ss ", "tangkapan layar",
                                       "cuplikan layar", "cuplikan_layar"]):
            return True
        
        # Rasio aspek umum HP (portrait)
        if h > w:
            ratio = h / w
        else:
            ratio = w / h
        
        # Resolusi umum HP: 16:9, 18:9, 19:9, 19.5:9, 20:9
        common_ratios = [16/9, 18/9, 18.5/9, 19/9, 19.5/9, 20/9, 21/9]
        for cr in common_ratios:
            if abs(ratio - cr) < 0.15:
                # Juga cek resolusi minimal HP (>700px sisi pendek)
                min_side = min(w, h)
                if min_side >= 300:
                    return True
        
        return False
    except:
        return False


def classify_image(filepath: str) -> str:
    """
    Klasifikasi gambar tanpa wajah ke kategori:
    Screenshot, Pemandangan, Makanan, Dokumen, Desain, atau Lain nya..
    
    Menggunakan MobileNetV2 (sudah terinstall via TensorFlow).
    """
    # Cek screenshot dulu (heuristik, lebih cepat)
    if is_screenshot(filepath):
        return "Screenshot"
    
    try:
        from tensorflow.keras.applications.mobilenet_v2 import (
            MobileNetV2, preprocess_input, decode_predictions
        )
        from tensorflow.keras.preprocessing import image as keras_image
        
        # Load model (cached setelah pertama kali)
        if not hasattr(classify_image, "_model"):
            classify_image._model = MobileNetV2(weights="imagenet")
        
        model = classify_image._model
        
        # Preprocess gambar
        img = keras_image.load_img(filepath, target_size=(224, 224))
        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Prediksi
        preds = model.predict(img_array, verbose=0)
        decoded = decode_predictions(preds, top=5)[0]
        
        # Cocokkan dengan kategori berdasarkan keywords
        for _, label, conf in decoded:
            label_lower = label.lower()
            for category, keywords in CATEGORY_KEYWORDS.items():
                for kw in keywords:
                    if kw in label_lower or label_lower in kw:
                        return category
        
        # Kalau nggak cocok kategori manapun, pakai label prediksi teratas
        top_label = decoded[0][1].replace("_", " ").title()
        return top_label
        
    except Exception:
        return "Lain-lain"


def organize_photos(
    labels: list,
    cluster_labels: np.ndarray,
    no_face: list,
    output_dir: str
) -> dict:
    """
    Salin foto ke folder per kelompok orang.
    Foto tanpa wajah diklasifikasi ke kategori (Screenshot, Makanan, dll).
    
    Returns:
        Dictionary mapping group_name -> list of filepaths
    """
    print(f"{Color.BLUE}📂 Menyalin foto ke folder pengelompokan...{Color.END}")
    
    # Buat output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Mapping cluster -> files (hindari duplikat per cluster)
    groups = defaultdict(set)
    
    for filepath, cluster_id in zip(labels, cluster_labels):
        if cluster_id == -1:
            group_name = "Tidak_Dikenali"
        else:
            group_name = f"Orang_{cluster_id + 1}"
        groups[group_name].add(filepath)

    # Klasifikasi foto tanpa wajah ke kategori
    if no_face:
        print(f"\n{Color.BLUE}🏷️  Mengklasifikasi {len(no_face)} foto tanpa wajah...{Color.END}")
        for i, filepath in enumerate(no_face, 1):
            filename = os.path.basename(filepath)
            category = classify_image(filepath)
            groups[category].add(filepath)
            print(f"  {Color.CYAN}[{i}/{len(no_face)}] {filename} → {category}{Color.END}")
        print()

    # Salin file ke folder masing-masing
    total_copied = 0
    result = {}
    
    for group_name in sorted(groups.keys()):
        files = sorted(groups[group_name])
        result[group_name] = files
        
        group_dir = os.path.join(output_dir, group_name)
        os.makedirs(group_dir, exist_ok=True)

        for filepath in files:
            filename = os.path.basename(filepath)
            dest = os.path.join(group_dir, filename)

            # Handle duplicate filenames
            if os.path.exists(dest):
                name, ext = os.path.splitext(filename)
                counter = 1
                while os.path.exists(dest):
                    dest = os.path.join(group_dir, f"{name}_{counter}{ext}")
                    counter += 1
            
            shutil.copy2(filepath, dest)
            total_copied += 1

        print(f"  {Color.GREEN}✓ {group_name}: {len(files)} foto{Color.END}")

    print(f"\n{Color.CYAN}Total {total_copied} foto disalin ke: {os.path.abspath(output_dir)}{Color.END}\n")
    
    return result


def generate_report(
    result: dict,
    input_dir: str,
    output_dir: str,
    total_images: int,
    total_faces: int,
    errors: list,
    tolerance: float,
    elapsed: float
):
    """Buat file laporan ringkasan pengelompokan."""
    report_path = os.path.join(output_dir, REPORT_FILENAME)
    
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    lines = []
    lines.append("=" * 60)
    lines.append("  LAPORAN SORTIR FOTO BERDASARKAN WAJAH")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"  Tanggal          : {now}")
    lines.append(f"  Folder input     : {os.path.abspath(input_dir)}")
    lines.append(f"  Folder output    : {os.path.abspath(output_dir)}")
    lines.append(f"  Tolerance        : {tolerance}")
    lines.append(f"  Waktu proses     : {elapsed:.1f} detik")
    lines.append("")
    lines.append("-" * 60)
    lines.append("  RINGKASAN")
    lines.append("-" * 60)
    lines.append(f"  Total foto       : {total_images}")
    lines.append(f"  Total wajah      : {total_faces}")
    
    # Hitung jumlah orang (exclude folder tanpa wajah & tidak dikenali)
    person_groups = [k for k in result.keys() if k.startswith("Orang_")]
    lines.append(f"  Jumlah orang     : {len(person_groups)}")
    non_person = sum(len(v) for k, v in result.items() if not k.startswith("Orang_"))
    lines.append(f"  Foto tanpa wajah : {non_person}")
    lines.append(f"  Error            : {len(errors)}")
    lines.append("")
    
    # Detail per kelompok
    lines.append("-" * 60)
    lines.append("  DETAIL PENGELOMPOKAN")
    lines.append("-" * 60)
    
    for group_name in sorted(result.keys()):
        files = result[group_name]
        lines.append("")
        lines.append(f"  >> {group_name} ({len(files)} foto)")
        lines.append(f"  {'─' * 40}")
        for f in files:
            lines.append(f"     - {os.path.basename(f)}")

    # Error list
    if errors:
        lines.append("")
        lines.append("-" * 60)
        lines.append("  ERROR")
        lines.append("-" * 60)
        for filepath, err in errors:
            lines.append(f"  X {os.path.basename(filepath)}: {err}")

    lines.append("")
    lines.append("=" * 60)
    lines.append("  Dibuat oleh: Sortir Foto v1.0")
    lines.append("=" * 60)
    
    report_content = "\n".join(lines)
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"{Color.GREEN}📄 Laporan disimpan: {os.path.abspath(report_path)}{Color.END}")
    
    return report_path


def main():
    """Entry point utama."""
    parser = argparse.ArgumentParser(
        description="Sortir foto berdasarkan wajah/face menggunakan face clustering.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh penggunaan:
  python sortir_foto.py --input ./foto_campuran
  python sortir_foto.py --input ./foto_campuran --output ./hasil
  python sortir_foto.py --input ./foto_campuran --tolerance 0.5
        """
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Folder berisi foto yang ingin disortir"
    )
    parser.add_argument(
        "--output", "-o",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Folder output hasil sortir (default: {DEFAULT_OUTPUT_DIR})"
    )
    parser.add_argument(
        "--tolerance", "-t",
        type=float,
        default=DEFAULT_TOLERANCE,
        help=f"Tolerance pencocokan wajah, 0.0-1.0 (default: {DEFAULT_TOLERANCE}). "
             "Semakin kecil semakin ketat."
    )

    args = parser.parse_args()

    # Validasi input
    if not os.path.isdir(args.input):
        print(f"\n{Color.RED}✗ Folder input tidak ditemukan: {args.input}{Color.END}")
        sys.exit(1)

    banner()
    start_time = time.time()

    # 1. Scan file gambar
    image_files = get_image_files(args.input)
    
    if not image_files:
        print(f"{Color.RED}✗ Tidak ada file gambar ditemukan di: {args.input}{Color.END}")
        print(f"  Format yang didukung: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        sys.exit(1)

    print(f"{Color.CYAN}📁 Ditemukan {len(image_files)} file gambar di: {os.path.abspath(args.input)}{Color.END}")

    # 2. Deteksi wajah
    encodings, labels, no_face, errors = detect_faces(image_files)

    # 3. Clustering
    if encodings:
        cluster_labels = cluster_faces(encodings, args.tolerance)
    else:
        cluster_labels = np.array([])
        print(f"{Color.YELLOW}⚠ Tidak ada wajah terdeteksi di semua foto.{Color.END}")

    # 4. Organisasi foto ke folder
    result = organize_photos(labels, cluster_labels, no_face, args.output)

    # 5. Generate laporan
    elapsed = time.time() - start_time
    report_path = generate_report(
        result=result,
        input_dir=args.input,
        output_dir=args.output,
        total_images=len(image_files),
        total_faces=len(encodings),
        errors=errors,
        tolerance=args.tolerance,
        elapsed=elapsed
    )

    # Done!
    print(f"""
{Color.CYAN}{Color.BOLD}╔══════════════════════════════════════════════════╗
║              ✅  SELESAI!  ✅                    ║
╠══════════════════════════════════════════════════╣
║  Foto telah dikelompokkan berdasarkan wajah.    ║
║  Cek folder: {args.output:<35s}║
║  Laporan   : {REPORT_FILENAME:<35s}║
╚══════════════════════════════════════════════════╝{Color.END}
""")


if __name__ == "__main__":
    main()
