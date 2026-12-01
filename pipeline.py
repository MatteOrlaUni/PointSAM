"""
Pipeline Automatica: Modello 1 (SAM 2D) → Modello 2 (Point-SAM 3D)
====================================================================
Autore: Matteo Orlandi - Tesi triennale, Ingegneria Informatica, Unifi

Flusso di esecuzione:
  1. Caricamento e sfoltimento della nuvola di punti (.las o .ply)
  2. Proiezione nadirale 2D (mappa di calore Z dall'alto)
  3. Modello 1 - SAM 2D individua i tronchi nella vista proiettata
  4. Per ogni tronco vengono estratti 3 punti 3D (estremo A, centro, estremo B)
  5. Modello 2 - Point-SAM produce la maschera densa 3D per ogni terna di prompt
  6. Salvataggio dei risultati in results/<nome_nuvola>/  (sovrascrittura ad ogni run)
"""

import os
import sys
import shutil
import argparse

import numpy as np
import cv2
import torch
import open3d as o3d
import laspy
import hydra
from omegaconf import OmegaConf
from safetensors.torch import load_model
from scipy.spatial import KDTree

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from pc_sam.model.pc_sam import PointCloudSAM
from pc_sam.utils.torch_utils import replace_with_fused_layernorm
from hydra.core.global_hydra import GlobalHydra


# ==============================================================================
#  CONFIGURAZIONE - Modifica questi valori per personalizzare l'esecuzione
# ==============================================================================

# Soglia massima di punti per la nuvola (<=0 per attivare il calcolo ADATTIVO automatico)
MAX_POINTS = 0

# Dimensione voxel per downsampling geometrico (None per calcolo automatico adattivo)
VOXEL_SIZE = None

# Risoluzione pixel dell'immagine 2D generata dalla proiezione nadirale
RISOLUZIONE_PROIEZIONE = 1024

# Soglia minima di area in percentuale per considerare un tronco (0.4% per scartare frammenti spuri)
MIN_AREA_PERCENTUALE = 0.004

# Soglia massima di area in percentuale (15% per consentire tronchi completi anche in viste ravvicinate)
MAX_AREA_PERCENTUALE = 0.15

# Soglia massima di sovrapposizione consentita tra maschere (NMS: > 0.25 scartata, come PointCloud)
MAX_OVERLAP_SOGLIA = 0.25

# Soglia minima di elongazione via PCA (rapporto asse lungo / asse corto >= 2.0 per escludere macchie tonde)
MIN_ELONGAZIONE = 2.0

# Lunghezza fisica minima stimata in metri (adattata anche per tronchetti di piccola taglia >= 35 cm)
MIN_LUNGHEZZA_METRI = 0.35

# Soglia minima di variazione di quota Z per distinguere tronchi da suolo piatto (come PointCloud)
MIN_Z_STD = 0.012

# Numero di punti prompt estratti per ogni tronco (non modificare)
N_PUNTI_PER_TRONCO = 3

# Parametri ROI locale, prompt negativi e filtri 3D per Point-SAM
ROI_MARGIN_METRI = 0.75          # Margine attorno al bounding box 2D del tronco (metri)
ROI_MIN_POINTS = 2048            # Minimo punti nella ROI (>= num_patches=1024 del modello)
ROI_MAX_POINTS = 40000           # Massimo punti nella ROI per mantenere alta velocità/dettaglio
PCSAM_LOGIT_THRESHOLD = 0.25     # Soglia sui logit Point-SAM (>0 = prob 0.50; 0.25 riduce sbordamenti)
FRUSTUM_MARGIN_METRI = 0.08      # Tolleranza laterale 2D->3D attorno alla maschera SAM 2D (metri)
DBSCAN_MIN_POINTS = 10           # Minimo punti per cluster 3D connesso (rimuove frammenti spuri)

# Checkpoint Modello 1 (SAM 2D ViT-H)
SAM2D_CHECKPOINT = "pretrained/sam_vit_h_4b8939.pth"

# Checkpoint Modello 2 (Point-SAM 3D)
PCSAM_CHECKPOINT = "pretrained/model.safetensors"

# Config Hydra per Point-SAM
PCSAM_CONFIG = "large"

# Cartella di output
RESULTS_DIR = "results"


# ==============================================================================
#  STEP 1 - CARICAMENTO E SFOLTIMENTO DELLA NUVOLA
# ==============================================================================

def carica_nuvola(percorso: str, max_points: int = MAX_POINTS, voxel_size=VOXEL_SIZE):
    """
    Carica una nuvola di punti da file .las o .ply con campionamento adattivo e deterministico.
    Adatta la densità e il numero di punti alle dimensioni reali della scena:
    - Se max_points <= 0 o None: calcola dinamicamente i punti ottimali (1500 pts/m² di estensione XY, tra 60.000 e 120.000 punti).
    - Usa voxel downsampling per garantire omogeneità spaziale ed eliminare i buchi tra punti.
    - Fissa un seed casuale deterministico (seed=42) per garantire risultati identici a parità di dati.
    """
    print(f"\n{'='*60}")
    print("STEP 1 - Caricamento e campionamento adattivo della nuvola")
    print(f"{'='*60}")
    print(f"File: {percorso}")

    np.random.seed(42)
    torch.manual_seed(42)

    ext = os.path.splitext(percorso)[1].lower()

    if ext == ".las":
        las = laspy.read(percorso)
        xyz = np.vstack((las.x, las.y, las.z)).T.astype(np.float64)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)

        if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
            r = np.array(las.red, dtype=np.float64)
            g = np.array(las.green, dtype=np.float64)
            b = np.array(las.blue, dtype=np.float64)
            scala = 65535.0 if r.max() > 255 else 255.0
            rgb = np.vstack((r, g, b)).T / scala
            pcd.colors = o3d.utility.Vector3dVector(rgb)
        else:
            pcd.colors = o3d.utility.Vector3dVector(np.ones((len(xyz), 3)) * 0.5)

    elif ext == ".ply":
        pcd = o3d.io.read_point_cloud(percorso)
        if not pcd.has_colors():
            pcd.colors = o3d.utility.Vector3dVector(np.ones((len(pcd.points), 3)) * 0.5)
    else:
        raise ValueError(f"Formato file non supportato: {ext}. Usa .las o .ply")

    n_originale = len(pcd.points)
    bbox = pcd.get_axis_aligned_bounding_box()
    extent = bbox.get_extent()
    dx, dy, dz = float(extent[0]), float(extent[1]), float(extent[2])
    area_scena = dx * dy

    print(f"Punti caricati: {n_originale:,}")
    print(f"Dimensioni scena: {dx:.2f}m x {dy:.2f}m x {dz:.2f}m (Area piano XY: {area_scena:.1f} m²)")

    # 1. Calcolo adattivo del numero di punti target in base alle dimensioni reali della scena
    if max_points is None or max_points <= 0:
        # Per scene piccole (< 5 m²) mantiene densità fine, per scene grandi adatta proporzionalmente
        if area_scena < 5.0:
            target_pts = int(np.clip(n_originale, 40000, 80000))
        else:
            target_pts = int(np.clip(area_scena * 1500, 60000, 120000))
        print(f"Campionamento ADATTIVO: densità target calibrata -> budget: {target_pts:,} punti")
    else:
        target_pts = max_points
        print(f"Campionamento impostato da utente: {target_pts:,} punti massimi")

    # 2. Voxel Downsampling preliminare geometricamente omogeneo
    if voxel_size is not None and voxel_size > 0:
        v_size = voxel_size
    else:
        # Voxel size stimato per raggiungere la densità target preservando la geometria dei cilindri
        v_size = float(np.clip(np.sqrt(area_scena / max(1, target_pts)), 0.005, 0.035))

    if n_originale > target_pts:
        print(f"Voxel downsampling omogeneo (voxel_size = {v_size*100:.1f} cm)...")
        pcd = pcd.voxel_down_sample(voxel_size=v_size)
        print(f"Punti dopo voxel downsampling: {len(pcd.points):,}")

    # 3. Rifinitura numerica deterministica (con seed fisso per riproducibilità assoluta)
    if len(pcd.points) > target_pts:
        idx = np.random.choice(len(pcd.points), target_pts, replace=False)
        pcd = pcd.select_by_index(idx)

    print(f"Nuvola pronta per elaborazione: {len(pcd.points):,} punti")
    return pcd


# ==============================================================================
#  STEP 2 - PROIEZIONE NADIRALE 2D
# ==============================================================================

def proietta_2d(pcd: o3d.geometry.PointCloud, risoluzione: int = RISOLUZIONE_PROIEZIONE):
    """
    Proietta la nuvola dall'alto (vista nadirale = piano XY) generando:
    - immagine 2D colorata con mappa di calore Z (altezza) su sfondo nero (stile PointCloud)
    - versione RGB per SAM 2D e BGR per OpenCV
    - struttura dati per la ri-proiezione inversa 2D → 3D
    """
    print(f"\n{'='*60}")
    print("STEP 2 - Proiezione nadirale 2D")
    print(f"{'='*60}")

    xyz = np.asarray(pcd.points)
    rgb_norm = np.asarray(pcd.colors)  # [0, 1]

    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()

    # Normalizzazione robusta con percentili 1% e 99% (come in PointCloud)
    # per evitare che singoli punti spuri schiaccino la scala cromatica
    z_min = float(np.percentile(z, 1))
    z_max = float(np.percentile(z, 99))

    delta_x = x_max - x_min
    delta_y = y_max - y_min

    # Mantieni le proporzioni reali della scena
    if delta_x >= delta_y:
        larghezza = risoluzione
        altezza = max(1, int(risoluzione * delta_y / delta_x))
    else:
        altezza = risoluzione
        larghezza = max(1, int(risoluzione * delta_x / delta_y))

    # Coordinate pixel per ogni punto
    u = ((x - x_min) / delta_x * (larghezza - 1)).astype(np.int32) if delta_x > 0 else np.zeros(len(x), dtype=np.int32)
    v = ((y_max - y) / delta_y * (altezza - 1)).astype(np.int32) if delta_y > 0 else np.zeros(len(y), dtype=np.int32)

    # Mappa di calore Z (MAGMA): suolo/basso scuro, tronchi/alto luminoso
    z_norm_uint8 = (np.clip((z - z_min) / (z_max - z_min + 1e-9), 0, 1) * 255).astype(np.uint8)

    # Sfondo NERO ad alto contrasto (come nel progetto PointCloud)
    immagine_bgr = np.zeros((altezza, larghezza, 3), dtype=np.uint8)
    ordine_z = np.argsort(z_norm_uint8)
    colori_jet = cv2.applyColorMap(z_norm_uint8, cv2.COLORMAP_MAGMA).squeeze()

    # Disegna ogni punto con raggio calibrato per chiudere micro-buchi tra punti vicini
    raggio_punto = max(2, int(risoluzione / 350))
    for idx_pt in ordine_z:
        pt_u = int(u[idx_pt])
        pt_v = int(v[idx_pt])
        colore = (int(colori_jet[idx_pt][0]), int(colori_jet[idx_pt][1]), int(colori_jet[idx_pt][2]))
        if raggio_punto > 1:
            cv2.circle(immagine_bgr, (pt_u, pt_v), raggio_punto, colore, -1)
        else:
            immagine_bgr[pt_v, pt_u] = colore

    # Riempie solo i micro-buchi neri interni (pixel neri circondati da >= 5 vicini luminosi)
    # senza creare ponti tra tronchi adiacenti separati
    gray = immagine_bgr.max(axis=2)
    non_black = (gray > 0).astype(np.uint8)
    neighbor_count = cv2.filter2D(non_black, -1, np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT) - non_black
    interior_holes = (gray == 0) & (neighbor_count >= 5)
    if np.any(interior_holes):
        blurred = cv2.medianBlur(immagine_bgr, 3)
        immagine_bgr[interior_holes] = blurred[interior_holes]

    # Converti in RGB nativo per SAM (SAM richiede RGB, cv2 produce BGR)
    immagine_rgb = cv2.cvtColor(immagine_bgr, cv2.COLOR_BGR2RGB)

    # KDTree per ritrovare il punto 3D più vicino dato un pixel 2D
    kdtree_2d = KDTree(np.vstack((u, v)).T.astype(np.float32))

    info = {
        "immagine": immagine_bgr,
        "immagine_rgb": immagine_rgb,
        "kdtree_2d": kdtree_2d,
        "xyz_originale": xyz,
        "u": u, "v": v,
        "x_min": x_min, "y_max": y_max,
        "delta_x": delta_x, "delta_y": delta_y,
        "larghezza": larghezza, "altezza": altezza,
    }

    print(f"Immagine 2D generata: {larghezza}x{altezza} px (sfondo nero, mappa MAGMA)")
    return info


# ==============================================================================
#  STEP 3 - MODELLO 1: SAM 2D - RILEVAMENTO TRONCHI
# ==============================================================================

def rileva_tronchi_sam2d(info_proiezione: dict, checkpoint: str = SAM2D_CHECKPOINT):
    """
    Applica SAM 2D (ViT-H Automatic Mask Generator) sull'immagine nadirale RGB.
    Implementa filtri completi per:
    - Ordinamento per confidenza decrescente (predicted_iou)
    - Filtro area min/max (0.4% - 12% dell'immagine totale)
    - NMS / controllo di sovrapposizione (max 25% con maschere già accettate)
    - Filtro colore/luminanza (elimina suolo scuro e sfondo)
    - Filtro geometrico di elongazione PCA (rapporto asse lungo / asse corto >= 2.2)
    - Filtro di lunghezza fisica minima in metri (>= 0.8 metri)
    - Filtro di profondità 3D (z_range >= 0.04m per scartare suolo piatto)
    """
    print(f"\n{'='*60}")
    print("STEP 3 - Modello 1: SAM 2D - Rilevamento tronchi")
    print(f"{'='*60}")

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint SAM 2D non trovato: {checkpoint}\n"
            f"Scarica sam_vit_h_4b8939.pth da:\n"
            f"https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth\n"
            f"e posizionalo in: pretrained/"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo SAM 2D: {device}")

    sam2d = sam_model_registry["vit_h"](checkpoint=checkpoint)
    sam2d.to(device=device)

    immagine_rgb = info_proiezione["immagine_rgb"]
    immagine_bgr = info_proiezione["immagine"]
    xyz_originale = info_proiezione["xyz_originale"]
    kdtree_2d = info_proiezione["kdtree_2d"]
    delta_x = info_proiezione["delta_x"]
    delta_y = info_proiezione["delta_y"]

    h, w = immagine_rgb.shape[:2]
    area_totale = h * w
    scale_x = delta_x / w
    scale_y = delta_y / h

    # Parametri ottimizzati conformi a PointCloud
    generatore = SamAutomaticMaskGenerator(
        model=sam2d,
        points_per_side=48,
        pred_iou_thresh=0.90,
        stability_score_thresh=0.90,
        min_mask_region_area=1800,
    )

    print("Generazione maschere in corso (su immagine RGB, 48x48 griglia)...")
    maschere_raw = generatore.generate(immagine_rgb)
    print(f"Maschere generate dal modello: {len(maschere_raw)}")

    # 1. Ordina le maschere in base alla confidenza decrescente (come in PointCloud)
    maschere_raw.sort(key=lambda m: m["predicted_iou"], reverse=True)

    min_area = area_totale * MIN_AREA_PERCENTUALE
    max_area = area_totale * MAX_AREA_PERCENTUALE

    canvas_occupato = np.zeros((h, w), dtype=bool)
    maschere_filtrate = []

    for m in maschere_raw:
        area = m["area"]

        # 2. Filtro di area calibrato (0.4% - 12% dell'immagine)
        if area < min_area or area > max_area:
            continue

        # 3. Controllo sovrapposizione (NMS): tiene la maschera a confidenza maggiore
        sovrapposizione = np.logical_and(canvas_occupato, m["segmentation"]).sum() / area
        if sovrapposizione > MAX_OVERLAP_SOGLIA:
            continue

        # Isola il componente connesso principale libero per scartare maschere spezzate (es. traversine sotto tronchi)
        seg_libera = np.logical_and(m["segmentation"], ~canvas_occupato).astype(np.uint8)
        n_comp, labels_comp, stats_comp, _ = cv2.connectedComponentsWithStats(seg_libera, connectivity=8)
        if n_comp <= 1:
            continue
        best_comp = 1 + int(np.argmax(stats_comp[1:, cv2.CC_STAT_AREA]))
        area_comp = int(stats_comp[best_comp, cv2.CC_STAT_AREA])
        if area_comp < min_area:
            continue
        seg_valida = (labels_comp == best_comp)

        # 4. Filtro di colore/luminanza (i tronchi in MAGMA contengono pixel arancio/giallo luminosi)
        pixel_valori = immagine_bgr[seg_valida]
        if np.mean(pixel_valori) < 30 or np.percentile(pixel_valori, 80) < 50:
            continue

        # 5. Filtro geometrico di forma: un tronco e' un cilindro allungato (PCA su pixel in coordinate metriche)
        pixel_v, pixel_u = np.where(seg_valida)
        if len(pixel_u) < 20:
            continue

        pts_m = np.vstack((pixel_u * scale_x, pixel_v * scale_y)).T
        pts_c = pts_m - pts_m.mean(axis=0)
        cov = np.cov(pts_c, rowvar=False)
        eigvals, _ = np.linalg.eigh(cov)
        std_long = np.sqrt(max(1e-6, eigvals[1]))
        std_trans = np.sqrt(max(1e-6, eigvals[0]))
        elongazione = std_long / std_trans
        lunghezza_stimata = 3.5 * std_long

        # Scarta macchie tonde (rocce, terreno piatto) o frammenti troppo corti
        if elongazione < MIN_ELONGAZIONE or lunghezza_stimata < MIN_LUNGHEZZA_METRI:
            continue

        # 6. Filtro di rilievo 3D: campiona punti 3D nella maschera
        if len(pixel_u) > 100:
            sub_idx = np.random.choice(len(pixel_u), 100, replace=False)
            pu_sub, pv_sub = pixel_u[sub_idx], pixel_v[sub_idx]
        else:
            pu_sub, pv_sub = pixel_u, pixel_v

        pts_2d_sub = np.vstack((pu_sub, pv_sub)).T.astype(np.float32)
        _, idx_3d = kdtree_2d.query(pts_2d_sub)
        z_campioni = xyz_originale[idx_3d, 2]

        z_std = float(np.std(z_campioni))
        z_range = float(np.ptp(z_campioni))

        if z_std < MIN_Z_STD or z_range < 0.04:
            continue

        # Maschera confermata (salva il componente pulito)
        m["segmentation"] = seg_valida
        m["area"] = area_comp
        m["std_trans_m"] = float(std_trans)
        canvas_occupato = np.logical_or(canvas_occupato, seg_valida)
        maschere_filtrate.append(m)
        print(f"  Tronco accettato: area {area_comp} ({area_comp/area_totale*100:.2f}%) | Lunghezza ~{lunghezza_stimata:.2f}m | Elongazione {elongazione:.1f} | IoU SAM {m['predicted_iou']:.3f}")

    print(f"Maschere accettate dopo filtraggio rigoroso: {len(maschere_filtrate)}")

    # Libera la memoria GPU del Modello 1
    del sam2d
    torch.cuda.empty_cache()

    return maschere_filtrate


# ==============================================================================
#  STEP 4 - ESTRAZIONE TERNA DI PUNTI 3D PER TRONCO
# ==============================================================================

def _punto_3d_superficie(pt_2d: np.ndarray, kdtree_2d: KDTree, xyz_originale: np.ndarray, raggio_px: float = 4.0) -> np.ndarray:
    """
    Mappa un pixel 2D sul punto 3D della superficie superiore del tronco (evitando punti
    di suolo che possono affiorare attraverso micro-buchi della nuvola).
    """
    vicini = kdtree_2d.query_ball_point(pt_2d, r=raggio_px)
    if len(vicini) > 0:
        z_vicini = xyz_originale[vicini, 2]
        z_target = np.percentile(z_vicini, 85)
        idx_scelto = vicini[int(np.argmin(np.abs(z_vicini - z_target)))]
        return xyz_originale[idx_scelto]
    _, idx_vicino = kdtree_2d.query(pt_2d)
    return xyz_originale[idx_vicino]


def estrai_terna_punti_3d(maschera_binaria: np.ndarray, info_proiezione: dict):
    """
    Data la maschera 2D di un tronco, estrae 3 punti 3D lungo la linea mediana:
      - estremo A (15%), centro (50%), estremo B (85%) lungo l'asse principale
    Usa la distance transform per mantenere i prompt sempre al centro trasversale
    del tronco (anche per fusti leggermente curvi) e seleziona la superficie Z superiore.
    Restituisce: (punti_3d, candidati_2d)
    """
    xyz_originale = info_proiezione["xyz_originale"]
    kdtree_2d = info_proiezione["kdtree_2d"]

    pixel_v, pixel_u = np.where(maschera_binaria)
    if len(pixel_u) < 10:
        return None, None

    punti_2d = np.vstack((pixel_u, pixel_v)).T.astype(np.float32)

    # Distance transform per individuare l'asse mediano interno lontano dai bordi
    dist_map = cv2.distanceTransform(maschera_binaria.astype(np.uint8), cv2.DIST_L2, 5)
    dist_valori = dist_map[pixel_v, pixel_u]

    centro_2d = punti_2d.mean(axis=0)
    punti_centrati = punti_2d - centro_2d
    _, _, Vt = np.linalg.svd(punti_centrati, full_matrices=False)
    asse_principale = Vt[0]

    proiezioni = punti_centrati @ asse_principale
    p15 = np.percentile(proiezioni, 15)
    p50 = np.percentile(proiezioni, 50)
    p85 = np.percentile(proiezioni, 85)
    banda = max(3.0, 0.04 * (p85 - p15))

    candidati_2d = []
    for target in (p15, p50, p85):
        in_banda = np.where(np.abs(proiezioni - target) <= banda)[0]
        if len(in_banda) == 0:
            idx_scelto = int(np.argmin(np.abs(proiezioni - target)))
        else:
            # Sceglie il pixel più interno (massima distanza dai bordi) nella fascia longitudinale
            idx_scelto = int(in_banda[np.argmax(dist_valori[in_banda])])
        candidati_2d.append(punti_2d[idx_scelto])

    candidati_2d = np.array(candidati_2d, dtype=np.float32)  # shape (3, 2)
    punti_3d = np.array(
        [_punto_3d_superficie(pt_2d, kdtree_2d, xyz_originale) for pt_2d in candidati_2d],
        dtype=np.float32,
    )
    return punti_3d, candidati_2d


# ==============================================================================
#  STEP 5 - MODELLO 2: POINT-SAM 3D - SEGMENTAZIONE
# ==============================================================================

def carica_pcsam(checkpoint: str = PCSAM_CHECKPOINT, config: str = PCSAM_CONFIG):
    """Carica e restituisce il modello Point-SAM 3D su GPU."""
    print(f"\n{'='*60}")
    print("STEP 5 - Modello 2: Point-SAM 3D - Caricamento")
    print(f"{'='*60}")

    # Pulisce lo stato globale di Hydra per evitare errori in esecuzioni multiple
    GlobalHydra.instance().clear()
    with hydra.initialize("configs", version_base=None):
        cfg = hydra.compose(config_name=config)
        OmegaConf.resolve(cfg)

    model: PointCloudSAM = hydra.utils.instantiate(cfg.model)
    model.apply(replace_with_fused_layernorm)
    load_model(model, checkpoint)
    model = model.cuda()
    model.eval()
    print("Point-SAM 3D caricato su GPU.")
    return model


def _distanza_polilinea_3d(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Calcola la distanza euclidea minima di ogni punto in `pts` dalla polilinea `poly` (M, 3)."""
    min_d2 = np.full(len(pts), np.inf, dtype=np.float64)
    for k in range(len(poly) - 1):
        a = poly[k]
        b = poly[k + 1]
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-12:
            d2 = np.sum((pts - a) ** 2, axis=1)
        else:
            t = np.clip(((pts - a) @ ab) / ab2, 0.0, 1.0)
            proj = a + t[:, None] * ab[None, :]
            d2 = np.sum((pts - proj) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return np.sqrt(min_d2)


def _seleziona_roi_tronco(
    xyz: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    maschera_2d: np.ndarray,
    margin_m: float = ROI_MARGIN_METRI,
):
    """
    Seleziona gli indici globali dei punti 3D nella ROI locale attorno al tronco.
    Espande progressivamente il margine se i punti sono meno di ROI_MIN_POINTS (>= num_patches).
    """
    in_mask_pts = maschera_2d[v, u]
    if np.any(in_mask_pts):
        bx0, bx1 = float(xyz[in_mask_pts, 0].min()), float(xyz[in_mask_pts, 0].max())
        by0, by1 = float(xyz[in_mask_pts, 1].min()), float(xyz[in_mask_pts, 1].max())
    else:
        bx0, bx1 = float(xyz[:, 0].min()), float(xyz[:, 0].max())
        by0, by1 = float(xyz[:, 1].min()), float(xyz[:, 1].max())

    m = margin_m
    roi_idx = np.arange(len(xyz))
    for _ in range(6):
        sel = (
            (xyz[:, 0] >= bx0 - m) & (xyz[:, 0] <= bx1 + m) &
            (xyz[:, 1] >= by0 - m) & (xyz[:, 1] <= by1 + m)
        )
        cand_idx = np.where(sel)[0]
        if len(cand_idx) >= min(ROI_MIN_POINTS, len(xyz)):
            roi_idx = cand_idx
            break
        m *= 1.6

    if len(roi_idx) > ROI_MAX_POINTS:
        # Mantiene tutti i punti nella maschera 2D dilatata e campiona il resto deterministico
        in_tronco = maschera_2d[v[roi_idx], u[roi_idx]]
        idx_in = roi_idx[in_tronco]
        idx_out = roi_idx[~in_tronco]
        n_out = max(0, ROI_MAX_POINTS - len(idx_in))
        if len(idx_out) > n_out and n_out > 0:
            scelta = np.random.choice(len(idx_out), n_out, replace=False)
            roi_idx = np.concatenate([idx_in, idx_out[scelta]])
        elif len(idx_in) >= ROI_MAX_POINTS:
            scelta = np.random.choice(len(idx_in), ROI_MAX_POINTS, replace=False)
            roi_idx = idx_in[scelta]

    return np.sort(roi_idx)


def _estrai_prompt_negativi_roi(
    roi_xyz: np.ndarray,
    roi_u: np.ndarray,
    roi_v: np.ndarray,
    maschera_2d: np.ndarray,
    terna_xyz: np.ndarray,
    altri_centri: np.ndarray,
    px_per_m: float,
) -> np.ndarray:
    """
    Estrae fino a 6 prompt negativi automatici dentro la ROI:
    - fino a 4 punti nell'anello esterno attorno alla maschera 2D (lati destro/sinistro, suolo o bordi)
    - fino a 2 centri di tronchi adiacenti presenti nella ROI
    """
    mask_u8 = maschera_2d.astype(np.uint8)
    r_inner = max(3, int(round(0.08 * px_per_m)))
    r_outer = max(r_inner + 4, int(round(0.40 * px_per_m)))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_inner + 1, 2 * r_inner + 1))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_outer + 1, 2 * r_outer + 1))
    mask_in = cv2.dilate(mask_u8, k_in) > 0
    ring = (cv2.dilate(mask_u8, k_out) > 0) & (~mask_in)

    neg_pts = []

    # 1. Punti negativi dai centri dei tronchi vicini dentro la ROI
    if len(altri_centri) > 0:
        x0, x1 = roi_xyz[:, 0].min(), roi_xyz[:, 0].max()
        y0, y1 = roi_xyz[:, 1].min(), roi_xyz[:, 1].max()
        in_box = (
            (altri_centri[:, 0] >= x0) & (altri_centri[:, 0] <= x1) &
            (altri_centri[:, 1] >= y0) & (altri_centri[:, 1] <= y1)
        )
        vicini = altri_centri[in_box]
        if len(vicini) > 0:
            dist_c = np.linalg.norm(vicini - terna_xyz[1], axis=1)
            for idx_v in np.argsort(dist_c)[:2]:
                # Aggancia al punto più vicino effettivamente presente nella ROI
                i_roi = int(np.argmin(np.linalg.norm(roi_xyz - vicini[idx_v], axis=1)))
                neg_pts.append(roi_xyz[i_roi])

    # 2. Punti negativi dall'anello di contesto ai 4 quadranti attorno al centro del tronco
    in_ring = ring[roi_v, roi_u]
    ring_xyz = roi_xyz[in_ring]
    if len(ring_xyz) > 0:
        centro = terna_xyz[1]
        d_xy = ring_xyz[:, :2] - centro[:2]
        angoli = np.arctan2(d_xy[:, 1], d_xy[:, 0])
        for q_min, q_max in [(-np.pi, -np.pi/2), (-np.pi/2, 0.0), (0.0, np.pi/2), (np.pi/2, np.pi)]:
            in_q = (angoli >= q_min) & (angoli < q_max)
            if np.any(in_q):
                cand_q = ring_xyz[in_q]
                # Punto rappresentativo vicino al centro nel quadrante
                idx_q = int(np.argmin(np.linalg.norm(cand_q[:, :2] - centro[:2], axis=1)))
                neg_pts.append(cand_q[idx_q])

    if not neg_pts:
        return np.empty((0, 3), dtype=np.float32)
    return np.array(neg_pts[:6], dtype=np.float32)


def _filtra_maschera_3d_roi(
    roi_xyz: np.ndarray,
    roi_logits: np.ndarray,
    roi_in_strict: np.ndarray,
    roi_in_dil: np.ndarray,
    terna_xyz: np.ndarray,
    std_trans_m: float,
) -> np.ndarray:
    """
    Applica filtri geometrici 3D post-Point-SAM per eliminare sbordamenti su suolo e tronchi vicini:
      1. Soglia differenziata sui logit (> 0.0 dentro la maschera 2D, > PCSAM_LOGIT_THRESHOLD nel margine)
      2. Coerenza con maschera 2D SAM dilatata (frustum 2D->3D)
      3. Filtro cilindrico radiale attorno all'asse 3D esteso fino alle estremità reali del tronco
      4. Clustering 3D connesso (DBSCAN): mantiene solo i cluster vicini ai prompt
    """
    mask = ((roi_logits > 0.0) & roi_in_strict) | ((roi_logits > PCSAM_LOGIT_THRESHOLD) & roi_in_dil)
    if mask.sum() < 10:
        return mask

    # Stima raggio cilindro da std trasversale 2D (per striscia uniforme W ~ 3.46*std -> R ~ 1.73*std)
    # Estende P1 e P3 oltre il 15%-85% fino alle estremità reali (0%-100%) per non tagliare le punte
    r_est = float(np.clip(1.73 * std_trans_m, 0.08, 0.55))
    p1_ext = terna_xyz[0] + 0.45 * (terna_xyz[0] - terna_xyz[1])
    p3_ext = terna_xyz[2] + 0.45 * (terna_xyz[2] - terna_xyz[1])
    asse_3d = np.vstack([p1_ext, terna_xyz[1], p3_ext])
    asse_3d[:, 2] -= r_est  # sposta dal dorso superiore verso l'asse del cilindro
    dist_rad = _distanza_polilinea_3d(roi_xyz[mask], asse_3d)
    r_max = max(r_est * 1.55 + 0.08, 0.25)

    idx_mask = np.where(mask)[0]
    idx_rad = idx_mask[dist_rad <= r_max]
    if len(idx_rad) >= 15:
        mask_rad = np.zeros_like(mask)
        mask_rad[idx_rad] = True
        mask = mask_rad

    # Clustering DBSCAN per rimuovere isole scollegate dal tronco dei prompt
    idx_cand = np.where(mask)[0]
    if len(idx_cand) >= DBSCAN_MIN_POINTS:
        pcd_sub = o3d.geometry.PointCloud()
        pcd_sub.points = o3d.utility.Vector3dVector(roi_xyz[idx_cand])
        eps_db = float(np.clip(r_est * 0.9, 0.12, 0.28))
        labels = np.array(pcd_sub.cluster_dbscan(eps=eps_db, min_points=DBSCAN_MIN_POINTS))
        valid_labels = np.unique(labels[labels >= 0])
        if len(valid_labels) > 0:
            keep_clusters = set()
            for lbl in valid_labels:
                pts_c = roi_xyz[idx_cand[labels == lbl]]
                d_to_prompts = np.min(
                    np.linalg.norm(pts_c[:, None, :] - terna_xyz[None, :, :], axis=-1)
                )
                if d_to_prompts <= max(0.30, r_est * 1.6):
                    keep_clusters.add(int(lbl))
            if keep_clusters:
                keep_local = np.isin(labels, list(keep_clusters))
                mask_db = np.zeros_like(mask)
                mask_db[idx_cand[keep_local]] = True
                mask = mask_db

    return mask


def segmenta_tronco_roi(
    pcsam: PointCloudSAM,
    xyz: np.ndarray,
    rgb: np.ndarray,
    info_proj: dict,
    maschera_2d_dict: dict,
    terna_xyz: np.ndarray,
    altri_centri: np.ndarray,
):
    """
    Segmenta un singolo tronco ritagliando la sua ROI 3D locale:
      - Normalizza la ROI in [-1, 1] massimizzando la risoluzione delle 1024 patch di Point-SAM
      - Aggiunge prompt negativi automatici su suolo/bordi/tronchi adiacenti
      - Seleziona tra le 3 proposte multimask combinando score IoU e coerenza 2D
      - Esegue una 2a iterazione di raffinamento con prompt_masks se rileva sbordamenti
      - Applica filtri geometrici 3D post-Point-SAM
    Restituisce (maschera_globale [N] bool, logit_globali [N] float32, score float).
    """
    u = info_proj["u"]
    v = info_proj["v"]
    scale_x = info_proj["delta_x"] / max(1, info_proj["larghezza"])
    scale_y = info_proj["delta_y"] / max(1, info_proj["altezza"])
    px_per_m = 1.0 / max(1e-6, 0.5 * (scale_x + scale_y))

    maschera_2d = maschera_2d_dict["segmentation"]
    std_trans_m = float(maschera_2d_dict.get("std_trans_m", 0.15))

    # 1. Crop ROI locale
    roi_idx = _seleziona_roi_tronco(xyz, u, v, maschera_2d, ROI_MARGIN_METRI)
    roi_xyz = xyz[roi_idx]
    roi_rgb = rgb[roi_idx]
    roi_u = u[roi_idx]
    roi_v = v[roi_idx]

    # Maschere 2D proiettate sui punti della ROI
    r_frustum = max(3, int(round(FRUSTUM_MARGIN_METRI * px_per_m)))
    k_fr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_frustum + 1, 2 * r_frustum + 1))
    mask_2d_dil = cv2.dilate(maschera_2d.astype(np.uint8), k_fr) > 0
    roi_in_strict = maschera_2d[roi_v, roi_u]
    roi_in_dil = mask_2d_dil[roi_v, roi_u]

    # 2. Normalizzazione locale della ROI in [-1, 1]
    shift = roi_xyz.mean(axis=0)
    scale = max(1e-6, float(np.linalg.norm(roi_xyz - shift, axis=-1).max()))
    roi_xyz_norm = (roi_xyz - shift) / scale

    roi_xyz_t = torch.from_numpy(roi_xyz_norm).cuda().float().unsqueeze(0)
    roi_rgb_t = torch.from_numpy(roi_rgb).cuda().float().unsqueeze(0)
    pcsam.set_point_cloud(roi_xyz_t, roi_rgb_t)

    # 3. Prompt positivi (terna + 2 punti intermedi sul dorso del tronco) + negativi (sfondo/tronchi vicini)
    pos_pts = [terna_xyz[0], terna_xyz[1], terna_xyz[2]]
    if np.any(roi_in_strict):
        strict_xyz = roi_xyz[roi_in_strict]
        for mid in (0.5 * (terna_xyz[0] + terna_xyz[1]), 0.5 * (terna_xyz[1] + terna_xyz[2])):
            d_mid = np.linalg.norm(strict_xyz[:, :2] - mid[:2], axis=1)
            vicini_mid = strict_xyz[d_mid <= 0.15]
            if len(vicini_mid) > 0:
                z_top = np.percentile(vicini_mid[:, 2], 85)
                pos_pts.append(vicini_mid[int(np.argmin(np.abs(vicini_mid[:, 2] - z_top)))])
    pos_xyz = np.array(pos_pts, dtype=np.float32)

    neg_xyz = _estrai_prompt_negativi_roi(
        roi_xyz, roi_u, roi_v, maschera_2d, terna_xyz, altri_centri, px_per_m
    )
    if len(neg_xyz) > 0:
        prompts_xyz = np.vstack([pos_xyz, neg_xyz])
        prompts_lbl = np.array([1] * len(pos_xyz) + [0] * len(neg_xyz), dtype=np.int64)
    else:
        prompts_xyz = pos_xyz
        prompts_lbl = np.ones(len(pos_xyz), dtype=np.int64)

    prompts_norm = np.clip((prompts_xyz - shift) / scale, -0.9999, 0.9999)
    prompt_coords_t = torch.from_numpy(prompts_norm).cuda().float().unsqueeze(0)
    prompt_labels_t = torch.from_numpy(prompts_lbl).cuda().long().unsqueeze(0)

    # 4. Passata 1: multimask_output=True -> scelta guidata da IoU + coerenza 2D
    with torch.no_grad():
        logits1, scores1 = pcsam.predict_masks(
            roi_xyz_t, roi_rgb_t, prompt_coords_t, prompt_labels_t,
            prompt_masks=None, multimask_output=True,
        )

    best_k = 0
    best_comb = -1.0
    logits1_np = logits1[0].cpu().numpy()  # [3, N_roi]
    scores1_np = scores1[0].cpu().numpy()  # [3]

    for k in range(logits1_np.shape[0]):
        m_k = logits1_np[k] > 0.0
        if m_k.sum() < 10:
            continue
        inter = np.logical_and(m_k, roi_in_dil).sum()
        union = np.logical_or(m_k, roi_in_strict).sum()
        iou_2d = float(inter) / max(1, int(union))
        comb = 0.35 * float(scores1_np[k]) + 0.65 * iou_2d
        if comb > best_comb:
            best_comb = comb
            best_k = k

    roi_logits_best = logits1_np[best_k]
    score_best = float(scores1_np[best_k])
    prompt_mask_t = logits1[0][best_k][None, ...]  # [1, N_roi]

    # 5. Passata 2: raffinamento iterativo con prompt_masks se residuano falsi positivi esterni
    fp_outside = (roi_logits_best > 0.0) & (~roi_in_dil)
    if fp_outside.sum() >= 10:
        fp_idx = np.where(fp_outside)[0]
        extra_neg = []
        # Punto fuori maschera con logit più alto
        i_max_fp = fp_idx[int(np.argmax(roi_logits_best[fp_idx]))]
        extra_neg.append(roi_xyz[i_max_fp])
        # Punto fuori maschera più lontano dal centro del tronco
        if len(fp_idx) > 1:
            d_fp = np.linalg.norm(roi_xyz[fp_idx] - terna_xyz[1], axis=1)
            i_far_fp = fp_idx[int(np.argmax(d_fp))]
            if i_far_fp != i_max_fp:
                extra_neg.append(roi_xyz[i_far_fp])

        extra_neg_arr = np.array(extra_neg, dtype=np.float32)
        prompts_xyz_2 = np.vstack([prompts_xyz, extra_neg_arr])
        prompts_lbl_2 = np.concatenate([prompts_lbl, np.zeros(len(extra_neg_arr), dtype=np.int64)])
        prompts_norm_2 = np.clip((prompts_xyz_2 - shift) / scale, -0.9999, 0.9999)

        pc2_t = torch.from_numpy(prompts_norm_2).cuda().float().unsqueeze(0)
        pl2_t = torch.from_numpy(prompts_lbl_2).cuda().long().unsqueeze(0)

        with torch.no_grad():
            logits2, scores2 = pcsam.predict_masks(
                roi_xyz_t, roi_rgb_t, pc2_t, pl2_t,
                prompt_masks=prompt_mask_t, multimask_output=False,
            )

        cand2 = logits2[0][0].cpu().numpy()
        m2 = cand2 > 0.0
        # Accetta il raffinamento se mantiene copertura sul tronco
        if np.logical_and(m2, roi_in_strict).sum() >= 0.5 * max(1, np.logical_and(roi_logits_best > 0.0, roi_in_strict).sum()):
            roi_logits_best = cand2
            score_best = float(scores2[0][0].item())

    # 6. Filtri geometrici 3D post-Point-SAM
    mask_roi = _filtra_maschera_3d_roi(
        roi_xyz, roi_logits_best, roi_in_strict, roi_in_dil, terna_xyz, std_trans_m
    )

    # Rimappa su scala globale [N]
    maschera_glob = np.zeros(len(xyz), dtype=bool)
    logits_glob = np.full(len(xyz), -1e9, dtype=np.float32)
    maschera_glob[roi_idx] = mask_roi
    logits_glob[roi_idx] = roi_logits_best

    return maschera_glob, logits_glob, score_best


def risolvi_conflitti_maschere(maschere_3d: list, logits_3d: list) -> list:
    """
    Risolve le sovrapposizioni tra maschere 3D di tronchi diversi assegnando ogni punto
    conteso esclusivamente al tronco con logit Point-SAM più alto.
    """
    if len(maschere_3d) <= 1:
        return maschere_3d

    n_tronchi = len(maschere_3d)
    n_punti = len(maschere_3d[0])
    score_mat = np.full((n_tronchi, n_punti), -1e9, dtype=np.float32)
    for i, (m, l) in enumerate(zip(maschere_3d, logits_3d)):
        score_mat[i, m] = l[m]

    any_claimed = np.any(np.vstack(maschere_3d), axis=0)
    winner = np.argmax(score_mat, axis=0)

    maschere_pulite = []
    for i in range(n_tronchi):
        m_i = any_claimed & (winner == i)
        maschere_pulite.append(m_i)
    return maschere_pulite


# ==============================================================================
#  OUTPUT - SALVATAGGIO RISULTATI
# ==============================================================================

TAVOLOZZA_COLORI = [
    [1.0, 0.2, 0.2],  # rosso
    [0.2, 0.8, 0.2],  # verde
    [0.2, 0.4, 1.0],  # blu
    [1.0, 0.8, 0.0],  # giallo
    [0.8, 0.2, 1.0],  # viola
    [0.0, 0.9, 0.9],  # ciano
    [1.0, 0.5, 0.0],  # arancione
    [0.5, 1.0, 0.0],  # lime
    [1.0, 0.0, 0.6],  # magenta
    [0.0, 0.5, 1.0],  # azzurro
]


def prepara_cartella_output(nome_nuvola: str) -> str:
    """
    Crea (o sovrascrive) la cartella results/<nome_nuvola>/.
    La sovrascrittura totale è intenzionale: l'esecuzione più recente è sempre valida.
    """
    cartella = os.path.join(RESULTS_DIR, nome_nuvola)
    if os.path.exists(cartella):
        shutil.rmtree(cartella)
    os.makedirs(cartella)
    print(f"\nCartella output: {cartella}")
    return cartella


def _snapshot_matplotlib(
    pcd_originale: o3d.geometry.PointCloud,
    colori_out: np.ndarray,
    percorso: str,
    larghezza: int = 1920,
    altezza: int = 1080,
    prompt_punti_3d: np.ndarray = None,
):
    """
    Genera snapshot ad alta risoluzione (1920x1080) usando matplotlib in pura modalità CPU headless.
    Garantisce proporzioni e visibilità dei punti identiche sia per la scena completa che per i singoli tronchi.
    Se fornita una terna di punti prompt 3D, li evidenzia con marker chiari e targhette informative.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xyz = np.asarray(pcd_originale.points)
    n_punti = len(xyz)

    # Calibrazione adattiva della dimensione dei punti per risoluzione 1920x1080
    if n_punti <= 20000:
        point_size = 14.0
    elif n_punti <= 60000:
        point_size = 7.0
    elif n_punti <= 120000:
        point_size = 5.0
    else:
        point_size = max(2.0, 300000.0 / n_punti)

    dpi = 100
    fig, ax = plt.subplots(figsize=(larghezza / dpi, altezza / dpi), dpi=dpi)
    ax.set_facecolor("#FFFFFF")
    fig.patch.set_facecolor("#FFFFFF")

    # Vista dall'alto (XY), ordinata per Z crescente per sovrascrivere con i punti più alti
    ordine_z = np.argsort(xyz[:, 2])
    ax.scatter(
        xyz[ordine_z, 0], xyz[ordine_z, 1],
        c=colori_out[ordine_z],
        s=point_size, linewidths=0,
    )

    # Se forniti i punti prompt (terna Point-SAM 3D), evidenziali visibilmente sul tronco
    if prompt_punti_3d is not None and len(prompt_punti_3d) > 0:
        pts_pr = np.asarray(prompt_punti_3d)

        # Cerchio esterno fluorescente con bordo nero spesso
        ax.scatter(
            pts_pr[:, 0], pts_pr[:, 1],
            c="#00FFFF", s=280, marker="o", edgecolors="#000000", linewidths=2.5,
            zorder=20, label="Prompt Point-SAM",
        )
        # Stella interna magenta di forte contrasto
        ax.scatter(
            pts_pr[:, 0], pts_pr[:, 1],
            c="#FF0055", s=90, marker="*", zorder=21,
        )

        # Targhette con etichetta leggibile
        etichette = ["P1 (Testa)", "P2 (Centro)", "P3 (Coda)"]
        for pt_i, pt_coord in enumerate(pts_pr):
            lbl = etichette[pt_i] if pt_i < len(etichette) else f"P{pt_i+1}"
            ax.annotate(
                lbl,
                (pt_coord[0], pt_coord[1]),
                textcoords="offset points",
                xytext=(12, 10),
                fontsize=11,
                fontweight="bold",
                color="#000000",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFF00", edgecolor="#000000", alpha=0.9),
                zorder=25,
            )

    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(percorso, dpi=dpi, bbox_inches="tight", pad_inches=0, facecolor="#FFFFFF")
    plt.close(fig)


def _prova_visualizer_o3d(pcd_vis: o3d.geometry.PointCloud, percorso: str, larghezza: int, altezza: int) -> bool:
    """
    In ambienti WSL/headless, l'inizializzazione di Open3D Visualizer con GLFW fallisce
    a livello di driver grafico C++ provocando un SIGSEGV (codice 139) non intercettabile da Python.
    Restituisce False per usare direttamente _snapshot_matplotlib che è affidabile e headless-safe.
    """
    return False


def salva_snapshot_tronco(
    pcd_originale: o3d.geometry.PointCloud,
    maschera: np.ndarray,
    colore: list,
    idx_tronco: int,
    cartella: str,
    score: float,
    prompt_terna_3d: np.ndarray = None,
):
    """
    Salva uno snapshot 3D ad alta risoluzione (1920x1080) con il tronco segmentato
    nel suo colore, la scena in grigio e la terna di prompt 3D evidenziata.
    """
    colori_out = np.ones((len(pcd_originale.points), 3)) * 0.75  # grigio chiaro su sfondo bianco
    colori_out[maschera] = colore

    pcd_vis = o3d.geometry.PointCloud()
    pcd_vis.points = pcd_originale.points
    pcd_vis.colors = o3d.utility.Vector3dVector(colori_out)

    percorso = os.path.join(cartella, f"tronco_{idx_tronco:02d}_score{score:.2f}.png")

    # Usa esattamente 1920x1080 per garantire lo stesso rapporto immagine/punti di scena_completa_segmentata
    _snapshot_matplotlib(pcd_originale, colori_out, percorso, 1920, 1080, prompt_punti_3d=prompt_terna_3d)

    print(f"  Snapshot salvato: {os.path.basename(percorso)}")


def salva_scena_completa(
    pcd_originale: o3d.geometry.PointCloud,
    maschere: list,
    cartella: str,
):
    """
    Salva una vista 3D con tutti i tronchi distinguibili da colori diversi
    e il terreno/sfondo in grigio chiaro.
    Tenta Open3D Visualizer; se non disponibile (WSL headless) usa matplotlib.
    """
    colori_out = np.ones((len(pcd_originale.points), 3)) * 0.75  # grigio chiaro su sfondo bianco
    for i, maschera in enumerate(maschere):
        colore = TAVOLOZZA_COLORI[i % len(TAVOLOZZA_COLORI)]
        colori_out[maschera] = colore

    pcd_vis = o3d.geometry.PointCloud()
    pcd_vis.points = pcd_originale.points
    pcd_vis.colors = o3d.utility.Vector3dVector(colori_out)

    percorso_png = os.path.join(cartella, "scena_completa_segmentata.png")
    if not _prova_visualizer_o3d(pcd_vis, percorso_png, 1920, 1080):
        _snapshot_matplotlib(pcd_originale, colori_out, percorso_png, 1920, 1080)

    # Salva anche il file PLY con i colori della segmentazione finale
    percorso_ply = os.path.join(cartella, "nuvola_segmentata.ply")
    o3d.io.write_point_cloud(percorso_ply, pcd_vis)
    print(f"  Nuvola segmentata PLY salvata: nuvola_segmentata.ply")


def salva_immagine_rilevamento(
    immagine_2d: np.ndarray,
    maschere_2d: list,
    terne_2d: list,
    cartella: str,
):
    """
    Salva l'immagine 2D con i contorni di ogni tronco rilevato da SAM 2D
    e le 3 terne di punti prompt evidenziate (cerchi colorati con bordo bianco).
    """
    overlay = immagine_2d.copy()

    for i, (maschera_dict, terna) in enumerate(zip(maschere_2d, terne_2d)):
        if terna is None:
            continue
        colore_bgr = [int(c * 255) for c in TAVOLOZZA_COLORI[i % len(TAVOLOZZA_COLORI)]][::-1]

        # Contorno della maschera 2D
        contorno_bin = (maschera_dict["segmentation"].astype(np.uint8) * 255)
        contorni, _ = cv2.findContours(contorno_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contorni, -1, colore_bgr, 2)

        # Disegna visibilmente i 3 punti prompt (estremo A, centro, estremo B)
        for pt in terna:
            px, py = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(overlay, (px, py), 6, (255, 255, 255), -1)
            cv2.circle(overlay, (px, py), 4, colore_bgr, -1)

        # Etichetta numerica
        y_m, x_m = np.where(maschera_dict["segmentation"])
        cx, cy = int(x_m.mean()), int(y_m.mean())
        cv2.putText(overlay, f"T{i+1}", (cx - 10, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
        cv2.putText(overlay, f"T{i+1}", (cx - 10, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colore_bgr, 2)

    percorso = os.path.join(cartella, "02_rilevamento_modello1_con_terne.png")
    cv2.imwrite(percorso, overlay)
    print(f"  Immagine rilevamento salvata: 02_rilevamento_modello1_con_terne.png")


# ==============================================================================
#  MAIN - ORCHESTRAZIONE DELLA PIPELINE
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline Automatica SAM 2D + Point-SAM 3D per segmentazione tronchi"
    )
    parser.add_argument(
        "input",
        type=str,
        help="Percorso al file sorgente della nuvola (.las o .ply)",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=MAX_POINTS,
        help=f"Soglia massima di punti per lo sfoltimento (default: {MAX_POINTS}; <=0 disabilita)",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=None,
        help="Dimensione voxel per il downsampling geometrico (default: disabilitato)",
    )
    parser.add_argument(
        "--risoluzione",
        type=int,
        default=RISOLUZIONE_PROIEZIONE,
        help=f"Risoluzione dell'immagine 2D nadirale (default: {RISOLUZIONE_PROIEZIONE})",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"[ERRORE] File non trovato: {args.input}")
        sys.exit(1)

    nome_nuvola = os.path.splitext(os.path.basename(args.input))[0]
    cartella_out = prepara_cartella_output(nome_nuvola)

    # ------------------------------------------------------------------
    # STEP 1 - Caricamento e sfoltimento
    # ------------------------------------------------------------------
    pcd = carica_nuvola(args.input, max_points=args.max_points, voxel_size=args.voxel_size)

    # ------------------------------------------------------------------
    # STEP 2 - Proiezione nadirale 2D
    # ------------------------------------------------------------------
    info_proj = proietta_2d(pcd, risoluzione=args.risoluzione)

    # Salva immagine nadirale grezza
    cv2.imwrite(os.path.join(cartella_out, "01_vista_nadirale_2d.png"), info_proj["immagine"])
    print(f"  Immagine nadirale salvata: 01_vista_nadirale_2d.png")

    # ------------------------------------------------------------------
    # STEP 3 - Modello 1: SAM 2D - Rilevamento tronchi
    # ------------------------------------------------------------------
    maschere_2d = rileva_tronchi_sam2d(info_proj)

    if not maschere_2d:
        print("\n[ATTENZIONE] Nessun tronco rilevato dal Modello 1. Pipeline terminata.")
        sys.exit(0)

    # ------------------------------------------------------------------
    # STEP 4 - Estrazione terne di punti 3D
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("STEP 4 - Estrazione terne di punti 3D per tronco")
    print(f"{'='*60}")

    terne_originali = []
    terne_2d_valide = []
    maschere_2d_valide = []
    for i, m in enumerate(maschere_2d):
        terna_3d, terna_2d = estrai_terna_punti_3d(m["segmentation"], info_proj)
        if terna_3d is not None:
            terne_originali.append(terna_3d)
            terne_2d_valide.append(terna_2d)
            maschere_2d_valide.append(m)
            print(f"  Tronco {i+1}: 3 prompt estratti (estremo A, centro, estremo B)")
        else:
            print(f"  Tronco {i+1}: maschera non valida, ignorata")

    if not terne_originali:
        print("[ATTENZIONE] Nessuna terna valida estratta. Pipeline terminata.")
        sys.exit(0)

    # Salva immagine 2D con rilevamenti e prompt evidenziati
    salva_immagine_rilevamento(info_proj["immagine"], maschere_2d_valide, terne_2d_valide, cartella_out)

    print(f"\nTronchi validi da segmentare: {len(terne_originali)}")

    # ------------------------------------------------------------------
    # STEP 5 - Modello 2: Point-SAM 3D (ROI locale + prompt negativi + filtri 3D)
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("STEP 5 - Modello 2: Point-SAM 3D - Segmentazione ROI locale")
    print(f"{'='*60}")

    pcsam = carica_pcsam()

    xyz = np.asarray(pcd.points).astype(np.float32)
    rgb = np.asarray(pcd.colors).astype(np.float32)  # già in [0,1]
    centri_tronchi = np.array([t[1] for t in terne_originali], dtype=np.float32)

    maschere_3d_raw = []
    logits_3d = []
    scores_3d = []

    for i, (m_2d, terna_xyz) in enumerate(zip(maschere_2d_valide, terne_originali)):
        print(f"\n  Segmentazione tronco {i+1}/{len(terne_originali)} (ROI locale + prompt negativi)...")
        altri_centri = np.delete(centri_tronchi, i, axis=0) if len(centri_tronchi) > 1 else np.empty((0, 3), dtype=np.float32)

        maschera, logits_glob, score = segmenta_tronco_roi(
            pcsam, xyz, rgb, info_proj, m_2d, terna_xyz, altri_centri
        )
        print(f"  Punti candidati post-filtri 3D: {maschera.sum():,} (IoU score: {score:.3f})")

        maschere_3d_raw.append(maschera)
        logits_3d.append(logits_glob)
        scores_3d.append(score)

    # Risoluzione conflitti: assegna eventuali punti contesi al tronco con logit più alto
    maschere_3d = risolvi_conflitti_maschere(maschere_3d_raw, logits_3d)

    for i, (maschera, score, terna_xyz) in enumerate(zip(maschere_3d, scores_3d, terne_originali)):
        print(f"  Tronco {i+1}: {maschera.sum():,} punti finali (score {score:.3f})")
        colore = TAVOLOZZA_COLORI[i % len(TAVOLOZZA_COLORI)]
        salva_snapshot_tronco(pcd, maschera, colore, i + 1, cartella_out, score, prompt_terna_3d=terna_xyz)

    # ------------------------------------------------------------------
    # OUTPUT FINALE
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("OUTPUT - Salvataggio risultati finali")
    print(f"{'='*60}")

    salva_scena_completa(pcd, maschere_3d, cartella_out)

    print(f"\n{'='*60}")
    print(f"Pipeline completata con successo!")
    print(f"  Tronchi segmentati: {len(maschere_3d)}")
    print(f"  Output salvato in : {cartella_out}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
