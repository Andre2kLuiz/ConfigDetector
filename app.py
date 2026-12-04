import base64
import html
import io
import os
import random
import re
import shutil
import time
from collections import Counter

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml
from PIL import Image
from ultralytics import YOLO

try:
    from streamlit_drawable_canvas_fix import st_canvas
except ModuleNotFoundError:
    from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="ConfigDetector", page_icon="🔍", layout="wide")

# ---------------------------------------------------------------- Caminhos
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PROJECT_DIR = os.path.join(BASE_DIR, "projeto")
IMG_DIR = os.path.join(PROJECT_DIR, "images")
LBL_DIR = os.path.join(PROJECT_DIR, "labels")
CLASSES_FILE = os.path.join(PROJECT_DIR, "classes.txt")
DATASET_DIR = os.path.join(BASE_DIR, "dataset_treino")
RUNS_DIR = os.path.join(BASE_DIR, "runs")

for d in (MODELS_DIR, IMG_DIR, LBL_DIR):
    os.makedirs(d, exist_ok=True)

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
CANVAS_W = 680
PAGES = ["📝  1. Anotar", "⚙️  2. Treinar", "🎯  3. Detectar"]

# Cor fixa para cada classe: a mesma cor aparece no canvas, nos chips e na detecção.
PALETTE = ["#0f9d76", "#e8590c", "#3b82f6", "#c026d3", "#d4a017",
           "#ef4444", "#14b8a6", "#8b5cf6", "#f97316", "#64748b"]
NEW_BOX = "#facc15"  # caixas desenhadas que ainda não foram salvas

# ---------------------------------------------------------------- Estilo (CSS)
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --accent: #0f9d76;
  --accent-soft: color-mix(in srgb, #0f9d76 14%, transparent);
  --line: color-mix(in srgb, var(--text-color, #1f2937) 16%, transparent);
  --radius: 10px;
}

html, body, .stApp, button, input, textarea, select {
  font-family: 'IBM Plex Sans', system-ui, sans-serif;
}
h1, h2, h3, .brand-name {
  font-family: 'Bricolage Grotesque', 'IBM Plex Sans', sans-serif !important;
  letter-spacing: -0.02em;
}

/* Estrutura geral */
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* Cabeçalho da página */
.page-head { margin-bottom: 1.4rem; }
.page-head h1 { font-size: 2.1rem; font-weight: 700; margin: 0 0 .25rem 0; padding: 0; }
.page-head p { font-size: 1.02rem; opacity: .72; margin: 0; max-width: 62ch; }

/* Barra lateral */
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
.brand { display: flex; align-items: center; gap: .6rem; margin: .2rem 0 1.2rem 0; }
.brand-mark {
  width: 34px; height: 34px; border-radius: 9px; display: grid; place-items: center;
  background: var(--accent); color: #fff; font-size: 1.1rem;
}
.brand-name { font-size: 1.25rem; font-weight: 700; line-height: 1.1; }
.brand-sub { font-size: .8rem; opacity: .65; }

[data-testid="stSidebar"] div[role="radiogroup"] { gap: .25rem; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
  width: 100%; padding: .55rem .8rem; border-radius: var(--radius);
  border: 1px solid transparent; cursor: pointer; transition: background .15s, border-color .15s;
}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: var(--accent-soft); }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: var(--accent-soft); border-color: var(--accent); font-weight: 600;
}

.status-title { font-weight: 600; font-size: .85rem; margin: 1.4rem 0 .5rem 0; opacity: .8; }
.status { display: flex; align-items: center; gap: .55rem; font-size: .88rem; padding: .18rem 0; opacity: .7; }
.status.ok { opacity: 1; }
.status .dot { width: 12px; height: 12px; border-radius: 50%; border: 2px solid var(--line); flex: none; }
.status.ok .dot { background: var(--accent); border-color: var(--accent); }

/* Métricas */
[data-testid="stMetric"] {
  border: 1px solid var(--line); border-radius: var(--radius);
  padding: .8rem 1rem; background: var(--secondary-background-color);
}
[data-testid="stMetricLabel"] { opacity: .75; }
[data-testid="stMetricValue"] { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; }

/* Botões */
.stButton > button, .stDownloadButton > button {
  border-radius: var(--radius); font-weight: 500; padding: .5rem 1rem;
  transition: transform .08s ease, box-shadow .15s ease, border-color .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--accent); color: var(--accent); }
.stButton > button:active, .stDownloadButton > button:active { transform: scale(.98); }
.stButton > button[kind="primary"] { background: var(--accent); border-color: var(--accent); color: #fff; }
.stButton > button[kind="primary"]:hover { filter: brightness(1.08); color: #fff; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline: 3px solid var(--accent-soft); outline-offset: 2px; }

/* Abas, expanders, containers */
.stTabs [data-baseweb="tab-list"] { gap: .4rem; }
.stTabs [data-baseweb="tab"] { font-weight: 500; padding: .5rem .9rem; }
.stTabs [aria-selected="true"] { color: var(--accent); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); }
[data-testid="stExpander"] { border-radius: var(--radius); border: 1px solid var(--line); }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: var(--radius); }

/* Envio de arquivos e canvas */
[data-testid="stFileUploaderDropzone"] {
  border: 2px dashed color-mix(in srgb, var(--accent) 55%, transparent);
  border-radius: var(--radius); background: var(--accent-soft);
}
iframe[title="streamlit_drawable_canvas.st_canvas"] {
  border: 1px solid var(--line); border-radius: var(--radius);
}

/* Chips de classe */
.chips { display: flex; flex-wrap: wrap; gap: .4rem; margin: .3rem 0 .6rem 0; }
.chip {
  display: inline-flex; align-items: center; gap: .45rem; padding: .22rem .7rem;
  border-radius: 999px; border: 1px solid var(--line); font-size: .86rem;
  background: var(--secondary-background-color);
}
.chip i { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.chip b { font-weight: 600; opacity: .7; }

/* Estado vazio */
.empty {
  border: 2px dashed var(--line); border-radius: var(--radius); padding: 2.2rem 1.5rem;
  text-align: center; margin: 1rem 0;
}
.empty h3 { margin: 0 0 .3rem 0; font-size: 1.25rem; }
.empty p { margin: 0; opacity: .7; max-width: 52ch; display: inline-block; }

.hint { font-size: .86rem; opacity: .72; line-height: 1.45; }
.legend-new { display: inline-block; width: 10px; height: 10px; border-radius: 2px; background: #facc15; margin-right: .4rem; }

@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
@media (max-width: 800px) {
  .page-head h1 { font-size: 1.6rem; }
}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------- Componentes de interface
def class_color(i):
    return PALETTE[int(i) % len(PALETTE)]


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rgba(h, a):
    r, g, b = hex_to_rgb(h)
    return f"rgba({r},{g},{b},{a})"


def image_data_url(img, w, h):
    """Converte a imagem redimensionada em data URL (PNG em base64)."""
    buf = io.BytesIO()
    img.resize((w, h)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def page_header(title, subtitle):
    st.markdown(
        f"<div class='page-head'><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def chips(items):
    """items: lista de (nome, indice_da_cor, contagem ou None)."""
    parts = []
    for name, idx, count in items:
        extra = f" <b>{count}</b>" if count is not None else ""
        parts.append(
            f"<span class='chip'><i style='background:{class_color(idx)}'></i>"
            f"{html.escape(str(name))}{extra}</span>"
        )
    st.markdown(f"<div class='chips'>{''.join(parts)}</div>", unsafe_allow_html=True)


def empty_state(title, text):
    st.markdown(
        f"<div class='empty'><h3>{html.escape(title)}</h3><p>{html.escape(text)}</p></div>",
        unsafe_allow_html=True,
    )


def flash(msg, icon="✅"):
    """Guarda uma mensagem para aparecer como aviso na próxima execução."""
    st.session_state["_flash"] = (msg, icon)


def show_flash():
    f = st.session_state.pop("_flash", None)
    if f:
        st.toast(f[0], icon=f[1])


def go_to(i):
    st.session_state["nav"] = PAGES[i]


# ---------------------------------------------------------------- Utilitários YOLO
def load_classes():
    if os.path.exists(CLASSES_FILE):
        with open(CLASSES_FILE, encoding="utf-8") as f:
            return [l.strip() for l in f if l.strip()]
    return []


def save_classes(classes):
    with open(CLASSES_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(classes))


def list_images():
    return sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith(IMG_EXT))


def label_path(img_name):
    return os.path.join(LBL_DIR, os.path.splitext(img_name)[0] + ".txt")


def read_yolo_labels(img_name):
    """Retorna lista de [classe, xc, yc, w, h] normalizados (formato YOLO)."""
    rows = []
    p = label_path(img_name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) == 5:
                    rows.append([int(float(parts[0]))] + [float(x) for x in parts[1:]])
    return rows


def write_yolo_labels(img_name, rows):
    with open(label_path(img_name), "w", encoding="utf-8") as f:
        for c, xc, yc, w, h in rows:
            f.write(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def canvas_rect_to_yolo(obj, scale, W, H):
    """Converte um retângulo do canvas (pixels da tela) em YOLO normalizado."""
    w = obj["width"] * obj.get("scaleX", 1) / scale
    h = obj["height"] * obj.get("scaleY", 1) / scale
    x1 = obj["left"] / scale
    y1 = obj["top"] / scale
    xc = min(max((x1 + w / 2) / W, 0), 1)
    yc = min(max((y1 + h / 2) / H, 0), 1)
    return xc, yc, min(w / W, 1), min(h / H, 1)


def same_box(a, b, tol=0.01):
    """Duas caixas YOLO (xc, yc, w, h) são iguais se cada valor difere no máximo `tol`."""
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def remove_class(classe_nome):
    classes = load_classes()
    idx = classes.index(classe_nome)
    classes.pop(idx)
    save_classes(classes)
    for n in list_images():
        novas = []
        for c, xc, yc, w, h in read_yolo_labels(n):
            if c == idx:
                continue  # apaga as caixas da classe removida
            if c > idx:
                c -= 1  # renumera as classes seguintes
            novas.append([c, xc, yc, w, h])
        write_yolo_labels(n, novas)


def step_image(delta):
    imgs = list_images()
    if not imgs:
        return
    cur = st.session_state.get("img_sel")
    i = imgs.index(cur) if cur in imgs else 0
    st.session_state["img_sel"] = imgs[(i + delta) % len(imgs)]


def add_classes_cb():
    novas = [c.strip() for c in st.session_state.get("new_cls", "").split(",") if c.strip()]
    atuais = load_classes()
    add = [c for c in dict.fromkeys(novas) if c not in atuais]
    if add:
        save_classes(atuais + add)
        flash(f"{len(add)} classe(s) adicionada(s): {', '.join(add)}")
    elif novas:
        flash("Essas classes já existem.", "ℹ️")
    st.session_state["new_cls"] = ""


# ---------------------------------------------------------------- Etapa 1: Anotação
def page_anotacao():
    page_header(
        "Anotar componentes",
        "Envie as fotos, defina as classes e desenhe uma caixa em volta de cada componente.",
    )

    classes = load_classes()
    images = list_images()
    all_rows = {n: read_yolo_labels(n) for n in images}
    annotated = sum(1 for r in all_rows.values() if r)
    total = Counter()
    for rows_ in all_rows.values():
        for r in rows_:
            if r[0] < len(classes):
                total[classes[r[0]]] += 1

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Imagens", len(images))
    m2.metric("Anotadas", f"{annotated}/{len(images)}")
    m3.metric("Caixas", sum(len(r) for r in all_rows.values()))
    m4.metric("Classes", len(classes))

    # ------ Imagens e classes
    with st.expander("📁 Imagens e classes", expanded=not images or not classes):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("**Imagens**")
            if "upl_key" not in st.session_state:
                st.session_state.upl_key = 0
            uploads = st.file_uploader(
                "Arraste as imagens para cá ou clique para escolher",
                type=[e.strip(".") for e in IMG_EXT],
                accept_multiple_files=True,
                key=f"upl_{st.session_state.upl_key}",
            )
            if uploads:
                novas, puladas = 0, 0
                for f in uploads:
                    path = os.path.join(IMG_DIR, os.path.basename(f.name))
                    if os.path.exists(path):
                        puladas += 1
                        continue
                    with open(path, "wb") as out:
                        out.write(f.getbuffer())
                    novas += 1
                msg = f"{novas} imagem(ns) adicionada(s)."
                if puladas:
                    msg += f" {puladas} já existia(m) e foi(ram) ignorada(s)."
                flash(msg)
                st.session_state.upl_key += 1  # limpa o campo de envio
                st.rerun()

        with c2:
            st.markdown("**Classes**")
            if classes:
                chips([(c, i, total.get(c, 0)) for i, c in enumerate(classes)])
            else:
                st.caption("Nenhuma classe ainda. Adicione os tipos de componente que quer detectar.")
            st.text_input(
                "Adicionar classes (separe por vírgula)",
                key="new_cls",
                placeholder="ex: resistor, led, capacitor",
            )
            st.button("Adicionar classes", on_click=add_classes_cb)

            if classes:
                with st.popover("🗑️ Remover uma classe"):
                    classe_rm = st.selectbox("Classe a remover", classes, key="rm_cls")
                    st.caption(
                        f"Isso apaga a classe e as **{total.get(classe_rm, 0)}** caixa(s) dela em todas as imagens."
                    )
                    if st.button("Remover classe e suas caixas", type="primary"):
                        remove_class(classe_rm)
                        for k in list(st.session_state.keys()):
                            if k.startswith(("ver_", "canvas_", "editor_")):
                                st.session_state.pop(k)
                        flash(f"Classe '{classe_rm}' removida.", "🗑️")
                        st.rerun()

    if not images or not classes:
        faltam = []
        if not images:
            faltam.append("enviar ao menos uma imagem")
        if not classes:
            faltam.append("adicionar ao menos uma classe")
        empty_state("Falta pouco para começar", "Abra o painel acima e " + " e ".join(faltam) + ".")
        return

    # ------ Área de trabalho: canvas à esquerda, controles à direita
    if st.session_state.get("img_sel") not in images:
        st.session_state["img_sel"] = images[0]
    if st.session_state.get("cls_sel") not in classes:
        st.session_state["cls_sel"] = classes[0]

    left, right = st.columns([3, 2], gap="large")

    with left:
        n1, n2, n3 = st.columns([1, 6, 1], vertical_alignment="bottom")
        n1.button("◀", on_click=step_image, args=(-1,), help="Imagem anterior", width="stretch")
        img_name = n2.selectbox(
            "Imagem",
            images,
            key="img_sel",
            format_func=lambda n: ("✅ " if all_rows[n] else "⬜ ") + n,
        )
        n3.button("▶", on_click=step_image, args=(1,), help="Próxima imagem", width="stretch")

        ver_key = f"ver_{img_name}"
        st.session_state.setdefault(ver_key, 0)
        ver = st.session_state[ver_key]

        img = Image.open(os.path.join(IMG_DIR, img_name)).convert("RGB")
        W, H = img.size
        scale = CANVAS_W / W
        canvas_h = int(H * scale)
        rows = all_rows[img_name]

        st.caption("Arraste sobre a imagem para desenhar uma caixa. Use a barra abaixo do canvas para desfazer ou apagar.")

        # A imagem vai como primeiro objeto do desenho inicial (fundo), e as caixas salvas depois
        initial = {
            "version": "4.4.0",
            "objects": [
                {
                    "type": "image",
                    "left": 0,
                    "top": 0,
                    "scaleX": 1,
                    "scaleY": 1,
                    "angle": 0,
                    "selectable": False,
                    "evented": False,
                    "src": image_data_url(img, CANVAS_W, canvas_h),
                },
                *[
                    {
                        "type": "rect",
                        "left": (xc - w / 2) * W * scale,
                        "top": (yc - h / 2) * H * scale,
                        "width": w * W * scale,
                        "height": h * H * scale,
                        "scaleX": 1, "scaleY": 1, "angle": 0,
                        "fill": rgba(class_color(c), 0.18),
                        "stroke": class_color(c), "strokeWidth": 2,
                    }
                    for c, xc, yc, w, h in rows
                ],
            ],
        }

        canvas = st_canvas(
            fill_color=rgba(NEW_BOX, 0.2),
            stroke_width=2,
            stroke_color=NEW_BOX,
            background_image=None,
            initial_drawing=initial,
            drawing_mode="rect",
            update_streamlit=True,
            width=CANVAS_W,
            height=canvas_h,
            key=f"canvas_{img_name}_{ver}",
        )

        # Converte todas as caixas do canvas para YOLO e separa as que não existem no arquivo.
        # Comparar pelas coordenadas é mais confiável do que comparar pela posição na lista.
        drawn_yolo = [
            canvas_rect_to_yolo(o, scale, W, H)
            for o in (canvas.json_data or {}).get("objects", [])
            if o.get("type") == "rect"
        ]
        novas = [
            b for b in drawn_yolo
            if not any(same_box(b, (r[1], r[2], r[3], r[4])) for r in rows)
        ]

    with right:
        st.markdown("**Classe das próximas caixas**")
        cls_sel = st.radio(
            "Classe das próximas caixas",
            classes,
            key="cls_sel",
            label_visibility="collapsed",
            format_func=lambda c: f"{c}  ({total.get(c, 0)})",
        )
        chips([(c, i, None) for i, c in enumerate(classes)])
        st.markdown(
            "<div class='hint'>Caixas salvas aparecem na cor da classe. "
            "<span class='legend-new'></span>Amarelo é uma caixa nova, ainda não salva.</div>",
            unsafe_allow_html=True,
        )
        st.write("")

        st.checkbox("Ir para a próxima imagem depois de salvar", key="auto_next")

        def salvar_novas():
            idx = classes.index(cls_sel)
            extra = [[idx, *b] for b in novas]
            write_yolo_labels(img_name, rows + extra)
            st.session_state[ver_key] += 1
            flash(f"{len(extra)} caixa(s) salva(s) como '{cls_sel}'.")
            if st.session_state.get("auto_next"):
                step_image(1)

        st.button(
            f"💾 Salvar {len(novas)} caixa(s) como '{cls_sel}'" if novas else "💾 Salvar caixas novas",
            type="primary",
            disabled=not novas,
            on_click=salvar_novas,
            width="stretch",
            help="Desenhe um retângulo na imagem para liberar este botão.",
        )

        with st.popover("🧹 Limpar caixas desta imagem", disabled=not rows, width="stretch"):
            st.caption(f"Apaga as {len(rows)} caixa(s) salvas em `{img_name}`.")
            if st.button("Limpar caixas", type="primary", key="btn_clear"):
                write_yolo_labels(img_name, [])
                st.session_state[ver_key] += 1
                flash("Caixas removidas.", "🧹")
                st.rerun()

        with st.popover("🗑️ Remover esta imagem", width="stretch"):
            st.caption(f"Apaga `{img_name}` e as caixas dela. Não dá para desfazer.")
            if st.button("Remover imagem", type="primary", key="btn_rm_img"):
                os.remove(os.path.join(IMG_DIR, img_name))
                lp = label_path(img_name)
                if os.path.exists(lp):
                    os.remove(lp)
                flash("Imagem removida.", "🗑️")
                st.rerun()

        st.markdown(
            "<div class='hint'>Para corrigir uma caixa já salva, edite os valores na aba "
            "<b>Caixas salvas</b> logo abaixo.</div>",
            unsafe_allow_html=True,
        )

    # ------ Dados da imagem atual
    tab_caixas, tab_yolo = st.tabs(["Caixas salvas", "Formato YOLO"])

    with tab_caixas:
        if rows:
            df = pd.DataFrame([
                {
                    "classe": classes[c] if c < len(classes) else None,
                    "x_centro": xc, "y_centro": yc, "largura": w, "altura": h,
                }
                for c, xc, yc, w, h in rows
            ])
            edited = st.data_editor(
                df,
                num_rows="dynamic",
                width="stretch",
                key=f"editor_{img_name}_{ver}",
                column_config={
                    "classe": st.column_config.SelectboxColumn("Classe", options=classes, required=True),
                    "x_centro": st.column_config.NumberColumn("Centro X", min_value=0.0, max_value=1.0, format="%.4f"),
                    "y_centro": st.column_config.NumberColumn("Centro Y", min_value=0.0, max_value=1.0, format="%.4f"),
                    "largura": st.column_config.NumberColumn("Largura", min_value=0.0, max_value=1.0, format="%.4f"),
                    "altura": st.column_config.NumberColumn("Altura", min_value=0.0, max_value=1.0, format="%.4f"),
                },
            )
            st.caption("Mude a classe ou os valores, ou selecione uma linha e apague. Depois clique em salvar.")
            if st.button("💾 Salvar alterações da tabela"):
                novo = []
                for r in edited.to_dict("records"):
                    coords = [r["x_centro"], r["y_centro"], r["largura"], r["altura"]]
                    if r["classe"] in classes and all(pd.notna(v) for v in coords):
                        novo.append([classes.index(r["classe"]), *coords])
                write_yolo_labels(img_name, novo)
                st.session_state[ver_key] += 1
                flash("Tabela salva.")
                st.rerun()
        else:
            st.info("Nenhuma caixa salva nesta imagem. Desenhe retângulos sobre os componentes e salve.")

    with tab_yolo:
        st.caption("Cada linha é `classe x_centro y_centro largura altura`, com valores entre 0 e 1.")
        salvas = read_yolo_labels(img_name)
        linhas = [f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in salvas]
        linhas += [f"(novo, não salvo) {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for xc, yc, w, h in novas]
        texto = "\n".join(linhas)
        st.code(texto or "(sem caixas)", language="text")
        st.download_button(
            "📥 Baixar .txt YOLO",
            "\n".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in salvas),
            file_name=os.path.splitext(img_name)[0] + ".txt",
        )

    st.divider()
    pronto = annotated >= 1
    st.button(
        "Continuar para o treino",
        type="primary",
        disabled=not pronto,
        on_click=go_to,
        args=(1,),
    )
    if not pronto:
        st.caption("Anote pelo menos 1 imagem para liberar o treino.")


# ---------------------------------------------------------------- Etapa 2: Augmentação e treino
def draw_boxes(img_arr, bboxes, labels, classes):
    out = img_arr.copy()
    H, W = out.shape[:2]
    for (xc, yc, w, h), c in zip(bboxes, labels):
        col = hex_to_rgb(class_color(c))
        x1, y1 = int((xc - w / 2) * W), int((yc - h / 2) * H)
        x2, y2 = int((xc + w / 2) * W), int((yc + h / 2) * H)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, classes[int(c)] if int(c) < len(classes) else str(c), (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return out


def save_sample(img_arr, rows, base, split):
    Image.fromarray(img_arr).save(os.path.join(DATASET_DIR, "images", split, f"{base}.jpg"))
    with open(os.path.join(DATASET_DIR, "labels", split, f"{base}.txt"), "w") as f:
        for c, xc, yc, w, h in rows:
            f.write(f"{int(c)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def split_sizes(total_images, val_ratio):
    if total_images == 1:
        return 1, 1  # com uma única imagem, ela serve para treino e validação
    n_val = min(total_images - 1, max(1, round(total_images * val_ratio)))
    return n_val, total_images - n_val


def build_dataset(images, classes, val_ratio, aug_total, compose):
    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    for s in ("train", "val"):
        os.makedirs(os.path.join(DATASET_DIR, "images", s))
        os.makedirs(os.path.join(DATASET_DIR, "labels", s))

    shuffled = images[:]
    random.Random(42).shuffle(shuffled)
    if len(shuffled) == 1:
        # Uma única imagem: a original vai para validação e para treino (com as cópias aumentadas)
        val_set, train_set = shuffled[:], shuffled[:]
    else:
        n_val, _ = split_sizes(len(shuffled), val_ratio)
        val_set, train_set = shuffled[:n_val], shuffled[n_val:]

    for name in val_set:  # validação: somente originais
        base = os.path.splitext(name)[0]
        img = np.array(Image.open(os.path.join(IMG_DIR, name)).convert("RGB"))
        save_sample(img, read_yolo_labels(name), base, "val")

    n_tr_orig = len(train_set)
    for i_img, name in enumerate(train_set):  # treino: originais + aumentadas
        base = os.path.splitext(name)[0]
        img = np.array(Image.open(os.path.join(IMG_DIR, name)).convert("RGB"))
        rows = read_yolo_labels(name)
        save_sample(img, rows, base, "train")
        if compose is None:
            continue
        # distribui o total de aumentadas entre as imagens (as primeiras recebem o resto)
        n_copies = aug_total // n_tr_orig + (1 if i_img < aug_total % n_tr_orig else 0)
        for k in range(n_copies):
            for _ in range(5):  # tenta de novo se a variação cortou todas as caixas
                out = compose(
                    image=img,
                    bboxes=[r[1:] for r in rows],
                    class_labels=[r[0] for r in rows],
                )
                if out["bboxes"] or not rows:
                    break
            new_rows = [[c, *b] for b, c in zip(out["bboxes"], out["class_labels"])]
            save_sample(out["image"], new_rows, f"{base}_aug{k}", "train")

    cfg = {
        "path": DATASET_DIR,
        "train": "images/train",
        "val": "images/val",
        "names": {i: c for i, c in enumerate(classes)},
    }
    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    n_tr = len(os.listdir(os.path.join(DATASET_DIR, "images", "train")))
    n_va = len(os.listdir(os.path.join(DATASET_DIR, "images", "val")))
    return yaml_path, n_tr, n_va


def fmt_time(seconds):
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    return f"{m}min {s:02d}s" if m < 60 else f"{m // 60}h {m % 60:02d}min"


def train_model(yaml_path, base_model, epochs, imgsz, batch, name, progress):
    model = YOLO(base_model)
    t0 = time.time()

    def on_epoch_end(trainer):
        done = trainer.epoch + 1
        total_ep = trainer.epochs
        eta = (time.time() - t0) / done * (total_ep - done)
        txt = f"Época {done}/{total_ep} · faltam cerca de {fmt_time(eta)}"
        m50 = (getattr(trainer, "metrics", None) or {}).get("metrics/mAP50(B)")
        if m50 is not None:
            txt += f" · mAP50 {m50:.2f}"
        progress.progress(min(1.0, done / total_ep), text=txt)

    model.add_callback("on_train_epoch_end", on_epoch_end)
    model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=RUNS_DIR,
        name=name,
        exist_ok=True,
        verbose=False,
    )
    return os.path.join(RUNS_DIR, name, "weights", "best.pt")


PRESETS = {
    "Leve": dict(aug_h=True, aug_v=False, aug_rot=False, aug_scale=False,
                 aug_bright=True, aug_hue=False, aug_blur=False, aug_noise=False, n_aug=2),
    "Equilibrada": dict(aug_h=True, aug_v=False, aug_rot=True, aug_scale=True,
                        aug_bright=True, aug_hue=True, aug_blur=False, aug_noise=False, n_aug=5),
    "Forte": dict(aug_h=True, aug_v=True, aug_rot=True, aug_scale=True,
                  aug_bright=True, aug_hue=True, aug_blur=True, aug_noise=True, n_aug=10),
}


def apply_preset():
    st.session_state.update(PRESETS[st.session_state["preset"]])


def gpu_available():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def page_treino():
    page_header(
        "Aumentar dados e treinar",
        "Gere variações das suas fotos para o modelo aprender melhor e depois treine o detector.",
    )

    classes = load_classes()
    images = list_images()
    labeled = [n for n in images if read_yolo_labels(n)]

    if not images or not classes or not labeled:
        empty_state(
            "Ainda não dá para treinar",
            "Defina as classes e anote pelo menos 1 imagem na etapa 1.",
        )
        st.button("Voltar para a anotação", on_click=go_to, args=(0,))
        return

    if len(images) == 1:
        st.info(
            "Você está treinando com 1 imagem. As cópias aumentadas são o que dá variedade ao treino, "
            "então mantenha as variações ativas e use 10 cópias ou mais. "
            "Como a validação usa a mesma imagem, as métricas serão otimistas: teste o modelo na etapa 3 com fotos novas."
        )
    elif len(labeled) < len(images):
        st.info(
            f"{len(images) - len(labeled)} imagem(ns) ainda não têm caixas. "
            "Elas entram no treino como exemplos sem objetos."
        )

    # valores iniciais dos controles (sem passar value=, para a predefinição poder alterá-los)
    for k, v in PRESETS["Equilibrada"].items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("preset", "Equilibrada")
    st.session_state.setdefault("aug_mode", "Total de imagens de treino")
    st.session_state.setdefault("target_total", 901)
    st.session_state.setdefault("rot_limit", 15)
    st.session_state.setdefault("val_ratio", 0.2)

    # ------ 1. Augmentação
    with st.container(border=True):
        st.subheader("1. Variar as imagens")
        st.caption(
            "Cada foto de treino ganha cópias levemente alteradas (giradas, mais claras, com zoom). "
            "O modelo aprende a reconhecer o componente em situações diferentes."
        )
        st.selectbox("Predefinição", list(PRESETS), key="preset", on_change=apply_preset,
                     help="Preenche as opções abaixo. Você pode ajustar cada uma depois.")

        c1, c2 = st.columns(2, gap="large")
        with c1:
            hflip = st.checkbox("Espelhar na horizontal", key="aug_h")
            vflip = st.checkbox("Espelhar na vertical", key="aug_v")
            rot = st.checkbox("Girar", key="aug_rot")
            rot_limit = st.slider("Ângulo máximo da rotação (graus)", 5, 45, key="rot_limit", disabled=not rot)
            scale_on = st.checkbox("Aproximar e afastar (zoom)", key="aug_scale")
        with c2:
            bright = st.checkbox("Mudar brilho e contraste", key="aug_bright")
            hue = st.checkbox("Mudar matiz e saturação", key="aug_hue")
            blur = st.checkbox("Desfocar", key="aug_blur")
            noise = st.checkbox("Adicionar ruído", key="aug_noise")

        st.radio("Como definir a quantidade de imagens aumentadas",
                 ["Total de imagens de treino", "Cópias por imagem"],
                 horizontal=True, key="aug_mode")
        c3, c4 = st.columns(2, gap="large")
        with c3:
            if st.session_state["aug_mode"] == "Cópias por imagem":
                n_aug = st.slider("Cópias por imagem de treino", 0, 20, key="n_aug",
                                  help="Mais cópias deixam o treino mais lento.")
                target_total = None
            else:
                target_total = st.number_input(
                    "Total de imagens de treino (originais + aumentadas)",
                    min_value=1, max_value=20000, step=1, key="target_total",
                    help="O app gera as cópias que faltam para chegar a este total, divididas entre as imagens de treino.")
                n_aug = 0
        val_ratio = c4.slider("Parte das imagens usada para validar", 0.1, 0.4, step=0.05, key="val_ratio",
                              help="Essas imagens ficam de fora do treino e servem para medir a qualidade.")

        tfs = []
        if hflip: tfs.append(A.HorizontalFlip(p=0.5))
        if vflip: tfs.append(A.VerticalFlip(p=0.5))
        if rot: tfs.append(A.Rotate(limit=rot_limit, p=0.5, border_mode=cv2.BORDER_CONSTANT))
        if scale_on: tfs.append(A.RandomScale(scale_limit=0.2, p=0.5))
        if bright: tfs.append(A.RandomBrightnessContrast(p=0.5))
        if hue: tfs.append(A.HueSaturationValue(p=0.5))
        if blur: tfs.append(A.Blur(blur_limit=3, p=0.3))
        if noise: tfs.append(A.GaussNoise(p=0.3))

        compose = None
        if tfs:
            compose = A.Compose(
                tfs,
                bbox_params=A.BboxParams(
                    format="yolo", label_fields=["class_labels"],
                    min_visibility=0.3, clip=True,
                ),
            )

        n_val, n_train = split_sizes(len(images), val_ratio)
        if target_total is not None:
            aug_total = max(0, int(target_total) - n_train) if compose else 0
            if compose is None and int(target_total) > n_train:
                st.warning("Ative pelo menos uma variação acima para gerar as imagens aumentadas.")
        else:
            aug_total = n_aug * n_train if compose else 0
        total_train = n_train + aug_total
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Originais no treino", n_train)
        s2.metric("Aumentadas geradas", aug_total)
        s3.metric("Total no treino", total_train)
        s4.metric("Validação", n_val)

    # ------ 2. Pré-visualização
    with st.container(border=True):
        st.subheader("2. Ver exemplos")
        if not labeled:
            st.caption("Anote ao menos uma imagem para ver exemplos.")
        elif compose is None:
            st.caption("Ative pelo menos uma variação acima para ver exemplos.")
        else:
            p1, p2 = st.columns([3, 1], vertical_alignment="bottom")
            ex_name = p1.selectbox("Imagem do exemplo", labeled)
            gerar = p2.button("🎲 Gerar exemplos", width="stretch")
            if gerar:
                img = np.array(Image.open(os.path.join(IMG_DIR, ex_name)).convert("RGB"))
                rows = read_yolo_labels(ex_name)
                cols = st.columns(4)
                cols[0].image(draw_boxes(img, [r[1:] for r in rows], [r[0] for r in rows], classes),
                              caption="Original", width="stretch")
                for i in range(1, 4):
                    out = compose(image=img, bboxes=[r[1:] for r in rows], class_labels=[r[0] for r in rows])
                    cols[i].image(draw_boxes(out["image"], out["bboxes"], out["class_labels"], classes),
                                  caption=f"Variação {i}", width="stretch")
            else:
                st.caption("Clique em gerar para comparar a original com três variações. As caixas acompanham as mudanças.")

    # ------ 3. Treinamento
    with st.container(border=True):
        st.subheader("3. Treinar o modelo")
        if gpu_available():
            st.caption("🟢 Placa de vídeo (GPU) detectada. O treino deve ser rápido.")
        else:
            st.caption("🟠 Sem GPU: o treino roda na CPU e pode demorar. Comece com poucas épocas e o modelo yolo11n.")

        base = st.selectbox(
            "Modelo base (pré-treinado)",
            ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt"],
            help="Os modelos terminados em n são os menores e mais rápidos. Os terminados em s são mais precisos e mais lentos.",
        )
        c5, c6, c7 = st.columns(3)
        epochs = c5.number_input("Épocas", 1, 500, 50, help="Quantas vezes o modelo percorre todo o dataset.")
        imgsz = c6.selectbox("Tamanho da imagem", [320, 416, 640], index=2,
                             help="Tamanhos menores treinam mais rápido, mas perdem detalhes.")
        batch = c7.selectbox("Imagens por lote", [4, 8, 16, 32], index=1,
                             help="Se der erro de memória, escolha um valor menor.")
        nome = st.text_input("Nome do novo modelo", "meu_modelo")
        nome_limpo = re.sub(r"[^\w-]", "_", nome.strip()) or "modelo"
        if os.path.exists(os.path.join(MODELS_DIR, f"{nome_limpo}.pt")):
            st.warning(f"Já existe `models/{nome_limpo}.pt`. Se continuar, ele será substituído.")

        if st.button("🚀 Gerar dataset e treinar", type="primary", width="stretch"):
            ok = False
            with st.status("Preparando o treino…", expanded=True) as status:
                try:
                    st.write("Gerando o dataset com originais e variações…")
                    yaml_path, n_tr, n_va = build_dataset(images, classes, val_ratio, aug_total, compose)
                    st.write(f"Dataset pronto: **{n_tr}** imagens de treino e **{n_va}** de validação.")
                    progress = st.progress(0.0, text="Iniciando o treino…")
                    status.update(label="Treinando o modelo…")
                    best = train_model(yaml_path, base, int(epochs), int(imgsz), int(batch), nome_limpo, progress)
                    shutil.copy(best, os.path.join(MODELS_DIR, f"{nome_limpo}.pt"))
                    status.update(label="Treino concluído", state="complete", expanded=False)
                    ok = True
                except Exception as e:
                    status.update(label="O treino falhou", state="error")
                    st.error(f"Não foi possível concluir o treino: {e}")
            if ok:
                st.success(f"Modelo salvo em `models/{nome_limpo}.pt`. Ele já está disponível na etapa 3.")
                st.button("Testar o modelo", type="primary", on_click=go_to, args=(2,))


# ---------------------------------------------------------------- Etapa 3: Detecção
@st.cache_resource
def load_custom_model(path, mtime):
    # mtime entra na chave do cache: se o modelo for treinado de novo, ele recarrega
    return YOLO(path)


def draw_detections(img_rgb, boxes, names):
    out = img_rgb.copy()
    H, W = out.shape[:2]
    t = max(2, round(max(H, W) / 400))
    fs = max(0.5, max(H, W) / 1200)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for xyxy, c, p in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = map(int, xyxy)
        c = int(c)
        col = hex_to_rgb(class_color(c))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, t)
        label = f"{names[c]} {p * 100:.0f}%"
        (tw, th), bl = cv2.getTextSize(label, font, fs, max(1, t - 1))
        ytop = max(y1 - th - bl - 4, 0)
        cv2.rectangle(out, (x1, ytop), (x1 + tw + 6, ytop + th + bl + 4), col, -1)
        cv2.putText(out, label, (x1 + 3, ytop + th + 1), font, fs, (255, 255, 255), max(1, t - 1), cv2.LINE_AA)
    return out


def page_deteccao():
    page_header(
        "Detectar componentes",
        "Escolha um modelo, envie uma foto ou use a câmera e veja o que ele encontra.",
    )

    available = sorted(f for f in os.listdir(MODELS_DIR) if f.endswith(".pt"))
    if not available:
        empty_state(
            "Nenhum modelo disponível",
            "Treine um modelo na etapa 2 ou copie um arquivo .pt para a pasta models/.",
        )
        st.button("Ir para o treino", on_click=go_to, args=(1,))
        return

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 2], gap="large")
        selected = c1.selectbox("Modelo", available)
        conf_threshold = c2.slider(
            "Confiança mínima", 0.1, 1.0, 0.25, 0.05,
            help="Detecções abaixo desse valor são descartadas. Suba para evitar falsos positivos, desça para encontrar mais objetos.",
        )
        input_option = c3.radio("Fonte da imagem", ["Enviar arquivo", "Usar câmera"], horizontal=True)

    model_path = os.path.join(MODELS_DIR, selected)
    try:
        model = load_custom_model(model_path, os.path.getmtime(model_path))
    except Exception as e:
        st.error(f"Não foi possível carregar `{selected}`: {e}")
        return

    st.caption("Este modelo reconhece:")
    chips([(name, i, None) for i, name in model.names.items()])

    image_to_process = None
    if input_option == "Enviar arquivo":
        f = st.file_uploader("Arraste uma imagem para cá ou clique para escolher", type=["jpg", "jpeg", "png", "webp"])
        if f is not None:
            image_to_process = Image.open(f)
    else:
        cam = st.camera_input("Tire uma foto para detectar os componentes")
        if cam is not None:
            image_to_process = Image.open(cam)

    if image_to_process is None:
        empty_state("Aguardando uma imagem", "Envie um arquivo ou tire uma foto para ver as detecções.")
        return

    img_rgb = np.array(image_to_process.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    with st.spinner("Identificando componentes…"):
        results = model.predict(source=img_bgr, conf=conf_threshold, verbose=False)
    boxes = results[0].boxes
    plotted = draw_detections(img_rgb, boxes, model.names) if len(boxes) else img_rgb

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("Imagem enviada")
        st.image(img_rgb, width="stretch")
    with col2:
        st.subheader("Resultado")
        st.image(plotted, width="stretch")
        ok, buffer = cv2.imencode(".png", cv2.cvtColor(plotted, cv2.COLOR_RGB2BGR))
        if ok:
            st.download_button(
                "📥 Baixar imagem com detecções",
                data=buffer.tobytes(),
                file_name="deteccao_yolo.png",
                mime="image/png",
                width="stretch",
            )

    st.divider()
    st.subheader("Componentes encontrados")
    if len(boxes) == 0:
        st.info(
            "Nada foi detectado com essa confiança. Tente diminuir a confiança mínima "
            "ou use uma foto mais nítida e bem iluminada."
        )
        return

    cls_ids = [int(c) for c in boxes.cls]
    contagem = Counter(cls_ids)
    st.metric("Total detectado", len(boxes))
    chips([(model.names[c], c, n) for c, n in contagem.most_common()])

    df = pd.DataFrame({
        "#": range(1, len(boxes) + 1),
        "Classe": [model.names[c] for c in cls_ids],
        "Confiança": [float(x) * 100 for x in boxes.conf],
    })
    with st.expander("Ver a confiança de cada detecção"):
        st.dataframe(
            df,
            hide_index=True,
            width="stretch",
            column_config={
                "Confiança": st.column_config.ProgressColumn(
                    "Confiança", min_value=0, max_value=100, format="%.1f%%"
                )
            },
        )
        st.download_button(
            "📥 Baixar tabela (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            file_name="deteccoes.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------- Navegação
def sidebar():
    classes = load_classes()
    images = list_images()
    labeled = sum(1 for n in images if read_yolo_labels(n))
    n_models = len([f for f in os.listdir(MODELS_DIR) if f.endswith(".pt")])

    def row(ok, text):
        return f"<div class='status {'ok' if ok else ''}'><span class='dot'></span>{text}</div>"

    with st.sidebar:
        st.markdown(
            "<div class='brand'><div class='brand-mark'>🔍</div>"
            "<div><div class='brand-name'>ConfigDetector</div>"
            "<div class='brand-sub'>Do dataset à detecção</div></div></div>",
            unsafe_allow_html=True,
        )
        st.session_state.setdefault("nav", PAGES[0])
        pagina = st.radio("Etapas", PAGES, key="nav", label_visibility="collapsed")

        st.markdown("<div class='status-title'>Seu projeto</div>", unsafe_allow_html=True)
        st.markdown(
            row(bool(classes), f"{len(classes)} classe(s) definida(s)")
            + row(labeled >= 1, f"{labeled} de {len(images)} imagem(ns) anotada(s)")
            + row(n_models > 0, f"{n_models} modelo(s) pronto(s)"),
            unsafe_allow_html=True,
        )
    return pagina


show_flash()
pagina = sidebar()

if pagina == PAGES[0]:
    page_anotacao()
elif pagina == PAGES[1]:
    page_treino()
else:
    page_deteccao()
